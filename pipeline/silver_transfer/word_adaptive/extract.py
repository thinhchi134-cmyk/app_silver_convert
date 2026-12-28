"""Stages 1-8 of the adaptive Word pipeline.

Document inspection (metadata only, never rendered), ordered structure
extraction over ``word/document.xml`` (paragraphs and tables interleaved in
document order, textboxes, formulas, images, altChunk, foot/endnote
references), bounded table profiling with the shared Excel regex utilities,
embedded-image OCR through the existing engine (content-hash deduplicated),
headers/footers, accepted-view track changes, archive safety and the
FULL/SEMANTIC policy driver. Semantic compression lives in ``summarize.py``.

Deterministic and offline. Original files are never modified; macros and
embedded active content are never executed.
"""
from __future__ import annotations

import hashlib
import html as html_module
import json
import os
import re
import shutil
import subprocess
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from io import BytesIO
from pathlib import Path, PurePosixPath
from posixpath import normpath
from tempfile import TemporaryDirectory

from . import WordAdaptiveConfig

# Table-information regexes are shared with the Excel semantic extractor
# (core.readers.excel_reader) so Word tables profile with the same vocabulary.
from core.readers.excel_reader import (
    _ALERT,
    _CODE,
    _IDENTIFIER,
    _MEASURE,
    _NOTE,
    _ORDINAL,
    _PARAM,
    _REFERENCE,
    _TOTAL,
    _UNIT,
)

FULL_EXTRACTION = "FULL_EXTRACTION"
SEMANTIC_EXTRACTION = "SEMANTIC_EXTRACTION"

WORD_EXTS = {".docx", ".docm", ".doc"}

# Block types (spec §11).
TITLE = "TITLE"
HEADING = "HEADING"
PARAGRAPH = "PARAGRAPH"
LIST = "LIST"
TABLE = "TABLE"
IMAGE_OCR = "IMAGE_OCR"
TEXTBOX = "TEXTBOX"
FOOTNOTE = "FOOTNOTE"
ENDNOTE = "ENDNOTE"
FORMULA = "FORMULA"
CAPTION = "CAPTION"
HEADER = "HEADER"
FOOTER = "FOOTER"
UNKNOWN = "UNKNOWN"

# Office XML namespaces.
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
V = "{urn:schemas-microsoft-com:vml}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
APP = "{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}"

OLE_MAGIC = b"\xd0\xcf\x11\xe0"
ZIP_MAGIC = b"PK\x03\x04"

NUM_PREFIX_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*|[IVXLC]+|[A-Z])[.)\]:–-]\s*\S")
CAPTION_RE = re.compile(r"^\s*(?:hình|bảng|figure|fig\.?|table|tab\.?|sơ đồ|diagram)\s",
                        re.IGNORECASE)
HEADING_STYLE_RE = re.compile(r"^heading\s*(\d)$", re.IGNORECASE)
TITLE_STYLES = {"title", "tieude", "chude"}
SUBTITLE_STYLES = {"subtitle", "phude"}
CAPTION_STYLES = {"caption", "chuthich"}
NUMERIC_CELL_RE = re.compile(r"^[+-]?[\d.,\s]+$")


class _PackageError(Exception):
    """Encrypted/corrupt/invalid package; carries the user-facing message."""


class _CancelRequested(Exception):
    """Internal cancellation signal converted to PausedWord by the driver."""


@dataclass
class ContentBlock:
    """Unified internal representation (spec §11). Replaces nothing in the
    Silver schema; ``source``/``confidence`` are only set when the engine
    actually reports them, never fabricated."""

    text: str
    block_type: str = PARAGRAPH
    section_path: tuple = ()
    source_location: str | None = None
    source: str = "docx_text"      # docx_text | ocr | emf_text
    confidence: float | None = None
    bbox: tuple | None = None      # image pixels, OCR rows only
    role: str | None = None        # scoring role: title/heading/note/...
    order: int = 0
    score: float = 0.0
    table_profile: "TableProfile | None" = None


@dataclass
class TableProfile:
    """Streaming table profile reused for both modes: FULL keeps every row
    while the document-wide row budget allows; SEMANTIC renders the compact
    summary (headers, counts, facts, ranges, samples) like the Excel
    extractor's region renderer."""

    index: int
    title: str | None = None
    headers: list = field(default_factory=list)
    rows: int = 0
    repeated_headers: int = 0
    truncated: bool = False
    has_images: bool = False
    full_rows: list | None = None      # None once the row budget is exceeded
    facts: list = field(default_factory=list)
    samples: list = field(default_factory=list)
    units: list = field(default_factory=list)
    ranges: dict = field(default_factory=dict)

    def render(self) -> list[str]:
        lines = [self.title or f"Bảng {self.index}"]
        if self.headers:
            lines.append("Cột: " + " | ".join(h for h in self.headers if h))
        summary = f"Dữ liệu: {self.rows} dòng"
        if self.repeated_headers:
            summary += f" · {self.repeated_headers} tiêu đề lặp"
        if self.truncated:
            summary += " · bảng rất dài, chỉ quét có giới hạn"
        lines.append(summary)
        if self.units:
            lines.append("Đơn vị: " + " | ".join(u for u in self.units if u))
        lines.extend(self.facts)
        for name, (low, high) in self.ranges.items():
            lines.append(f"{name} min={low}, max={high}")
        lines.extend(self.samples)
        if self.has_images:
            lines.append("(bảng chứa ảnh — nội dung OCR của ảnh nằm ở khối riêng)")
        return lines


@dataclass
class WordResult:
    chunks: list
    page_count: int | None     # reliable count (docProps/app.xml) or None
    detail: str
    status: str
    complete: bool
    mode: str
    metadata: dict
    processing: dict
    requires_review: bool = False


class PausedWord(Exception):
    """Cancellation/pause requested mid-document; carries the partial result."""

    def __init__(self, result: WordResult):
        super().__init__("paused")
        self.result = result


def _processing(cfg: WordAdaptiveConfig) -> dict:
    blob = json.dumps(asdict(cfg), sort_keys=True, default=str)
    return {"parser_name": "word-adaptive", "parser_version": "word-adaptive-1.0",
            "config_hash": hashlib.sha256(blob.encode("utf-8")).hexdigest()}


def _xml_parser(recover: bool = False):
    """lxml parser with entity resolution, network access and DTD loading
    disabled (spec §10 archive safety)."""
    from lxml import etree

    return etree.XMLParser(resolve_entities=False, no_network=True,
                           load_dtd=False, dtd_validation=False,
                           huge_tree=False, recover=recover)


def _parse(data: bytes, recover: bool = False):
    from lxml import etree

    return etree.fromstring(data, _xml_parser(recover))


def _plain_text(element) -> str:
    """Visible w:t text of a subtree in document order. Field instructions
    (w:instrText) and deleted text (w:delText) live in other tags and are
    excluded by construction; callers pre-remove hidden/revising subtrees."""
    return "".join(node.text or "" for node in element.iter(W + "t"))


# --------------------------------------------------------------------------
# Stage 1: inspection + archive access
# --------------------------------------------------------------------------

def _open_package(path: Path, cfg: WordAdaptiveConfig) -> zipfile.ZipFile:
    with path.open("rb") as stream:
        magic = stream.read(8)
    if magic.startswith(OLE_MAGIC):
        # OLE compound file: password-encrypted OOXML (or a binary .doc).
        raise _PackageError(
            "Tệp Word được mã hóa bằng mật khẩu (hoặc .doc nhị phân); "
            "không trích xuất nội dung, tệp gốc giữ nguyên.")
    if not magic.startswith(ZIP_MAGIC):
        raise _PackageError("Tệp không phải ZIP OOXML hợp lệ (DOCX hỏng hoặc định dạng lạ).")
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError, ValueError) as error:
        raise _PackageError(f"ZIP DOCX hỏng: {type(error).__name__}: {error}") from error
    infos = archive.infolist()
    if len(infos) > cfg.MAX_ZIP_ENTRIES:
        archive.close()
        raise _PackageError(f"ZIP có quá nhiều thành phần (> {cfg.MAX_ZIP_ENTRIES}).")
    return archive


def _soffice() -> str | None:
    """Same discovery as core.converters.archives.container_extract.legacy_office."""
    configured = os.environ.get("SILVER_SOFFICE")
    executable = configured or shutil.which("soffice") or shutil.which("libreoffice")
    if not executable:
        installed = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / \
            "LibreOffice/program/soffice.exe"
        executable = str(installed) if installed.is_file() else None
    return executable or None


def _convert_legacy_doc(path: Path, directory: Path) -> Path:
    """Convert a binary .doc to .docx with an already-installed LibreOffice
    into a private temp copy (never touches the original)."""
    executable = _soffice()
    if not executable:
        raise _PackageError(
            "DOC legacy cần LibreOffice (soffice) để chuyển đổi; máy không có. "
            "Cài LibreOffice hoặc đặt biến SILVER_SOFFICE để hỗ trợ .doc.")
    source = directory / ("source" + path.suffix.lower())
    shutil.copyfile(path, source)
    result = subprocess.run(
        [executable, f"-env:UserInstallation={(directory / 'profile').as_uri()}",
         "--headless", "--convert-to", "docx", "--outdir", str(directory), str(source)],
        capture_output=True, text=True, errors="replace", timeout=180,
    )
    converted = source.with_suffix(".docx")
    if result.returncode or not converted.is_file() or not converted.stat().st_size:
        raise _PackageError(
            f"LibreOffice chuyển đổi .doc thất bại: {(result.stderr or result.stdout)[-300:]}")
    return converted


# --------------------------------------------------------------------------
# Stages 2-7: ordered structure extraction
# --------------------------------------------------------------------------

class _WordExtractor:
    def __init__(self, cfg: WordAdaptiveConfig, ocr, cancel, progress):
        self.cfg = cfg
        self.ocr = ocr
        self.cancel = cancel
        self.progress = progress
        self.archive: zipfile.ZipFile | None = None
        self.blocks: list[ContentBlock] = []
        self.tables: list[TableProfile] = []
        self.table_blocks: list[ContentBlock] = []
        self.errors: list[str] = []
        self.stats: Counter = Counter()
        self.rels: dict = {}
        self.image_cache: dict = {}     # sha256 -> first-occurrence blocks
        self.image_counts: Counter = Counter()
        self.doc_info: dict = {}
        self.notes: dict = {}           # (kind, id) -> text
        self._order = 0
        self._heading_stack: list = []  # [(level, title)]
        self._last_title: str | None = None
        self._table_rows_kept = 0
        self._bytes_read = 0
        self._tmpdir: TemporaryDirectory | None = None
        self._tmp_used = 0

    # -- infrastructure ---------------------------------------------------

    def _read_part(self, name: str, required: bool = False):
        cfg = self.cfg
        try:
            info = self.archive.getinfo(name)
        except KeyError:
            if required:
                raise _PackageError(f"Thiếu thành phần bắt buộc {name} trong DOCX.")
            return None
        if info.file_size > cfg.MAX_PART_BYTES:
            raise _PackageError(f"Thành phần {name} vượt giới hạn giải nén.")
        if self._bytes_read + info.file_size > cfg.MAX_TOTAL_PART_BYTES:
            raise _PackageError("Tổng dung lượng thành phần DOCX vượt giới hạn.")
        with self.archive.open(info) as stream:
            data = stream.read(cfg.MAX_PART_BYTES + 1)
        if len(data) > cfg.MAX_PART_BYTES:
            raise _PackageError(f"Thành phần {name} vượt giới hạn giải nén.")
        self._bytes_read += len(data)
        return data

    def _load_rels(self):
        data = self._read_part("word/_rels/document.xml.rels")
        if data is None:
            return
        try:
            root = _parse(data)
        except Exception:
            root = _parse(data, recover=True)
            self.stats["xml_recovered"] += 1
        for rel in root:
            rid = rel.get("Id")
            target = rel.get("Target")
            if not rid or not target:
                continue
            external = (rel.get("TargetMode") or "Internal") == "External"
            self.rels[rid] = (target, external)

    def _resolve(self, rid: str) -> str | None:
        entry = self.rels.get(rid)
        if entry is None:
            return None
        target, external = entry
        if external:
            return None                      # never resolve remote content
        if target.startswith("/"):
            return normpath(target.lstrip("/"))
        return normpath(str(PurePosixPath("word") / target))

    def _add(self, block: ContentBlock):
        block.order = self._order
        self._order += 1
        block.section_path = tuple(title for _, title in self._heading_stack)
        if len(self.blocks) >= self.cfg.GLOBAL_MAX_BLOCKS:
            self.stats["blocks_dropped"] += 1
            return
        self.blocks.append(block)
        if block.block_type in (TITLE, HEADING, CAPTION):
            first = block.text.strip().split("\n", 1)[0][:120]
            if first:
                self._last_title = first

    def _temp_blob(self, name: str, blob: bytes) -> Path:
        """Shared per-document temp dir for EMF native-text reading (the only
        case needing a file); cleaned up by the driver."""
        if self._tmpdir is None:
            self._tmpdir = TemporaryDirectory(prefix="silver_word_")
        self._tmp_used += 1
        path = Path(self._tmpdir.name) / f"emf-{self._tmp_used}{Path(name).suffix or '.emf'}"
        path.write_bytes(blob)
        return path

    def _check_cancel(self):
        if self.cancel is not None and self.cancel():
            raise _CancelRequested()

    def _progress(self, name: str, **fields):
        if self.progress is not None:
            self.progress(event="part", name=name, **fields)

    # -- paragraph content --------------------------------------------------

    def _harvest_specials(self, element, depth: int):
        """Remove (in this in-memory tree only) everything that must not enter
        the primary searchable text, harvesting it into blocks first:
        textboxes, formulas, deleted revisions, hidden runs and alternate
        fallbacks. Insertions (w:ins/w:moveTo) stay: accepted view."""
        stats = self.stats
        for node in list(element.iter(W + "txbxContent")):
            if depth < self.cfg.MAX_RECURSION_DEPTH:
                self._harvest_textbox(node, depth)
            stats["textboxes"] += 1
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)
        for node in list(element.iter(M + "oMath")) + list(element.iter(M + "oMathPara")):
            text = "".join(t.text or "" for t in node.iter(M + "t")).strip()
            if text:
                self._add(ContentBlock(text=text, block_type=FORMULA, role="formula",
                                       source_location="officeMath"))
            stats["formulas"] += 1
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)
        for tag in (W + "del", W + "moveFrom"):
            for node in list(element.iter(tag)):
                stats["revisions_deleted"] += 1
                parent = node.getparent()
                if parent is not None:
                    parent.remove(node)
        stats["revisions_inserted"] += (len(list(element.iter(W + "ins")))
                                        + len(list(element.iter(W + "moveTo"))))
        for node in list(element.iter(W + "r")):
            rpr = node.find(W + "rPr")
            if rpr is None:
                continue
            vanish = rpr.find(W + "vanish")
            if vanish is not None and (vanish.get(W + "val") or "1").casefold() \
                    not in ("0", "false", "off"):
                stats["hidden_runs"] += 1
                parent = node.getparent()
                if parent is not None:
                    parent.remove(node)
        for node in list(element.iter(MC + "Fallback")):
            stats["alternate_fallbacks"] += 1
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)
        # Active content is counted, never executed or extracted.
        stats["embedded_objects"] += (len(list(element.iter(W + "object")))
                                      + len(list(element.iter(W + "control"))))

    def _harvest_textbox(self, content, depth: int):
        """Textbox content: process its paragraphs/tables like body content,
        keeping the approximate position of the host paragraph."""
        for node in list(content):
            if node.tag == W + "p":
                self._process_paragraph(node, where="textbox", depth=depth + 1)
            elif node.tag == W + "tbl" and depth < self.cfg.MAX_TABLE_DEPTH:
                self._process_table(node, depth + 1)

    def _para_meta(self, p):
        style = outline = numpr = None
        ppr = p.find(W + "pPr")
        if ppr is not None:
            node = ppr.find(W + "pStyle")
            if node is not None:
                style = (node.get(W + "val") or "").strip()
            node = ppr.find(W + "outlineLvl")
            if node is not None:
                try:
                    outline = int(node.get(W + "val"))
                except (TypeError, ValueError):
                    outline = None
            numpr = ppr.find(W + "numPr")
        return style, outline, numpr

    def _classify_paragraph(self, p, text: str) -> tuple:
        """Return (block_type, role) from styles, outline levels and
        heuristics (spec §7/§13: standard heading styles are not assumed)."""
        from ..pdf_adaptive.extract import is_note, is_section_word
        from ..pdf_adaptive.summarize import KV_RE

        style, outline, numpr = self._para_meta(p)
        style_key = (style or "").strip().casefold()
        first = text.split("\n", 1)[0].strip()
        words = len(text.split())
        alpha = sum(c.isalpha() for c in text)
        upper = sum(c.isupper() for c in text if c.isalpha())
        upper_ratio = upper / alpha if alpha else 0.0
        bold_runs = total_runs = 0
        for run in p.iter(W + "r"):
            total_runs += 1
            rpr = run.find(W + "rPr")
            if rpr is not None:
                bold = rpr.find(W + "b")
                if bold is not None and (bold.get(W + "val") or "1").casefold() \
                        not in ("0", "false", "off"):
                    bold_runs += 1
        mostly_bold = total_runs > 0 and bold_runs * 2 >= total_runs
        short = len(text) <= 120 and words <= 15
        numbered = bool(NUM_PREFIX_RE.match(first))

        if style_key in TITLE_STYLES or (outline == 0 and short):
            self._push_heading(0, first)
            return TITLE, "title"
        match = HEADING_STYLE_RE.match(style_key)
        if match and short:
            self._push_heading(int(match.group(1)), first)
            return HEADING, "heading"
        if style_key in CAPTION_STYLES or CAPTION_RE.match(first):
            return CAPTION, "caption"
        if style_key in SUBTITLE_STYLES and short:
            self._push_heading(1, first)
            return HEADING, "heading"
        if outline is not None and 0 <= outline <= 8 and short:
            self._push_heading(outline + 1, first)
            return HEADING, "heading"
        if is_note(first):
            return PARAGRAPH, "note"
        if numpr is not None and text:
            return LIST, "list_item"
        if short and words <= 12 and (mostly_bold or (alpha and upper_ratio > 0.6)
                                      or (numbered and is_section_word(first))):
            self._push_heading(9, first)
            return HEADING, "heading"
        if len(text.splitlines()) <= 3 and KV_RE.match(first):
            return PARAGRAPH, "key_value"
        return PARAGRAPH, "paragraph"

    def _push_heading(self, level: int, title: str):
        if not title:
            return
        while self._heading_stack and self._heading_stack[-1][0] >= level:
            self._heading_stack.pop()
        self._heading_stack.append((level, title))

    def _process_paragraph(self, p, where: str = "body", depth: int = 0):
        self._harvest_specials(p, depth)
        text = _plain_text(p).strip()
        note_refs = [("footnote", ref.get(W + "id")) for ref in p.iter(W + "footnoteReference")]
        note_refs += [("endnote", ref.get(W + "id")) for ref in p.iter(W + "endnoteReference")]
        if text:
            block_type, role = self._classify_paragraph(p, text)
            self._add(ContentBlock(text=text, block_type=block_type, role=role,
                                   source_location=f"{where}#{self._order}"))
        self._harvest_images(p, where)
        self._add_notes(note_refs, where)

    def _add_notes(self, refs, where: str):
        for kind, note_id in refs:
            if note_id is None:
                continue
            text = self.notes.get((kind, note_id))
            if not text:
                self.stats["notes_missing"] += 1
                continue
            self._add(ContentBlock(
                text=text,
                block_type=FOOTNOTE if kind == "footnote" else ENDNOTE,
                role="note", source_location=f"{where}:{kind}#{note_id}"))

    # -- images ---------------------------------------------------------------

    def _harvest_images(self, p, where: str) -> int:
        refs = []
        for blip in p.iter(A + "blip"):
            rid = blip.get(R + "embed") or blip.get(R + "link")
            if rid:
                refs.append(rid)
        for node in p.iter(V + "imagedata"):
            rid = node.get(R + "id")
            if rid:
                refs.append(rid)
        self.stats["image_refs"] += len(refs)
        for rid in refs:
            self._check_cancel()
            self._process_image(rid, where)
        return len(refs)

    def _process_image(self, rid: str, where: str):
        stats = self.stats
        part = self._resolve(rid)
        if part is None:
            entry = self.rels.get(rid)
            if entry is not None and entry[1]:
                stats["images_external"] += 1     # remote reference: not fetched
            else:
                stats["images_missing_rel"] += 1
            return
        try:
            blob = self._read_part(part)
        except (_PackageError, zipfile.BadZipFile, OSError, ValueError) as error:
            stats["images_unreadable"] += 1
            self.errors.append(f"image {part}: {type(error).__name__}: {error}"[:200])
            return
        if blob is None:
            stats["images_broken_reference"] += 1
            return
        digest = hashlib.sha256(blob).hexdigest()
        self.image_counts[digest] += 1
        if digest in self.image_cache:
            stats["images_repeated"] += 1
            for block in self.image_cache[digest]:
                self._add(replace(block, source_location=f"{where}#image(lặp lại)"))
            return
        blocks = self._ocr_image(blob, part)
        if blocks:
            self.image_cache[digest] = blocks
        for block in blocks:
            self._add(replace(block, source_location=f"{where}#image"))

    def _ocr_image(self, blob: bytes, part: str) -> list:
        cfg = self.cfg
        stats = self.stats
        suffix = Path(part).suffix.casefold()
        if suffix == ".emf":
            if len(blob) > cfg.MAX_EMF_BYTES:
                stats["emf_oversized"] += 1
                return []
            try:
                from core.ocr.emf_text import native_lines

                rows = native_lines(self._temp_blob(part, blob))
            except Exception as error:
                stats["emf_failed"] += 1
                self.errors.append(f"EMF {part}: {type(error).__name__}: {error}"[:200])
                return []
            if not rows:
                stats["emf_no_text"] += 1
                return []
            stats["emf_text_calls"] += 1
            return [ContentBlock(text=str(row.get("content", "")).strip(),
                                 block_type=IMAGE_OCR, source="emf_text",
                                 bbox=tuple(row["provenance"]["bbox"])
                                 if (row.get("provenance") or {}).get("bbox") else None)
                    for row in rows if str(row.get("content", "")).strip()]
        if suffix == ".wmf":
            stats["wmf_skipped"] += 1            # no supported parser: recorded
            return []
        if self.ocr is None or not cfg.ENABLE_IMAGE_OCR:
            stats["images_no_ocr"] += 1
            return []
        if len(blob) > cfg.MAX_IMAGE_BYTES:
            stats["images_oversized"] += 1
            return []
        if stats["image_ocr_calls"] >= cfg.MAX_OCR_IMAGES:
            stats["images_cap_reached"] += 1
            return []
        from PIL import Image

        try:
            with Image.open(BytesIO(blob)) as image:
                width, height = image.size
        except Image.DecompressionBombError:
            stats["images_oversized"] += 1
            return []
        except Exception:
            stats["images_unreadable"] += 1
            return []
        pixels = width * height
        if pixels > cfg.MAX_IMAGE_PIXELS:
            stats["images_oversized"] += 1
            return []
        if min(width, height) < cfg.MIN_OCR_IMAGE_SIDE or pixels < cfg.MIN_OCR_IMAGE_AREA:
            stats["images_decorative"] += 1       # reliably decorative: no OCR
            return []
        try:
            rows = self.ocr.image(BytesIO(blob))
        except Exception as error:
            stats["image_ocr_failed"] += 1
            self.errors.append(f"OCR {part}: {type(error).__name__}: {error}"[:200])
            return []
        stats["image_ocr_calls"] += 1
        rows = [row for row in rows
                if isinstance(row, dict) and str(row.get("content", "")).strip()]
        if not rows:
            # Empty OCR is NOT proof of "no text": recorded as uncertain.
            stats["images_ocr_empty"] += 1
            return []
        blocks = []
        for row in rows:
            meta = row.get("provenance") or {}
            confidence = meta.get("confidence")
            bbox = meta.get("bbox")
            blocks.append(ContentBlock(
                text=str(row["content"]).strip(), block_type=IMAGE_OCR, source="ocr",
                confidence=float(confidence) if isinstance(confidence, (int, float)) else None,
                bbox=tuple(bbox) if bbox else None))
        return blocks

    # -- tables ---------------------------------------------------------------

    def _process_table(self, tbl, depth: int):
        if len(self.tables) >= self.cfg.MAX_TABLES:
            self.stats["tables_capped"] += 1
            return
        profile = TableProfile(index=len(self.tables) + 1, title=self._last_title)
        profile.full_rows = []   # None only once the document-wide row budget is exceeded
        self.tables.append(profile)
        block = ContentBlock(text="", block_type=TABLE, role="table",
                             source_location=f"table#{profile.index}",
                             table_profile=profile)
        self.table_blocks.append(block)
        images_before = self.stats["image_refs"]
        column_numbers: dict = {}
        header_seen = False
        for tr in tbl.findall(W + "tr"):
            if profile.rows >= self.cfg.MAX_TABLE_ROWS_SCAN:
                profile.truncated = True
                self.stats["tables_truncated"] += 1
                break
            self._check_cancel()
            cells = []
            for tc in tr.findall(W + "tc"):
                cells.extend(self._cell(tc, depth))
            self._table_row(profile, cells, column_numbers, header_seen)
            if profile.headers:
                header_seen = True
        profile.has_images = self.stats["image_refs"] > images_before
        self._finalize_table(profile, column_numbers)
        if profile.rows or profile.headers or profile.facts:
            if profile.full_rows is not None:
                self._table_rows_kept += len(profile.full_rows)
                block.text = "\n".join(profile.full_rows)
            self._add(block)
        else:
            self.stats["empty_tables"] += 1
            self.table_blocks.pop()

    def _cell(self, tc, depth: int) -> list:
        """Cell text (empty for vMerge continuations: merged values are never
        duplicated) plus recursively extracted nested tables and cell images."""
        tcpr = tc.find(W + "tcPr")
        if tcpr is not None:
            vmerge = tcpr.find(W + "vMerge")
            if vmerge is not None and (vmerge.get(W + "val") or "continue") != "restart":
                return [""]
        for node in list(tc.iter(W + "tbl")):
            if depth + 1 <= self.cfg.MAX_TABLE_DEPTH:
                parent = node.getparent()
                if parent is not None:
                    parent.remove(node)
                self._process_table(node, depth + 1)
            else:
                self.stats["tables_depth_limited"] += 1
        texts = []
        for p in tc.iter(W + "p"):
            self._harvest_specials(p, min(depth + 1, self.cfg.MAX_RECURSION_DEPTH))
            self._harvest_images(p, "table-cell")
            text = _plain_text(p).strip()
            if text:
                texts.append(text)
        return [" ".join(texts)]

    def _table_row(self, profile: TableProfile, cells: list,
                   column_numbers: dict, header_seen: bool):
        non_empty = [c.strip() for c in cells if c.strip()]
        if not non_empty:
            return
        values = [c.strip() for c in cells]
        line = " | ".join(values)
        numeric_hits = sum(1 for v in non_empty if NUMERIC_CELL_RE.match(v))
        if not header_seen and mostly_text(numeric_hits, len(non_empty)) and len(non_empty) >= 2:
            profile.headers = [v[:60] for v in values]
            self._keep_full_row(profile, line)
            return
        if header_seen and self._same_header(profile, values):
            profile.repeated_headers += 1
            self.stats["repeated_table_headers"] += 1
            self._keep_full_row(profile, line)
            return
        if profile.headers and all(_UNIT.fullmatch(v) for v in non_empty) \
                and not profile.units:
            profile.units = [v[:40] for v in non_empty]
            self._keep_full_row(profile, line)
            return
        profile.rows += 1
        if profile.full_rows is not None:
            if self._table_rows_kept + profile.rows > self.cfg.FULL_EXTRACT_MAX_TABLE_ROWS:
                profile.full_rows = None
            else:
                profile.full_rows.append(line[:4000])
        if len(profile.facts) < 40 and any(
                pattern.search(line) for pattern in (_ALERT, _TOTAL, _REFERENCE, _NOTE)):
            profile.facts.append(line[:400])
        if len(profile.samples) < 2 and profile.headers:
            sample = " | ".join(
                f"{profile.headers[i] if i < len(profile.headers) else f'C{i + 1}'}: {v}"
                for i, v in enumerate(values)
                if v and not (_ORDINAL.fullmatch(v) or _CODE.search(v)))
            if sample:
                profile.samples.append(sample[:400])
        for index, value in enumerate(values):
            if not value or _ORDINAL.fullmatch(value) or _IDENTIFIER.fullmatch(value):
                continue
            entry = column_numbers.setdefault(index, {"n": 0, "total": 0, "low": None,
                                                      "high": None, "unit": False})
            entry["total"] += 1
            if NUMERIC_CELL_RE.match(value):
                try:
                    number = float(value.replace(",", ".")) if "," in value \
                        else float(value)
                except ValueError:
                    continue
                entry["n"] += 1
                entry["low"] = number if entry["low"] is None else min(entry["low"], number)
                entry["high"] = number if entry["high"] is None else max(entry["high"], number)
            elif _UNIT.fullmatch(value):
                entry["unit"] = True

    @staticmethod
    def _keep_full_row(profile: TableProfile, line: str):
        """FULL mode keeps every literal row (headers, unit lines and repeats
        included — no truncation). Once a table's row budget is exceeded the
        list collapses to None and the table falls back to its profile."""
        if profile.full_rows is not None:
            profile.full_rows.append(line[:4000])

    @staticmethod
    def _same_header(profile: TableProfile, values: list) -> bool:
        return len(values) == len(profile.headers) and all(
            v.strip() == h for v, h in zip(values, profile.headers))

    def _finalize_table(self, profile: TableProfile, column_numbers: dict):
        seen = set()
        facts = []
        for line in profile.facts:
            if line not in seen:
                seen.add(line)
                facts.append(line)
        profile.facts = facts[:40]
        for index, entry in sorted(column_numbers.items()):
            name = profile.headers[index] if index < len(profile.headers) else f"Cột {index + 1}"
            if entry["total"] < 3 or entry["n"] / entry["total"] < 0.6:
                continue                      # not a reliably numeric column
            if _CODE.search(name) or _IDENTIFIER.fullmatch(name or ""):
                continue                      # identifiers/serials: no statistics
            if not (entry["unit"] or _MEASURE.search(name) or _PARAM.search(name)):
                continue                      # unknown numeric role: no invented range
            profile.ranges[name[:60]] = (entry["low"], entry["high"])

    # -- headers / footers / metadata ------------------------------------------

    def _load_headers_footers(self, docx_path: Path):
        stats = self.stats
        try:
            from docx import Document

            document = Document(str(docx_path))
        except Exception as error:
            stats["docx_api_failed"] += 1
            self.errors.append(f"python-docx: {type(error).__name__}: {error}"[:200])
            return
        try:
            properties = document.core_properties
            for attribute, key in (("title", "title"), ("author", "author"),
                                   ("subject", "subject"), ("keywords", "keywords"),
                                   ("category", "category"),
                                   ("last_modified_by", "last_modified_by")):
                value = getattr(properties, attribute, None)
                if value:
                    self.doc_info[key] = str(value)
            for attribute in ("created", "modified", "revision"):
                value = getattr(properties, attribute, None)
                if value is not None:
                    self.doc_info[attribute] = str(value)
        except Exception:
            pass
        for index, section in enumerate(document.sections):
            for kind, part in (("header", section.header), ("footer", section.footer),
                               ("first_header", section.first_page_header),
                               ("first_footer", section.first_page_footer),
                               ("even_header", section.even_page_header),
                               ("even_footer", section.even_page_footer)):
                try:
                    if part.is_linked_to_previous:
                        continue
                    texts = [p.text.strip() for p in part.paragraphs if p.text.strip()]
                    for table in part.tables:
                        for row in table.rows:
                            line = " | ".join(c.text.strip() for c in row.cells).strip(" |")
                            if line:
                                texts.append(line)
                    joined = "\n".join(dict.fromkeys(texts))
                    if joined:
                        is_header = "header" in kind
                        self._add(ContentBlock(
                            text=joined,
                            block_type=HEADER if is_header else FOOTER,
                            role="header" if is_header else "footer",
                            source_location=f"section{index + 1}:{kind}"))
                        stats["header_footer_parts"] += 1
                except Exception:
                    stats["header_footer_failed"] += 1

    def _load_app_metadata(self):
        data = self._read_part("docProps/app.xml")
        if data is None:
            return
        try:
            root = _parse(data)
        except Exception:
            return
        for tag, key in (("Pages", "pages_meta"), ("Words", "words_meta"),
                         ("Paragraphs", "paragraphs_meta")):
            node = root.find(APP + tag)
            if node is not None and (node.text or "").strip().isdigit():
                value = int(node.text.strip())
                if value > 0:
                    self.doc_info[key] = value

    def _load_comments(self):
        data = self._read_part("word/comments.xml")
        if data is None:
            return
        try:
            root = _parse(data)
        except Exception:
            try:
                root = _parse(data, recover=True)
                self.stats["xml_recovered"] += 1
            except Exception:
                return
        # Comments have no Silver schema slot: counted and reported, not merged
        # into searchable content (spec §10).
        self.stats["comments"] += len(list(root.iter(W + "comment")))

    def _load_notes(self, part_name: str, kind: str):
        data = self._read_part(part_name)
        if data is None:
            return
        try:
            root = _parse(data)
        except Exception:
            try:
                root = _parse(data, recover=True)
                self.stats["xml_recovered"] += 1
            except Exception:
                self.stats["notes_failed"] += 1
                return
        tag = W + ("footnote" if kind == "footnote" else "endnote")
        for node in root.iter(tag):
            if (node.get(W + "type") or "") in ("separator", "continuationSeparator"):
                continue
            text = _plain_text(node).strip()
            if text:
                self.notes[(kind, node.get(W + "id"))] = text[:4000]

    # -- body -------------------------------------------------------------------

    def _process_altchunk(self, node):
        rid = node.get(R + "id")
        part = self._resolve(rid) if rid else None
        if part is None:
            self.stats["altchunk_skipped"] += 1
            return
        try:
            data = self._read_part(part)
        except (_PackageError, zipfile.BadZipFile, OSError, ValueError):
            self.stats["altchunk_failed"] += 1
            return
        if not data:
            self.stats["altchunk_skipped"] += 1
            return
        text = html_module.unescape(
            re.sub(rb"<[^>]+>", b" ", data).decode("utf-8", errors="replace")).strip()
        text = re.sub(r"[ \t\r\f\v]+", " ", text)
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if text:
            self._add(ContentBlock(text=text[:20000], block_type=PARAGRAPH,
                                   role="paragraph", source_location=f"altChunk:{part}"))
            self.stats["altchunks"] += 1
        else:
            self.stats["altchunk_empty"] += 1

    def _walk_body(self, body, depth: int = 0):
        if depth > self.cfg.MAX_RECURSION_DEPTH:
            self.stats["depth_limited"] += 1
            return
        count = 0
        for child in body:
            count += 1
            if count % 25 == 0:
                self._check_cancel()
            tag = child.tag
            if tag == W + "p":
                self._process_paragraph(child)
            elif tag == W + "tbl":
                self._process_table(child, 0)
            elif tag == W + "sdt":
                content = child.find(W + "sdtContent")
                if content is not None:
                    self._walk_body(content, depth + 1)
            elif tag == W + "altChunk":
                self._process_altchunk(child)
            elif tag != W + "sectPr":
                self.stats["body_other_elements"] += 1


def mostly_text(numeric_hits: int, non_empty: int) -> bool:
    return numeric_hits / non_empty < 0.5


# --------------------------------------------------------------------------
# Stage 8: FULL/SEMANTIC policy + assembly
# --------------------------------------------------------------------------

def _full_chunks(blocks: list, cfg: WordAdaptiveConfig) -> list:
    """FULL_EXTRACTION: every block in document order, grouped mechanically;
    no summarization, no truncation (fill_silver.split_chunks re-splits at
    MAX_CHUNK_CHARS without losing content)."""
    chunks: list = []
    group: list = []
    group_size = 0
    title = None

    def flush(skip_heading_only=False):
        # The section title persists until the next heading: standalone
        # tables/images keep the heading context they belong to. A group that
        # holds nothing but headings is dropped for standalone flushes (its
        # text already lives in the next chunk's section title).
        nonlocal group, group_size
        if group:
            content = "\n".join(b.text.strip() for b in group if b.text.strip())
            heading_only = all(b.role in ("heading", "title", "caption")
                               for b in group)
            if content.strip() and not (skip_heading_only and heading_only):
                chunks.append({
                    "chunk_no": len(chunks) + 1,
                    "page_number": None,
                    "section_title": title or "Document text",
                    "content": content,
                    "provenance": {"stage": "word_adaptive", "mode": "full",
                                   "block_types": sorted({b.block_type for b in group}),
                                   "sources": sorted({b.source for b in group})},
                })
        group = []
        group_size = 0

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        standalone = block.block_type in (TABLE, IMAGE_OCR, FORMULA)
        starts_section = block.role in ("heading", "title", "caption")
        if standalone:
            flush(skip_heading_only=True)
        elif starts_section and group:
            flush()
        if starts_section:
            title = text.split("\n", 1)[0][:120]
        group.append(block)
        group_size += len(text)
        if group_size > 4 * cfg.MAX_CHUNK_CHARS and not standalone:
            flush()
    flush()
    return chunks


def _failure_state(extractor: "_WordExtractor") -> tuple:
    """Return (has_failures, may_hide_content) for status/completeness."""
    stats = extractor.stats
    failure_keys = ("image_ocr_failed", "emf_failed", "notes_failed", "xml_recovered",
                    "docx_api_failed", "header_footer_failed", "altchunk_failed",
                    "tables_truncated", "blocks_dropped", "tables_capped",
                    "tables_depth_limited", "images_unreadable", "notes_missing",
                    "depth_limited")
    has_failures = sum(stats[key] for key in failure_keys) > 0 or bool(extractor.errors)
    hide_keys = ("comments", "embedded_objects", "wmf_skipped", "emf_no_text",
                 "images_external", "images_broken_reference", "altchunk_skipped",
                 "images_cap_reached", "images_ocr_empty", "tables_truncated",
                 "blocks_dropped")
    return has_failures, sum(stats[key] for key in hide_keys) > 0


def _full_detail(doc_info: dict, extractor: "_WordExtractor", total_chars: int,
                 pages: int | None, cfg: WordAdaptiveConfig) -> str:
    stats = extractor.stats
    title = doc_info.get("title") or doc_info.get("file_name") or "Tệp Word"
    parts = [f"{title} — {total_chars} ký tự trích xuất (full extraction)."]
    if pages:
        parts.append(f"{pages} trang (theo metadata tài liệu).")
    if extractor.tables:
        parts.append(f"{len(extractor.tables)} bảng, "
                     f"{sum(t.rows for t in extractor.tables)} dòng dữ liệu.")
    images = sum(extractor.image_counts.values())
    if images:
        parts.append(f"{images} ảnh nhúng, {stats['image_ocr_calls']} lượt OCR ảnh.")
    if stats["header_footer_parts"]:
        parts.append(f"{stats['header_footer_parts']} phần header/footer.")
    if stats["revisions_inserted"] or stats["revisions_deleted"]:
        parts.append(f"Track changes: +{stats['revisions_inserted']}/"
                     f"-{stats['revisions_deleted']} (đã theo accepted view).")
    if stats["comments"]:
        parts.append(f"{stats['comments']} bình luận không trích xuất (schema chưa hỗ trợ).")
    if stats["embedded_objects"]:
        parts.append(f"{stats['embedded_objects']} đối tượng nhúng không thực thi/trích xuất.")
    if stats["blocks_dropped"]:
        parts.append(f"Giới hạn bộ nhớ: bỏ {stats['blocks_dropped']} khối.")
    if stats["images_ocr_empty"]:
        parts.append(f"{stats['images_ocr_empty']} ảnh OCR không trả về chữ (chưa chắc chắn).")
    if extractor.errors:
        parts.append(f"{len(extractor.errors)} lỗi trích xuất một phần.")
    return " ".join(parts)[:cfg.MAX_DETAIL_CHARS]


def _metadata(doc_info: dict, extractor: "_WordExtractor", total_chars: int,
              mode: str, pages: int | None, tables: list) -> dict:
    stats = extractor.stats
    images_total = sum(extractor.image_counts.values())
    return {
        "mode": mode,
        "file_name": doc_info.get("file_name"),
        "title": doc_info.get("title"),
        "page_count": pages,
        "pages_source": "docProps/app.xml" if pages else None,
        "words_meta": doc_info.get("words_meta"),
        "blocks": len(extractor.blocks),
        "tables": len(tables),
        "table_rows": sum(t.rows for t in tables),
        "images": {"unique": len(extractor.image_counts), "total": images_total,
                   "ocr_calls": stats["image_ocr_calls"],
                   "repeated": stats["images_repeated"],
                   "decorative_skipped": stats["images_decorative"],
                   "failed": stats["image_ocr_failed"], "empty": stats["images_ocr_empty"],
                   "external": stats["images_external"], "wmf_skipped": stats["wmf_skipped"],
                   "emf_no_text": stats["emf_no_text"],
                   "oversized": stats["images_oversized"] + stats["emf_oversized"]},
        "revisions": {"inserted": stats["revisions_inserted"],
                      "deleted": stats["revisions_deleted"],
                      "hidden_runs": stats["hidden_runs"]},
        "comments_not_extracted": stats["comments"],
        "embedded_objects": stats["embedded_objects"],
        "converted_from": doc_info.get("converted_from"),
        "macros_ignored": bool(doc_info.get("macros_ignored")),
        "extracted_chars": total_chars,
        "errors": extractor.errors[:20],
    }


def _assemble_result(extractor: "_WordExtractor", cfg: WordAdaptiveConfig,
                     converted_from: str | None) -> WordResult:
    from . import summarize as _summarize

    if converted_from:
        extractor.doc_info["converted_from"] = converted_from
    all_blocks = extractor.blocks
    tables = extractor.tables
    stats = extractor.stats

    # FULL eligibility is decided on the retained text: table blocks carry
    # every row while the document-wide row budget allows it.
    text_chars = sum(len(b.text.strip()) for b in all_blocks if b.text.strip())
    meaningful_rows = sum(t.rows for t in tables)
    pages = extractor.doc_info.get("pages_meta")
    retained_all = all(t.full_rows is not None for t in tables)
    semantic_pre = pages is not None and pages > cfg.FULL_EXTRACT_MAX_PAGES
    full_ok = (not semantic_pre and text_chars <= cfg.FULL_EXTRACT_MAX_CHARS
               and meaningful_rows <= cfg.FULL_EXTRACT_MAX_TABLE_ROWS and retained_all)
    has_failures, may_hide = _failure_state(extractor)

    if full_ok:
        mode = FULL_EXTRACTION
        blocks = [b for b in all_blocks if b.text.strip()]
        chunks = _full_chunks(blocks, cfg)
        detail = _full_detail(extractor.doc_info, extractor, text_chars, pages, cfg)
    else:
        mode = SEMANTIC_EXTRACTION
        # Compact rendering happens before the empty-text filter: table blocks
        # whose full rows exceeded the budget are replaced by their profile.
        for block in all_blocks:
            profile = block.table_profile
            if profile is not None:
                block.text = "\n".join(profile.render())
        blocks = [b for b in all_blocks if b.text.strip()]
        detail, chunks = _summarize.summarize_document(
            blocks, extractor.doc_info, cfg, text_chars)

    if not chunks:
        status = "FAILED" if (has_failures or extractor.errors) else "METADATA_ONLY"
        complete = False
        if not detail:
            detail = ("Tệp Word không có nội dung chữ/bảng/ảnh nào trích xuất được."
                      if not has_failures else "Trích xuất thất bại.")
    elif has_failures:
        status = "PARTIAL"
        complete = False
    elif may_hide or mode == SEMANTIC_EXTRACTION:
        status = "SUCCESS"
        complete = False
    else:
        status = "SUCCESS"
        complete = True

    if stats["comments"] and len(detail) + 60 <= cfg.MAX_DETAIL_CHARS:
        detail += f" ({stats['comments']} bình luận không trích xuất.)"
    metadata = _metadata(extractor.doc_info, extractor, text_chars, mode, pages, tables)
    requires_review = (status in ("PARTIAL", "FAILED")
                       or mode == SEMANTIC_EXTRACTION or not complete)
    return WordResult(chunks=chunks, page_count=pages, detail=detail, status=status,
                      complete=complete, mode=mode, metadata=metadata,
                      processing=_processing(cfg), requires_review=requires_review)


def _partial_result(extractor: "_WordExtractor", cfg: WordAdaptiveConfig,
                    detail: str) -> WordResult:
    blocks = [b for b in extractor.blocks if b.text.strip()]
    chunks = _full_chunks(blocks, cfg)
    total_chars = sum(len(b.text) for b in blocks)
    return WordResult(
        chunks=chunks, page_count=extractor.doc_info.get("pages_meta"),
        detail=detail + f" Đã giữ {len(blocks)} khối, {total_chars} ký tự.",
        status="PAUSED", complete=False, mode="INTERRUPTED",
        metadata=_metadata(extractor.doc_info, extractor, total_chars,
                           "INTERRUPTED", extractor.doc_info.get("pages_meta"),
                           extractor.tables),
        processing=_processing(cfg), requires_review=True)


def _extract_package(archive: zipfile.ZipFile, path: Path, docx_path: Path, ocr,
                     cfg: WordAdaptiveConfig, progress, cancel,
                     converted_from: str | None = None) -> WordResult:
    extractor = _WordExtractor(cfg, ocr, cancel, progress)
    extractor.archive = archive
    extractor.doc_info["file_name"] = path.name
    try:
        extractor._load_rels()
        extractor._load_app_metadata()
        extractor._load_comments()
        extractor._load_notes("word/footnotes.xml", "footnote")
        extractor._load_notes("word/endnotes.xml", "endnote")
        data = extractor._read_part("word/document.xml", required=True)
        if "word/vbaProject.bin" in archive.namelist():
            extractor.doc_info["macros_ignored"] = True   # never executed
        try:
            root = _parse(data)
        except Exception:
            root = _parse(data, recover=True)
            extractor.stats["xml_recovered"] += 1
            extractor.errors.append("document.xml hỏng một phần; đã đọc bằng parser phục hồi.")
        body = root.find(W + "body")
        if body is None:
            raise _PackageError("DOCX không có phần thân tài liệu.")
        extractor._load_headers_footers(docx_path)
        extractor._progress("body", elements=len(body))
        try:
            extractor._walk_body(body)
        except _CancelRequested:
            raise PausedWord(_partial_result(
                extractor, cfg, "Tạm dừng giữa tài liệu.")) from None
        extractor._progress("done", blocks=len(extractor.blocks),
                            tables=len(extractor.tables))
        return _assemble_result(extractor, cfg, converted_from)
    finally:
        if extractor._tmpdir is not None:
            extractor._tmpdir.cleanup()


# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------

def extract_word(path, ocr=None, *, config: WordAdaptiveConfig | None = None,
                 progress=None, cancel=None) -> WordResult:
    """Extract one Word document. Raises only for unreadable files (batch-level
    errors are the caller's responsibility, matching registry.extract)."""
    cfg = config or WordAdaptiveConfig()
    path = Path(path)
    suffix = path.suffix.casefold()
    if suffix not in WORD_EXTS:
        return WordResult(chunks=[], page_count=None,
                          detail=f"Đuôi định dạng Word chưa hỗ trợ: {suffix or '(không đuôi)'}",
                          status="UNSUPPORTED", complete=False, mode="NONE",
                          metadata={"file_name": path.name},
                          processing=_processing(cfg), requires_review=True)
    try:
        with path.open("rb") as stream:
            magic = stream.read(8)
    except OSError as error:
        return WordResult(chunks=[], page_count=None,
                          detail=f"Không đọc được tệp: {type(error).__name__}: {error}",
                          status="FAILED", complete=False, mode="NONE",
                          metadata={"file_name": path.name},
                          processing=_processing(cfg), requires_review=True)

    if magic.startswith(ZIP_MAGIC):
        try:
            archive = _open_package(path, cfg)
        except _PackageError as error:
            return WordResult(chunks=[], page_count=None, detail=str(error),
                              status="FAILED", complete=False, mode="NONE",
                              metadata={"file_name": path.name},
                              processing=_processing(cfg), requires_review=True)
        with archive:
            try:
                return _extract_package(archive, path, path, ocr, cfg, progress, cancel)
            except PausedWord:
                raise
            except (_PackageError, zipfile.BadZipFile, OSError, ValueError) as error:
                return WordResult(chunks=[], page_count=None,
                                  detail=f"{type(error).__name__}: {str(error)[:280]}",
                                  status="FAILED", complete=False, mode="NONE",
                                  metadata={"file_name": path.name},
                                  processing=_processing(cfg), requires_review=True)
            except Exception as error:  # document-level failures must not kill the batch
                return WordResult(chunks=[], page_count=None,
                                  detail=f"Lỗi không mong đợi: {type(error).__name__}: {str(error)[:280]}",
                                  status="FAILED", complete=False, mode="NONE",
                                  metadata={"file_name": path.name},
                                  processing=_processing(cfg), requires_review=True)

    if magic.startswith(OLE_MAGIC) and suffix in {".doc", ".docx", ".docm"}:
        # OLE tài liệu Word legacy (kể cả khi bị đổi đuôi thành .docx/.docm).
        with TemporaryDirectory(prefix="silver_doc_") as directory:
            try:
                converted = _convert_legacy_doc(path, Path(directory))
            except _PackageError as error:
                return WordResult(chunks=[], page_count=None, detail=str(error),
                                  status="UNSUPPORTED" if "LibreOffice" in str(error) else "FAILED",
                                  complete=False, mode="NONE",
                                  metadata={"file_name": path.name, "legacy": ".doc"},
                                  processing=_processing(cfg), requires_review=True)
            except (subprocess.SubprocessError, OSError) as error:
                return WordResult(chunks=[], page_count=None,
                                  detail=f"Chuyển đổi .doc thất bại: {type(error).__name__}: {error}",
                                  status="FAILED", complete=False, mode="NONE",
                                  metadata={"file_name": path.name, "legacy": ".doc"},
                                  processing=_processing(cfg), requires_review=True)
            try:
                with zipfile.ZipFile(converted) as archive:
                    return _extract_package(archive, path, converted, ocr, cfg,
                                            progress, cancel, converted_from=suffix)
            except PausedWord:
                raise
            except Exception as error:
                return WordResult(chunks=[], page_count=None,
                                  detail=f"Lỗi sau chuyển đổi .doc: {type(error).__name__}: {str(error)[:280]}",
                                  status="FAILED", complete=False, mode="NONE",
                                  metadata={"file_name": path.name, "legacy": ".doc"},
                                  processing=_processing(cfg), requires_review=True)

    return WordResult(chunks=[], page_count=None,
                      detail="Tệp Word .doc/.docm không đúng định dạng "
                             "(không phải ZIP OOXML hay OLE).",
                      status="FAILED", complete=False, mode="NONE",
                      metadata={"file_name": path.name},
                      processing=_processing(cfg), requires_review=True)


def fill_word_record(record: dict, path, ocr=None, *,
                     config: WordAdaptiveConfig | None = None,
                     pause_file=None, progress=None) -> WordResult:
    """Adapter mirroring pdf_adaptive.fill_pdf_record: processes one Word
    record and enriches the Silver record in place."""
    cancel = None
    if pause_file is not None:
        pause_path = Path(pause_file)
        cancel = lambda: pause_path.is_file()  # noqa: E731
    result = extract_word(path, ocr, config=config, progress=progress,
                          cancel=cancel)
    metadata = record.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata["word_adaptive"] = result.metadata
    record["metadata"] = metadata
    record["requires_review"] = bool(result.requires_review) or bool(record.get("requires_review"))
    return result