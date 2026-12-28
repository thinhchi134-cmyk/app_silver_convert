"""Stages 1-8 of the adaptive PowerPoint pipeline.

Presentation inspection (metadata only, never rendered), per-slide ordered
structure extraction (titles, text frames, tables, charts, grouped diagrams,
pictures with OCR, SmartArt diagram parts, speaker notes, OLE/media
placeholders, AlternateContent orphans), bounded table/chart profiling with
the shared Excel regex utilities and the word_adaptive TableProfile machinery,
embedded-image OCR through the existing engine (content-hash deduplicated),
archive safety and the FULL / SELECTIVE_COMPONENT_PROFILING /
HIERARCHICAL_SEMANTIC policy driver. Semantic compression lives in
``summarize.py``.

Deterministic and offline. Original files are never modified; macros and
embedded active content are never executed.
"""
from __future__ import annotations

import hashlib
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
from tempfile import TemporaryDirectory

from pptx.enum.shapes import MSO_SHAPE_TYPE, PP_PLACEHOLDER

from . import PptxAdaptiveConfig

# Table-information regexes are shared with the Excel semantic extractor
# (core.readers.excel_reader) so PPT tables profile with the same vocabulary.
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

# The table profile dataclass is reused verbatim from word_adaptive.
from ..word_adaptive.extract import TableProfile, mostly_text

FULL_EXTRACTION = "FULL_EXTRACTION"
SELECTIVE_COMPONENT_PROFILING = "SELECTIVE_COMPONENT_PROFILING"
HIERARCHICAL_SEMANTIC = "HIERARCHICAL_SEMANTIC"

PPT_EXTS = {".pptx", ".pptm", ".ppsx", ".ppt"}

# Block types (spec §5).
TITLE = "TITLE"
TEXT = "TEXT"
TABLE = "TABLE"
TABLE_PROFILE = "TABLE_PROFILE"
CHART = "CHART"
CHART_PROFILE = "CHART_PROFILE"
IMAGE_OCR = "IMAGE_OCR"
IMAGE_DESCRIPTION = "IMAGE_DESCRIPTION"
DIAGRAM = "DIAGRAM"
SMARTART = "SMARTART"
SPEAKER_NOTE = "SPEAKER_NOTE"
EMBEDDED_CONTENT = "EMBEDDED_CONTENT"
UNKNOWN = "UNKNOWN"

# OOXML namespaces.
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
P = "{http://schemas.openxmlformats.org/presentationml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
APP = "{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}"

DIAGRAM_DATA_RELTYPES = ("/diagramData",)
PACKAGE_RELTYPES = ("/package",)

OLE_MAGIC = b"\xd0\xcf\x11\xe0"
ZIP_MAGIC = b"PK\x03\x04"

CAPTION_RE = re.compile(r"^\s*(?:hình|bảng|biểu đồ|figure|fig\.?|table|tab\.?|sơ đồ|diagram|chart)\b",
                        re.IGNORECASE)
PROMPT_RE = re.compile(r"^(?:click to (?:edit|add)|nhấp để thêm|click to add text)", re.IGNORECASE)
JUNK_ALT_RE = re.compile(r"^(?:picture|image|img|photo|hình|ảnh|hình ảnh)\s*\d*$", re.IGNORECASE)
NUMERIC_CELL_RE = re.compile(r"^[+-]?[\d.,\s]+$")
TITLE_PLACEHOLDERS = (PP_PLACEHOLDER.TITLE, PP_PLACEHOLDER.CENTER_TITLE,
                      PP_PLACEHOLDER.VERTICAL_TITLE)
JUNK_PLACEHOLDERS = (PP_PLACEHOLDER.DATE, PP_PLACEHOLDER.FOOTER,
                     PP_PLACEHOLDER.SLIDE_NUMBER, PP_PLACEHOLDER.HEADER)
PICTURE_TYPES = (MSO_SHAPE_TYPE.PICTURE, MSO_SHAPE_TYPE.LINKED_PICTURE)
OLE_TYPES = (MSO_SHAPE_TYPE.EMBEDDED_OLE_OBJECT, MSO_SHAPE_TYPE.LINKED_OLE_OBJECT,
             MSO_SHAPE_TYPE.OLE_CONTROL_OBJECT)
MEDIA_TYPES = (MSO_SHAPE_TYPE.MEDIA, MSO_SHAPE_TYPE.WEB_VIDEO)


def _fmt(value) -> str:
    """Chart/table number formatting: integers stay integers, floats get a
    deterministic 6-significant-digit form (never invented precision)."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else f"{value:.6g}"
    if isinstance(value, int):
        return str(value)
    return str(value)


class _PackageError(Exception):
    """Encrypted/corrupt/invalid package; carries the user-facing message."""


class _CancelRequested(Exception):
    """Internal cancellation signal converted to PausedPpt by the driver."""


@dataclass
class ContentBlock:
    """Unified internal representation (spec §5). ``source``/``confidence``
    are only set when the engine actually reports them, never fabricated.
    ``slide`` is the 1-based slide number (0 = deck-level boilerplate)."""

    text: str
    block_type: str = TEXT
    section_path: tuple = ()
    source_location: str | None = None
    source: str = "pptx_text"      # pptx_text | ocr | emf_text | xml_text | alt
    confidence: float | None = None
    bbox: tuple | None = None      # image pixels, OCR rows only
    role: str | None = None        # scoring role: title/heading/note/...
    order: int = 0
    score: float = 0.0
    slide: int = 0
    table_profile: "TableProfile | None" = None
    chart_data: "ChartData | None" = None


@dataclass
class ChartData:
    """Cached chart facts extracted through python-pptx (never reconciled
    with an embedded workbook cache — that would require spreadsheet
    evaluation this module deliberately avoids)."""

    kind: str = ""
    title: str | None = None
    axis_titles: dict = field(default_factory=dict)
    series: list = field(default_factory=list)   # [(name, [values])]
    categories: list = field(default_factory=list)
    points: int = 0
    missing_values: int = 0
    oversized: bool = False
    truncated: bool = False
    embedded_workbook: bool = False

    def _header_line(self) -> str:
        names = [name or f"Chuỗi {i + 1}" for i, (name, _) in enumerate(self.series)]
        return "Danh mục | " + " | ".join(names)

    def render_full(self, cfg: PptxAdaptiveConfig) -> list:
        lines = [f"Biểu đồ {self.kind}"]
        if self.title:
            lines.append(f"Tiêu đề: {self.title}")
        if self.axis_titles:
            lines.append("Trục: " + " · ".join(f"{k}={v}"
                                               for k, v in self.axis_titles.items()))
        lines.append(f"Dữ liệu: {len(self.series)} chuỗi, {len(self.categories)} danh mục, "
                     f"{self.points} điểm"
                     + (f" · {self.missing_values} ô trống" if self.missing_values else ""))
        cap = cfg.MAX_CHART_ROWS_RENDER
        for i, cat in enumerate(self.categories[:cap]):
            values = " | ".join(_fmt(vals[i]) if i < len(vals) else ""
                                for _, vals in self.series)
            lines.append(f"{cat} | {values}")
        if len(self.categories) > cap:
            lines.append(f"(hiển thị {cap}/{len(self.categories)} dòng; "
                         "phần còn lại nằm trong tệp gốc)")
        if self.truncated:
            lines.append("(biểu đồ rất lớn, chỉ quét có giới hạn)")
        if self.embedded_workbook:
            lines.append("(biểu đồ kèm workbook nhúng — chỉ dùng dữ liệu cache, không đối chiếu)")
        return lines

    def render_compact(self, cfg: PptxAdaptiveConfig) -> list:
        lines = [f"Biểu đồ {self.kind} — profile"]
        if self.title:
            lines.append(f"Tiêu đề: {self.title}")
        if self.axis_titles:
            lines.append("Trục: " + " · ".join(f"{k}={v}"
                                               for k, v in self.axis_titles.items()))
        lines.append(f"{len(self.series)} chuỗi, {len(self.categories)} danh mục, "
                     f"{self.points} điểm dữ liệu"
                     + (" (biểu đồ lớn, profile thay vì toàn bộ dữ liệu)" if self.oversized else ""))
        for name, values in self.series:
            nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if not nums:
                continue
            lines.append(f"Chuỗi '{name or '?'}': n={len(nums)}, min={_fmt(min(nums))}, "
                         f"max={_fmt(max(nums))}, TB={_fmt(sum(nums) / len(nums))}, "
                         f"đầu={_fmt(nums[0])}, cuối={_fmt(nums[-1])}")
        if self.truncated:
            lines.append("(biểu đồ rất lớn, chỉ quét có giới hạn)")
        if self.embedded_workbook:
            lines.append("(biểu đồ kèm workbook nhúng — chỉ dùng dữ liệu cache, không đối chiếu)")
        return lines


@dataclass
class PptResult:
    chunks: list
    page_count: int | None     # reliable slide count or None
    detail: str
    status: str
    complete: bool
    mode: str
    metadata: dict
    processing: dict
    requires_review: bool = False


class PausedPpt(Exception):
    """Cancellation/pause requested mid-deck; carries the partial result."""

    def __init__(self, result: PptResult):
        super().__init__("paused")
        self.result = result


def _processing(cfg: PptxAdaptiveConfig) -> dict:
    blob = json.dumps(asdict(cfg), sort_keys=True, default=str)
    return {"parser_name": "pptx-adaptive", "parser_version": "pptx-adaptive-1.0",
            "config_hash": hashlib.sha256(blob.encode("utf-8")).hexdigest()}


def _xml_parser(recover: bool = False):
    """lxml parser with entity resolution, network access and DTD loading
    disabled (spec archive safety)."""
    from lxml import etree

    return etree.XMLParser(resolve_entities=False, no_network=True,
                           load_dtd=False, dtd_validation=False,
                           huge_tree=False, recover=recover)


def _parse(data: bytes, recover: bool = False):
    from lxml import etree

    return etree.fromstring(data, _xml_parser(recover))


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


# --------------------------------------------------------------------------
# Stage 1: inspection + archive access
# --------------------------------------------------------------------------

def _open_package(path: Path, cfg: PptxAdaptiveConfig) -> zipfile.ZipFile:
    with path.open("rb") as stream:
        magic = stream.read(8)
    if magic.startswith(OLE_MAGIC):
        # OLE compound file: password-encrypted OOXML (or a binary .ppt).
        raise _PackageError(
            "Tệp PowerPoint được mã hóa bằng mật khẩu (hoặc .ppt nhị phân); "
            "không trích xuất nội dung, tệp gốc giữ nguyên.")
    if not magic.startswith(ZIP_MAGIC):
        raise _PackageError("Tệp không phải ZIP OOXML hợp lệ (PPTX hỏng hoặc định dạng lạ).")
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError, ValueError) as error:
        raise _PackageError(f"ZIP PPTX hỏng: {type(error).__name__}: {error}") from error
    infos = archive.infolist()
    if len(infos) > cfg.MAX_ZIP_ENTRIES:
        archive.close()
        raise _PackageError(f"ZIP có quá nhiều thành phần (> {cfg.MAX_ZIP_ENTRIES}).")
    return archive


def _soffice() -> str | None:
    """Same discovery as word_adaptive (core.converters.archives)."""
    configured = os.environ.get("SILVER_SOFFICE")
    executable = configured or shutil.which("soffice") or shutil.which("libreoffice")
    if not executable:
        installed = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / \
            "LibreOffice/program/soffice.exe"
        executable = str(installed) if installed.is_file() else None
    return executable or None


def _convert_legacy_ppt(path: Path, directory: Path) -> Path:
    """Convert a binary .ppt/.pps to .pptx with an already-installed
    LibreOffice into a private temp copy (never touches the original)."""
    executable = _soffice()
    if not executable:
        raise _PackageError(
            "PPT legacy cần LibreOffice (soffice) để chuyển đổi; máy không có. "
            "Cài LibreOffice hoặc đặt biến SILVER_SOFFICE để hỗ trợ .ppt.")
    source = directory / ("source" + path.suffix.lower())
    shutil.copyfile(path, source)
    result = subprocess.run(
        [executable, f"-env:UserInstallation={(directory / 'profile').as_uri()}",
         "--headless", "--convert-to", "pptx", "--outdir", str(directory), str(source)],
        capture_output=True, text=True, errors="replace", timeout=300,
    )
    converted = source.with_suffix(".pptx")
    if result.returncode or not converted.is_file() or not converted.stat().st_size:
        raise _PackageError(
            f"LibreOffice chuyển đổi .ppt thất bại: {(result.stderr or result.stdout)[-300:]}")
    return converted


# --------------------------------------------------------------------------
# Stages 2-7: per-slide ordered structure extraction
# --------------------------------------------------------------------------

class _PptExtractor:
    def __init__(self, cfg: PptxAdaptiveConfig, ocr, cancel, progress):
        self.cfg = cfg
        self.ocr = ocr
        self.cancel = cancel
        self.progress = progress
        self.archive: zipfile.ZipFile | None = None
        self.blocks: list = []
        self.tables: list = []
        self.charts: list = []
        self.errors: list = []
        self.stats: Counter = Counter()
        self.image_cache: dict = {}     # sha256 -> first-occurrence blocks
        self.image_counts: Counter = Counter()
        self.doc_info: dict = {}
        self._order = 0
        self._section_path: tuple = ()
        self._last_title: str | None = None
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
                raise _PackageError(f"Thiếu thành phần bắt buộc {name} trong PPTX.")
            return None
        if info.file_size > cfg.MAX_PART_BYTES:
            raise _PackageError(f"Thành phần {name} vượt giới hạn giải nén.")
        if self._bytes_read + info.file_size > cfg.MAX_TOTAL_PART_BYTES:
            raise _PackageError("Tổng dung lượng thành phần PPTX vượt giới hạn.")
        with self.archive.open(info) as stream:
            data = stream.read(cfg.MAX_PART_BYTES + 1)
        if len(data) > cfg.MAX_PART_BYTES:
            raise _PackageError(f"Thành phần {name} vượt giới hạn giải nén.")
        self._bytes_read += len(data)
        return data

    def _add(self, block: ContentBlock):
        block.order = self._order
        self._order += 1
        if not block.section_path:
            block.section_path = self._section_path
        if len(self.blocks) >= self.cfg.GLOBAL_MAX_BLOCKS:
            self.stats["blocks_dropped"] += 1
            return
        self.blocks.append(block)
        if block.block_type == TITLE:
            first = block.text.strip().split("\n", 1)[0][:120]
            if first:
                self._last_title = first

    def _temp_blob(self, name: str, blob: bytes) -> Path:
        """Shared per-document temp dir for EMF native-text reading (the only
        case needing a file); cleaned up by the driver."""
        if self._tmpdir is None:
            self._tmpdir = TemporaryDirectory(prefix="silver_ppt_")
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

    # -- metadata -----------------------------------------------------------

    def _load_core_metadata(self, prs):
        try:
            props = prs.core_properties
            for attribute, key in (("title", "title"), ("author", "author"),
                                   ("subject", "subject"), ("keywords", "keywords"),
                                   ("category", "category"),
                                   ("last_modified_by", "last_modified_by")):
                value = getattr(props, attribute, None)
                if value:
                    self.doc_info[key] = str(value)
            for attribute in ("created", "modified", "revision"):
                value = getattr(props, attribute, None)
                if value is not None:
                    self.doc_info[attribute] = str(value)
        except Exception:
            pass

    def _load_app_metadata(self):
        data = self._read_part("docProps/app.xml")
        if data is None:
            return
        try:
            root = _parse(data)
        except Exception:
            return
        node = root.find(APP + "Slides")
        if node is not None and (node.text or "").strip().isdigit():
            value = int(node.text.strip())
            if value > 0:
                self.doc_info["slides_meta"] = value

    # -- layout/master boilerplate (once per deck, never per slide) ----------

    def _load_boilerplate(self, prs):
        stats = self.stats
        seen: set = set()
        texts: list = []

        def collect(shapes):
            for shape in shapes:
                try:
                    if shape.is_placeholder:
                        pht = shape.placeholder_format.type
                        if pht in JUNK_PLACEHOLDERS or pht in TITLE_PLACEHOLDERS:
                            continue
                    if not shape.has_text_frame:
                        continue
                    text = " ".join(shape.text_frame.text.split())
                    if not text or PROMPT_RE.match(text) or text in seen:
                        continue
                    seen.add(text)
                    texts.append(text)
                except Exception:
                    stats["boilerplate_failed"] += 1

        try:
            masters = list(prs.slide_masters)
        except Exception:
            stats["boilerplate_failed"] += 1
            masters = []
        for master in masters:
            try:
                collect(master.shapes)
                for layout in master.slide_layouts:
                    collect(layout.shapes)
            except Exception:
                stats["boilerplate_failed"] += 1
        joined = "\n".join(texts)[:4000]
        if joined:
            self._add(ContentBlock(text=joined, block_type=TEXT, role="boilerplate",
                                   slide=0, source_location="layout/master"))
            stats["boilerplate_parts"] = len(texts)

    # -- slides ---------------------------------------------------------------

    def _process_presentation(self, prs, slide_count: int):
        self._progress("slides", count=slide_count)
        for index, slide in enumerate(prs.slides):
            self._check_cancel()
            self._process_slide(slide, index + 1)
        self._progress("done", blocks=len(self.blocks), tables=len(self.tables),
                       charts=len(self.charts))

    def _process_slide(self, slide, number: int):
        stats = self.stats
        hidden = slide.element.get("show") == "0"
        if hidden:
            stats["hidden_slides"] += 1
        label = f"Slide {number}" + (" (ẩn)" if hidden else "")
        blocks_before = len(self.blocks)

        title_text = None
        for shape in slide.shapes:
            if not shape.is_placeholder:
                continue
            try:
                pht = shape.placeholder_format.type
            except Exception:
                pht = None
            if pht in TITLE_PLACEHOLDERS and shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    title_text = " ".join(text.split())[:200]
                    break
        self._section_path = (title_text or label,)
        if title_text:
            self._add(ContentBlock(text=title_text, block_type=TITLE, role="title",
                                   slide=number, source_location=f"slide{number}:title"))

        try:
            shapes = list(slide.shapes)
        except Exception as error:
            stats["slide_failed"] += 1
            self.errors.append(f"slide {number}: {type(error).__name__}: {error}"[:200])
            shapes = []
        shapes.sort(key=lambda sh: (sh.top if sh.top is not None else 0,
                                    sh.left if sh.left is not None else 0))
        for shape in shapes:
            self._check_cancel()
            if shape.is_placeholder:
                try:
                    pht = shape.placeholder_format.type
                except Exception:
                    pht = None
                if pht in TITLE_PLACEHOLDERS and shape.has_text_frame \
                        and title_text and _norm(shape.text_frame.text)[:200] == _norm(title_text):
                    continue        # already extracted as the slide title
            self._process_shape(shape, number)

        self._load_diagrams(slide, number)
        self._harvest_alt_content(slide, number)
        self._load_notes(slide, number)
        self._section_path = ()
        if len(self.blocks) == blocks_before:
            stats["empty_slides"] += 1

    def _process_shape(self, shape, number: int, depth: int = 0):
        stats = self.stats
        shape_type = shape.shape_type
        if shape_type == MSO_SHAPE_TYPE.GROUP:
            self._process_group(shape, number, depth)
        elif getattr(shape, "has_table", False):
            self._process_table(shape.table, number)
        elif getattr(shape, "has_chart", False):
            self._process_chart(shape.chart, number)
        elif shape_type in PICTURE_TYPES:
            self._process_picture(shape, number)
        elif shape_type in OLE_TYPES:
            self._process_ole(shape, number)
        elif shape_type in MEDIA_TYPES:
            stats["media_objects"] += 1
        elif shape_type == MSO_SHAPE_TYPE.DIAGRAM:
            pass                    # text harvested from the diagram data part
        elif getattr(shape, "has_text_frame", False):
            self._process_text_shape(shape, number)
        else:
            stats["other_shapes"] += 1

    def _process_group(self, shape, number: int, depth: int):
        stats = self.stats
        stats["groups"] += 1
        if depth >= self.cfg.MAX_RECURSION_DEPTH:
            stats["depth_limited"] += 1
            return
        text_children: list = []
        try:
            children = list(shape.shapes)
        except Exception:
            stats["group_failed"] += 1
            return
        children.sort(key=lambda sh: (sh.top if sh.top is not None else 0,
                                      sh.left if sh.left is not None else 0))
        for child in children:
            self._check_cancel()
            child_type = child.shape_type
            if child_type == MSO_SHAPE_TYPE.GROUP:
                self._process_group(child, number, depth + 1)
            elif getattr(child, "has_table", False):
                self._process_table(child.table, number)
            elif getattr(child, "has_chart", False):
                self._process_chart(child.chart, number)
            elif child_type in PICTURE_TYPES:
                self._process_picture(child, number)
            elif child_type in OLE_TYPES:
                self._process_ole(child, number)
            elif child_type in MEDIA_TYPES:
                stats["media_objects"] += 1
            elif getattr(child, "has_text_frame", False) and child.text_frame.text.strip():
                text_children.append(" ".join(child.text_frame.text.split()))
            else:
                stats["other_shapes"] += 1
        if text_children:
            # A grouped figure is one semantic unit: its labels are kept
            # together instead of being scattered as isolated fragments.
            self._add(ContentBlock(text="\n".join(text_children)[:8000],
                                   block_type=DIAGRAM, role="diagram", slide=number,
                                   source_location=f"slide{number}:group"))

    def _process_text_shape(self, shape, number: int):
        text = shape.text_frame.text.strip()
        if not text:
            return
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        cleaned = "\n".join(lines)[:20000]
        if not cleaned:
            return
        role = "caption" if CAPTION_RE.match(lines[0]) else "paragraph"
        self._add(ContentBlock(text=cleaned, block_type=TEXT, role=role,
                               slide=number,
                               source_location=f"slide{number}:{shape.shape_id or shape.name}"))

    # -- pictures / OCR -------------------------------------------------------

    def _alt_text(self, shape) -> str | None:
        for element in shape._element.iter():
            if element.tag.endswith("}cNvPr"):
                descr = (element.get("descr") or "").strip()
                if not descr or JUNK_ALT_RE.match(descr) or descr == shape.name:
                    return None
                return descr[:500]
        return None

    def _process_picture(self, shape, number: int):
        stats = self.stats
        descr = self._alt_text(shape)
        if descr:
            self._add(ContentBlock(text=descr, block_type=IMAGE_DESCRIPTION,
                                   role="caption", source="alt", slide=number,
                                   source_location=f"slide{number}:alt"))
        try:
            image = shape.image
            blob = image.blob
            size = image.size
            suffix = (image.ext or "").casefold()
        except Exception as error:
            # External/linked pictures are never fetched (archive safety).
            if shape.shape_type == MSO_SHAPE_TYPE.LINKED_PICTURE:
                stats["images_external"] += 1
            elif isinstance(error, KeyError):
                stats["images_broken_reference"] += 1
            else:
                stats["images_unreadable"] += 1
                self.errors.append(
                    f"image: {type(error).__name__}: {error}"[:200])
            return
        if not suffix:
            content_type = ""
            try:
                content_type = (image.content_type or "").casefold()
            except Exception:
                pass
            if "emf" in content_type:
                suffix = "emf"
            elif "wmf" in content_type:
                suffix = "wmf"
        digest = hashlib.sha256(blob).hexdigest()
        self.image_counts[digest] += 1
        if self.cfg.ENABLE_IMAGE_DEDUPLICATION and digest in self.image_cache:
            stats["images_repeated"] += 1
            for block in self.image_cache[digest]:
                self._add(replace(block, slide=number,
                                  source_location=f"slide{number}:image(lặp lại)"))
            return
        blocks = self._ocr_image(blob, suffix, size)
        if blocks:
            self.image_cache[digest] = blocks
        for block in blocks:
            self._add(replace(block, slide=number,
                              source_location=f"slide{number}:image"))

    def _ocr_image(self, blob: bytes, suffix: str, size) -> list:
        cfg = self.cfg
        stats = self.stats
        if suffix == "emf":
            if len(blob) > cfg.MAX_EMF_BYTES:
                stats["emf_oversized"] += 1
                return []
            try:
                from core.ocr.emf_text import native_lines

                rows = native_lines(self._temp_blob("x.emf", blob))
            except Exception as error:
                stats["emf_failed"] += 1
                self.errors.append(f"EMF: {type(error).__name__}: {error}"[:200])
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
        if suffix == "wmf":
            stats["wmf_skipped"] += 1            # no supported parser: recorded
            return []
        if size:
            width, height = size
            pixels = width * height
            if pixels > cfg.MAX_IMAGE_PIXELS:
                stats["images_oversized"] += 1
                return []
            if min(width, height) < cfg.MIN_OCR_IMAGE_SIDE or pixels < cfg.MIN_OCR_IMAGE_AREA:
                stats["images_decorative"] += 1   # reliably decorative: no OCR
                return []
        if len(blob) > cfg.MAX_IMAGE_BYTES:
            stats["images_oversized"] += 1
            return []
        if stats["image_ocr_calls"] >= cfg.MAX_OCR_IMAGES:
            stats["images_cap_reached"] += 1
            return []
        if self.ocr is None or not cfg.ENABLE_IMAGE_OCR:
            # Decorative images were already filtered above: only images that
            # could carry text are counted here (completeness flag).
            stats["images_no_ocr"] += 1
            return []
        try:
            rows = self.ocr.image(BytesIO(blob))
        except Exception as error:
            stats["image_ocr_failed"] += 1
            self.errors.append(f"OCR: {type(error).__name__}: {error}"[:200])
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

    # -- OLE / media placeholders ----------------------------------------------

    def _process_ole(self, shape, number: int):
        stats = self.stats
        stats["embedded_objects"] += 1
        label = ""
        try:
            for element in shape._element.iter():
                if element.tag.endswith("}oleObj"):
                    label = (element.get("progId") or "").strip()
                    break
        except Exception:
            pass
        kind = "liên kết ngoài" if shape.shape_type == MSO_SHAPE_TYPE.LINKED_OLE_OBJECT \
            else "nhúng"
        text = f"Nội dung OLE {kind}: {label or shape.name} — không trích xuất chi tiết"
        self._add(ContentBlock(text=text, block_type=EMBEDDED_CONTENT, role="embedded",
                               slide=number, source_location=f"slide{number}:ole"))

    # -- tables ------------------------------------------------------------------

    def _process_table(self, table, number: int):
        cfg = self.cfg
        stats = self.stats
        if len(self.tables) >= cfg.MAX_TABLES:
            stats["tables_capped"] += 1
            return
        profile = TableProfile(index=len(self.tables) + 1, title=self._last_title)
        profile.full_rows = []
        self.tables.append(profile)
        column_numbers: dict = {}
        header_seen = False
        for row in table.rows:
            if profile.rows >= cfg.MAX_TABLE_ROWS_SCAN:
                profile.truncated = True
                stats["tables_truncated"] += 1
                break
            self._check_cancel()
            values = []
            for cell in row.cells:
                if cell.is_spanned:
                    # Merged-cell continuation: the origin value is never
                    # duplicated (same rule as Word vMerge continuations).
                    values.append("")
                else:
                    try:
                        values.append(" ".join(cell.text.split()))
                    except Exception:
                        values.append("")
            self._table_row(profile, values, column_numbers, header_seen)
            if profile.headers:
                header_seen = True
        self._finalize_table(profile, column_numbers)
        if profile.rows or profile.headers or profile.facts:
            self._add(ContentBlock(text="", block_type=TABLE, role="table",
                                   slide=number,
                                   source_location=f"slide{number}:table#{profile.index}",
                                   table_profile=profile))
        else:
            stats["empty_tables"] += 1
            self.tables.pop()

    def _table_row(self, profile: TableProfile, values: list,
                   column_numbers: dict, header_seen: bool):
        cfg = self.cfg
        non_empty = [v for v in values if v]
        if not non_empty:
            return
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
            if cfg.ENABLE_COMPONENT_PROFILING \
                    and profile.rows > cfg.TABLE_PROFILE_THRESHOLD_ROWS:
                # Oversized table: compact profile instead of every literal
                # row (spec §6); recorded so completeness stays honest.
                profile.full_rows = None
                self.stats["tables_profiled"] += 1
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

    # -- charts --------------------------------------------------------------------

    def _process_chart(self, chart, number: int):
        cfg = self.cfg
        stats = self.stats
        data = ChartData()
        try:
            chart_type = chart.chart_type
            data.kind = getattr(chart_type, "name", None) or str(chart_type)
        except Exception:
            data.kind = "?"
            stats["chart_failed"] += 1
        if chart.has_title:
            try:
                data.title = " ".join(chart.chart_title.text_frame.text.split())[:200] or None
            except Exception:
                pass
        try:
            element = chart.element
            for key, xpath in (("trục-ngang", ".//c:catAx//c:title//a:t"),
                               ("trục-dọc", ".//c:valAx//c:title//a:t"),
                               ("trục-chuỗi", ".//c:serAx//c:title//a:t")):
                texts = [str(node.text or "").strip() for node in element.xpath(xpath)]
                joined = " ".join(part for part in texts if part)
                if joined:
                    data.axis_titles[key] = joined[:120]
        except Exception:
            stats["chart_axis_title_failed"] += 1
        try:
            for rel in chart.part.rels.values():
                if not getattr(rel, "is_external", False) \
                        and rel.reltype.endswith(PACKAGE_RELTYPES):
                    data.embedded_workbook = True
                    break
        except Exception:
            pass
        try:
            for plot in chart.plots:
                try:
                    cats = [str(category) for category in plot.categories]
                except Exception:
                    cats = []
                if cats and not data.categories:
                    data.categories = cats[:500]
                for series in plot.series:
                    self._check_cancel()
                    try:
                        name = series.name or ""
                        raw = list(series.values)
                    except Exception:
                        stats["chart_series_failed"] += 1
                        continue
                    values = []
                    for value in raw:
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            values.append(value)
                        elif value is not None:
                            data.missing_values += 1
                    data.points += len(values)
                    if data.points > cfg.MAX_CHART_POINTS_SCAN:
                        data.truncated = True
                        stats["charts_truncated"] += 1
                        break
                    data.series.append((str(name)[:80], values))
        except Exception as error:
            stats["chart_failed"] += 1
            self.errors.append(f"chart: {type(error).__name__}: {error}"[:200])
        if cfg.ENABLE_COMPONENT_PROFILING and data.points > cfg.CHART_PROFILE_THRESHOLD_POINTS:
            data.oversized = True
            stats["charts_profiled"] += 1
        self.charts.append(data)
        self._add(ContentBlock(text="", block_type=CHART, role="chart", slide=number,
                               source_location=f"slide{number}:chart#{len(self.charts)}",
                               chart_data=data))

    # -- SmartArt diagram parts ------------------------------------------------------

    def _load_diagrams(self, slide, number: int):
        stats = self.stats
        try:
            rels = list(slide.part.rels.values())
        except Exception:
            return
        for rel in rels:
            blob = None
            try:
                if getattr(rel, "is_external", False):
                    continue
                if not rel.reltype.endswith(DIAGRAM_DATA_RELTYPES):
                    continue
                blob = rel.target_part.blob
            except Exception as error:
                stats["smartart_failed"] += 1
                self.errors.append(f"smartart: {type(error).__name__}: {error}"[:200])
                continue
            try:
                root = _parse(blob)
            except Exception:
                try:
                    root = _parse(blob, recover=True)
                    stats["xml_recovered"] += 1
                except Exception as error:
                    stats["smartart_failed"] += 1
                    self.errors.append(f"smartart: {type(error).__name__}: {error}"[:200])
                    continue
            texts = []
            for node in root.iter(A + "t"):
                text = (node.text or "").strip()
                if text:
                    texts.append(text)
            joined = "\n".join(dict.fromkeys(texts))[:4000]
            if joined:
                self._add(ContentBlock(text=joined, block_type=SMARTART, role="diagram",
                                       slide=number,
                                       source_location=f"slide{number}:smartart"))
                stats["smartart_parts"] += 1

    # -- AlternateContent orphans (python-pptx is blind to them) --------------------

    def _harvest_alt_content(self, slide, number: int):
        stats = self.stats
        harvested = 0
        seen_local: set = set()
        try:
            alternates = list(slide.element.iter(MC + "AlternateContent"))
        except Exception:
            stats["alt_content_failed"] += 1
            return
        for alternate in alternates:
            for choice in alternate.iter(MC + "Choice"):
                for paragraph in choice.iter(A + "p"):
                    text = "".join(node.text or "" for node in paragraph.iter(A + "t"))
                    text = " ".join(text.split())
                    if not text:
                        continue
                    key = _norm(text)
                    if key in seen_local:
                        continue
                    seen_local.add(key)
                    self._add(ContentBlock(text=text[:4000], block_type=TEXT,
                                           role="paragraph", source="xml_text",
                                           slide=number,
                                           source_location=f"slide{number}:altContent"))
                    harvested += 1
                    if harvested >= 50:
                        break
        stats["alt_content_orphans"] += harvested

    # -- speaker notes ------------------------------------------------------------------

    def _load_notes(self, slide, number: int):
        stats = self.stats
        try:
            if not slide.has_notes_slide:
                return
            frame = slide.notes_slide.notes_text_frame
            if frame is None:
                return
            text = frame.text.strip()
        except Exception:
            stats["notes_failed"] += 1
            return
        if not text:
            return
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        cleaned = "\n".join(lines)[:8000]
        if not cleaned:
            return
        stats["notes_slides"] += 1
        self._add(ContentBlock(text=cleaned, block_type=SPEAKER_NOTE, role="note",
                               slide=number, source_location=f"slide{number}:notes"))

    # -- comments (counted, never merged into searchable content) ----------------------

    def _count_comment_parts(self):
        if self.archive is None:
            return
        count = 0
        try:
            names = self.archive.namelist()
        except Exception:
            return
        for name in names:
            if name.startswith("ppt/comments/") or name.startswith("ppt/threadedComments/"):
                count += 1
        self.stats["comments"] += count


# --------------------------------------------------------------------------
# Stage 8: mode policy + assembly
# --------------------------------------------------------------------------

def _render_components(extractor: "_PptExtractor", mode: str,
                       cfg: PptxAdaptiveConfig) -> int:
    """Set every block's final text for the chosen mode and return the
    effective character count used by the policy decision."""
    semantic = mode == HIERARCHICAL_SEMANTIC
    effective = 0
    for block in extractor.blocks:
        profile = block.table_profile
        if profile is not None:
            if profile.full_rows is None:
                block.block_type = TABLE_PROFILE
                block.text = "\n".join(profile.render())
            elif semantic:
                block.text = "\n".join(profile.render())
            else:
                block.text = "\n".join(profile.full_rows)
        elif block.chart_data is not None:
            chart = block.chart_data
            if chart.oversized or semantic:
                block.block_type = CHART_PROFILE
                block.text = "\n".join(chart.render_compact(cfg))
            else:
                block.text = "\n".join(chart.render_full(cfg))
        effective += len(block.text.strip())
    return effective


def _effective_chars(extractor: "_PptExtractor", cfg: PptxAdaptiveConfig) -> int:
    """Policy input: characters the deck would contribute once oversized
    components are rendered as their profiles (spec §6 recalculation)."""
    total = 0
    for block in extractor.blocks:
        profile = block.table_profile
        if profile is not None:
            if profile.full_rows is None:
                total += len("\n".join(profile.render()))
            else:
                total += sum(len(row) for row in profile.full_rows)
        elif block.chart_data is not None:
            chart = block.chart_data
            if chart.oversized:
                total += len("\n".join(chart.render_compact(cfg)))
            else:
                total += len("\n".join(chart.render_full(cfg)))
        else:
            total += len(block.text.strip())
    return total


def _failure_state(extractor: "_PptExtractor") -> tuple:
    """Return (has_failures, may_hide_content) for status/completeness."""
    stats = extractor.stats
    failure_keys = ("image_ocr_failed", "emf_failed", "xml_recovered", "notes_failed",
                    "slide_failed", "chart_failed", "chart_series_failed",
                    "chart_axis_title_failed", "smartart_failed", "images_unreadable",
                    "tables_truncated", "charts_truncated", "blocks_dropped",
                    "tables_capped", "depth_limited", "group_failed",
                    "alt_content_failed", "boilerplate_failed")
    has_failures = sum(stats[key] for key in failure_keys) > 0 or bool(extractor.errors)
    hide_keys = ("comments", "embedded_objects", "media_objects", "wmf_skipped",
                 "emf_no_text", "images_external", "images_broken_reference",
                 "images_cap_reached", "images_ocr_empty", "images_no_ocr",
                 "tables_profiled", "charts_profiled", "tables_truncated",
                 "charts_truncated", "blocks_dropped")
    return has_failures, sum(stats[key] for key in hide_keys) > 0


def _full_chunks(blocks: list, cfg: PptxAdaptiveConfig, mode: str) -> list:
    """FULL/SELECTIVE emission: every block in slide order, grouped
    mechanically per slide; no summarization, no truncation
    (fill_silver.split_chunks re-splits at MAX_CHUNK_CHARS without losing
    content). Chunk page_number is the slide number."""
    chunks: list = []
    group: list = []
    group_size = 0

    def flush():
        nonlocal group, group_size
        if group:
            content = "\n".join(b.text.strip() for b in group if b.text.strip())
            first_slide = next((b.slide for b in group if b.slide), None)
            # Section label: the real slide title, or the positional slide
            # label ("Slide N", "(ẩn)" included) — never an invented topic.
            section = next((b.section_path[0] for b in group if b.section_path), None)
            if content.strip():
                chunks.append({
                    "chunk_no": len(chunks) + 1,
                    "page_number": first_slide,
                    "section_title": section or (f"Slide {first_slide}"
                                                 if first_slide else "Presentation"),
                    "content": content,
                    "provenance": {"stage": "pptx_adaptive",
                                   "mode": "selective" if mode ==
                                   SELECTIVE_COMPONENT_PROFILING else "full",
                                   "block_types": sorted({b.block_type for b in group}),
                                   "sources": sorted({b.source for b in group})},
                })
        group = []
        group_size = 0

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        standalone = block.block_type in (TABLE, TABLE_PROFILE, IMAGE_OCR,
                                          CHART, CHART_PROFILE, SMARTART)
        starts_section = block.role in ("heading", "title", "caption")
        if group and block.slide and group[0].slide \
                and block.slide != group[0].slide:
            flush()          # slide boundary: page_number stays exact
        if standalone or (starts_section and group):
            flush()
        group.append(block)
        group_size += len(text)
        if group_size > 4 * cfg.MAX_CHUNK_CHARS and not standalone:
            flush()
    flush()
    return chunks


def _full_detail(doc_info: dict, extractor: "_PptExtractor", total_chars: int,
                 slides: int, cfg: PptxAdaptiveConfig, mode: str) -> str:
    stats = extractor.stats
    title = doc_info.get("title") or doc_info.get("file_name") or "Tệp PowerPoint"
    label = {"FULL_EXTRACTION": "full extraction",
             "SELECTIVE_COMPONENT_PROFILING": "trích xuất đầy đủ, profile thành phần quá lớn",
             }.get(mode, "trích xuất")
    parts = [f"{title} — {total_chars} ký tự trích xuất ({label})."]
    parts.append(f"{slides} slide.")
    if extractor.tables:
        parts.append(f"{len(extractor.tables)} bảng, "
                     f"{sum(t.rows for t in extractor.tables)} dòng dữ liệu.")
    if stats["tables_profiled"]:
        parts.append(f"{stats['tables_profiled']} bảng quá lớn được profile gọn.")
    if extractor.charts:
        parts.append(f"{len(extractor.charts)} biểu đồ.")
    if stats["charts_profiled"]:
        parts.append(f"{stats['charts_profiled']} biểu đồ quá nhiều điểm được profile gọn.")
    images = sum(extractor.image_counts.values())
    if images:
        parts.append(f"{images} ảnh nhúng, {stats['image_ocr_calls']} lượt OCR ảnh.")
    if stats["notes_slides"]:
        parts.append(f"{stats['notes_slides']} slide có ghi chú diễn giả.")
    if stats["smartart_parts"]:
        parts.append(f"{stats['smartart_parts']} phần SmartArt.")
    if stats["hidden_slides"]:
        parts.append(f"{stats['hidden_slides']} slide ẩn (vẫn trích xuất).")
    if stats["embedded_objects"]:
        parts.append(f"{stats['embedded_objects']} đối tượng OLE không trích xuất chi tiết.")
    if stats["media_objects"]:
        parts.append(f"{stats['media_objects']} video/âm thanh không trích xuất.")
    if stats["comments"]:
        parts.append(f"{stats['comments']} phần bình luận không trích xuất (schema chưa hỗ trợ).")
    if stats["blocks_dropped"]:
        parts.append(f"Giới hạn bộ nhớ: bỏ {stats['blocks_dropped']} khối.")
    if stats["images_ocr_empty"]:
        parts.append(f"{stats['images_ocr_empty']} ảnh OCR không trả về chữ (chưa chắc chắn).")
    if extractor.errors:
        parts.append(f"{len(extractor.errors)} lỗi trích xuất một phần.")
    return " ".join(parts)[:cfg.MAX_DETAIL_CHARS]


def _metadata(doc_info: dict, extractor: "_PptExtractor", total_chars: int,
              mode: str, slides: int) -> dict:
    stats = extractor.stats
    images_total = sum(extractor.image_counts.values())
    return {
        "mode": mode,
        "file_name": doc_info.get("file_name"),
        "title": doc_info.get("title"),
        "slide_count": slides,
        "slide_size_cm": doc_info.get("slide_size_cm"),
        "slides_meta": doc_info.get("slides_meta"),
        "blocks": len(extractor.blocks),
        "tables": len(extractor.tables),
        "table_rows": sum(t.rows for t in extractor.tables),
        "tables_profiled": stats["tables_profiled"],
        "charts": len(extractor.charts),
        "charts_profiled": stats["charts_profiled"],
        "images": {"unique": len(extractor.image_counts), "total": images_total,
                   "ocr_calls": stats["image_ocr_calls"],
                   "repeated": stats["images_repeated"],
                   "decorative_skipped": stats["images_decorative"],
                   "failed": stats["image_ocr_failed"], "empty": stats["images_ocr_empty"],
                   "external": stats["images_external"], "wmf_skipped": stats["wmf_skipped"],
                   "emf_no_text": stats["emf_no_text"],
                   "oversized": stats["images_oversized"] + stats["emf_oversized"]},
        "notes_slides": stats["notes_slides"],
        "smartart_parts": stats["smartart_parts"],
        "groups": stats["groups"],
        "hidden_slides": stats["hidden_slides"],
        "empty_slides": stats["empty_slides"],
        "alt_content_orphans": stats["alt_content_orphans"],
        "comments_not_extracted": stats["comments"],
        "embedded_objects": stats["embedded_objects"],
        "media_objects": stats["media_objects"],
        "converted_from": doc_info.get("converted_from"),
        "macros_ignored": bool(doc_info.get("macros_ignored")),
        "extracted_chars": total_chars,
        "errors": extractor.errors[:20],
    }


def _assemble_result(extractor: "_PptExtractor", cfg: PptxAdaptiveConfig,
                     converted_from: str | None, slides: int) -> PptResult:
    from . import summarize as _summarize

    if converted_from:
        extractor.doc_info["converted_from"] = converted_from
    extractor._count_comment_parts()
    all_blocks = extractor.blocks
    stats = extractor.stats

    # Policy (spec §6): component profiling first, then the character-volume
    # decision. Slide count alone never forces compression; it only chooses
    # between full emission (B) and hierarchical semantic extraction (C).
    effective = _effective_chars(extractor, cfg)
    if effective <= cfg.FULL_EXTRACT_MAX_CHARS:
        mode = FULL_EXTRACTION
    elif slides <= cfg.SLIDE_GROUPING_THRESHOLD:
        mode = SELECTIVE_COMPONENT_PROFILING
    else:
        mode = HIERARCHICAL_SEMANTIC
    text_chars = _render_components(extractor, mode, cfg)
    blocks = [b for b in all_blocks if b.text.strip()]
    has_failures, may_hide = _failure_state(extractor)

    if mode == HIERARCHICAL_SEMANTIC:
        detail, chunks = _summarize.summarize_slides(
            blocks, extractor.doc_info, cfg, text_chars)
    else:
        chunks = _full_chunks(blocks, cfg, mode)
        detail = _full_detail(extractor.doc_info, extractor, text_chars, slides, cfg, mode)

    if not chunks:
        status = "FAILED" if (has_failures or extractor.errors) else "METADATA_ONLY"
        complete = False
        if not detail:
            detail = ("Tệp PowerPoint không có nội dung chữ/bảng/biểu đồ/ảnh nào "
                      "trích xuất được." if not has_failures else "Trích xuất thất bại.")
    elif has_failures:
        status = "PARTIAL"
        complete = False
    elif may_hide or mode == HIERARCHICAL_SEMANTIC:
        status = "SUCCESS"
        complete = False
    else:
        status = "SUCCESS"
        complete = True

    if stats["comments"] and len(detail) + 60 <= cfg.MAX_DETAIL_CHARS:
        detail += f" ({stats['comments']} bình luận không trích xuất.)"
    extractor.doc_info["extraction_stats"] = dict(stats)
    metadata = _metadata(extractor.doc_info, extractor, text_chars, mode, slides)
    requires_review = (status in ("PARTIAL", "FAILED")
                       or mode == HIERARCHICAL_SEMANTIC or not complete)
    return PptResult(chunks=chunks, page_count=slides, detail=detail, status=status,
                     complete=complete, mode=mode, metadata=metadata,
                     processing=_processing(cfg), requires_review=requires_review)


def _partial_result(extractor: "_PptExtractor", cfg: PptxAdaptiveConfig,
                    detail: str, slides: int) -> PptResult:
    blocks = [b for b in extractor.blocks if b.text.strip()]
    chunks = _full_chunks(blocks, cfg, FULL_EXTRACTION)
    total_chars = sum(len(b.text) for b in blocks)
    return PptResult(
        chunks=chunks, page_count=slides,
        detail=detail + f" Đã giữ {len(blocks)} khối, {total_chars} ký tự.",
        status="PAUSED", complete=False, mode="INTERRUPTED",
        metadata=_metadata(extractor.doc_info, extractor, total_chars,
                           "INTERRUPTED", slides),
        processing=_processing(cfg), requires_review=True)


def _extract_package(archive: zipfile.ZipFile, path: Path, pptx_path: Path, ocr,
                     cfg: PptxAdaptiveConfig, progress, cancel,
                     converted_from: str | None = None) -> PptResult:
    from pptx import Presentation

    extractor = _PptExtractor(cfg, ocr, cancel, progress)
    extractor.archive = archive
    extractor.doc_info["file_name"] = path.name
    try:
        try:
            prs = Presentation(str(pptx_path))
        except Exception as error:
            raise _PackageError(
                f"python-pptx không mở được PPTX: {type(error).__name__}: {error}"
            ) from error
        slides = len(prs.slides)
        extractor.doc_info["slide_count"] = slides
        try:
            width, height = prs.slide_width, prs.slide_height
            if width and height:
                extractor.doc_info["slide_size_cm"] = (round(width / 360000, 1),
                                                       round(height / 360000, 1))
        except Exception:
            pass
        extractor._load_core_metadata(prs)
        extractor._load_app_metadata()
        extractor._load_boilerplate(prs)
        if "ppt/vbaProject.bin" in archive.namelist():
            extractor.doc_info["macros_ignored"] = True   # never executed
        try:
            extractor._process_presentation(prs, slides)
        except _CancelRequested:
            raise PausedPpt(_partial_result(
                extractor, cfg, "Tạm dừng giữa tài liệu.", slides)) from None
        return _assemble_result(extractor, cfg, converted_from, slides)
    finally:
        if extractor._tmpdir is not None:
            extractor._tmpdir.cleanup()


# --------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------

def extract_pptx(path, ocr=None, *, config: PptxAdaptiveConfig | None = None,
                 progress=None, cancel=None) -> PptResult:
    """Extract one PowerPoint deck. Raises only for unreadable files
    (batch-level errors are the caller's responsibility, matching
    registry.extract)."""
    cfg = config or PptxAdaptiveConfig()
    path = Path(path)
    suffix = path.suffix.casefold()
    if suffix not in PPT_EXTS:
        return PptResult(chunks=[], page_count=None,
                         detail=f"Đuôi định dạng PowerPoint chưa hỗ trợ: {suffix or '(không đuôi)'}",
                         status="UNSUPPORTED", complete=False, mode="NONE",
                         metadata={"file_name": path.name},
                         processing=_processing(cfg), requires_review=True)
    try:
        with path.open("rb") as stream:
            magic = stream.read(8)
    except OSError as error:
        return PptResult(chunks=[], page_count=None,
                         detail=f"Không đọc được tệp: {type(error).__name__}: {error}",
                         status="FAILED", complete=False, mode="NONE",
                         metadata={"file_name": path.name},
                         processing=_processing(cfg), requires_review=True)

    if magic.startswith(ZIP_MAGIC):
        try:
            archive = _open_package(path, cfg)
        except _PackageError as error:
            return PptResult(chunks=[], page_count=None, detail=str(error),
                             status="FAILED", complete=False, mode="NONE",
                             metadata={"file_name": path.name},
                             processing=_processing(cfg), requires_review=True)
        with archive:
            try:
                return _extract_package(archive, path, path, ocr, cfg, progress, cancel)
            except PausedPpt:
                raise
            except (_PackageError, zipfile.BadZipFile, OSError, ValueError) as error:
                return PptResult(chunks=[], page_count=None,
                                 detail=f"{type(error).__name__}: {str(error)[:280]}",
                                 status="FAILED", complete=False, mode="NONE",
                                 metadata={"file_name": path.name},
                                 processing=_processing(cfg), requires_review=True)
            except Exception as error:  # document-level failures must not kill the batch
                return PptResult(chunks=[], page_count=None,
                                 detail=f"Lỗi không mong đợi: {type(error).__name__}: {str(error)[:280]}",
                                 status="FAILED", complete=False, mode="NONE",
                                 metadata={"file_name": path.name},
                                 processing=_processing(cfg), requires_review=True)

    if magic.startswith(OLE_MAGIC) and suffix in {".ppt", ".pps", ".pptx", ".pptm", ".ppsx"}:
        # OLE tài liệu PowerPoint legacy (kể cả khi bị đổi đuôi).
        with TemporaryDirectory(prefix="silver_ppt_") as directory:
            try:
                converted = _convert_legacy_ppt(path, Path(directory))
            except _PackageError as error:
                message = str(error)
                missing = "máy không có" in message or "cài LibreOffice" in message
                detail = message if missing else (
                    "Tệp PowerPoint OLE không trích xuất được (có thể bị mã hóa "
                    f"bằng mật khẩu hoặc .ppt/.pps nhị phân hỏng). {message}")
                return PptResult(chunks=[], page_count=None, detail=detail,
                                 status="UNSUPPORTED" if missing else "FAILED",
                                 complete=False, mode="NONE",
                                 metadata={"file_name": path.name, "legacy": suffix},
                                 processing=_processing(cfg), requires_review=True)
            except (subprocess.SubprocessError, OSError) as error:
                return PptResult(chunks=[], page_count=None,
                                 detail=f"Chuyển đổi .ppt thất bại: {type(error).__name__}: {error}",
                                 status="FAILED", complete=False, mode="NONE",
                                 metadata={"file_name": path.name, "legacy": suffix},
                                 processing=_processing(cfg), requires_review=True)
            try:
                with zipfile.ZipFile(converted) as archive:
                    return _extract_package(archive, path, converted, ocr, cfg,
                                            progress, cancel, converted_from=suffix)
            except PausedPpt:
                raise
            except Exception as error:
                return PptResult(chunks=[], page_count=None,
                                 detail=f"Lỗi sau chuyển đổi .ppt: {type(error).__name__}: {str(error)[:280]}",
                                 status="FAILED", complete=False, mode="NONE",
                                 metadata={"file_name": path.name, "legacy": suffix},
                                 processing=_processing(cfg), requires_review=True)

    return PptResult(chunks=[], page_count=None,
                     detail="Tệp PowerPoint .ppt/.pptx không đúng định dạng "
                            "(không phải ZIP OOXML hay OLE).",
                     status="FAILED", complete=False, mode="NONE",
                     metadata={"file_name": path.name},
                     processing=_processing(cfg), requires_review=True)


def fill_ppt_record(record: dict, path, ocr=None, *,
                    config: PptxAdaptiveConfig | None = None,
                    pause_file=None, progress=None) -> PptResult:
    """Adapter mirroring word_adaptive.fill_word_record: processes one
    PowerPoint record and enriches the Silver record in place."""
    cancel = None
    if pause_file is not None:
        pause_path = Path(pause_file)
        cancel = lambda: pause_path.is_file()  # noqa: E731
    result = extract_pptx(path, ocr, config=config, progress=progress,
                          cancel=cancel)
    metadata = record.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata["ppt_adaptive"] = result.metadata
    record["metadata"] = metadata
    record["requires_review"] = bool(result.requires_review) or bool(record.get("requires_review"))
    return result