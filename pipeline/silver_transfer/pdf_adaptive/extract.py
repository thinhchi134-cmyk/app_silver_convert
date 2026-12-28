"""Stages 1-3 + driver of the adaptive PDF pipeline.

Document inspection, per-page feature analysis and routing, unified text
blocks (native PyMuPDF text + existing Tesseract/AERO OCR), FULL/SEMANTIC
policy selection and full-extraction chunking. Semantic compression lives in
``summarize.py``. Deterministic and offline: no VLM/LLM, no new OCR engine.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import AdaptiveConfig

# Routing categories (spec §5). They describe processing strategies, not
# strictly exclusive physical page types.
NATIVE_TEXT = "NATIVE_TEXT"
IMAGE_SCAN = "IMAGE_SCAN"
MIXED_CONTENT = "MIXED_CONTENT"
OCR_LAYER = "OCR_LAYER"
VECTOR_DRAWING = "VECTOR_DRAWING"
IMAGE_ONLY = "IMAGE_ONLY"
BLANK = "BLANK"
UNKNOWN = "UNKNOWN"
FAILED = "FAILED"
ROUTES = (NATIVE_TEXT, IMAGE_SCAN, MIXED_CONTENT, OCR_LAYER, VECTOR_DRAWING,
          IMAGE_ONLY, BLANK, UNKNOWN, FAILED)

FULL_EXTRACTION = "FULL_EXTRACTION"
SEMANTIC_EXTRACTION = "SEMANTIC_EXTRACTION"

# Shared source-grounded information patterns (used by bounded retention and
# by the semantic summarizer).
DATE_RE = re.compile(r"(?<!\d)(?:\d{1,2}[/.\-]\d{1,2}[/.\-](?:19|20)\d{2})(?!\d)")
STANDARD_RE = re.compile(
    r"\b(?:TCVN|ISO|ASTM|BS|EN|JIS|AASHTO|QCVN|TSVNDV|AS|SNI|DIN|JGJ|GB)[\s.:–-]?\d[\w.:–-]*",
    re.IGNORECASE)
IDENT_RE = re.compile(
    r"(?:"
    r"\b[A-Z]{1,5}[-/][A-Z0-9]{2,}(?:[-/][A-Z0-9.]{1,12})?\b"       # drawing/doc numbers
    r"|\b(?:H[ỐO]?\s*KHOAN|HK|BH|BH-)\s?[-:.]?\s?\d+[A-Za-z]?\b"     # borehole ids
    r"|\b(?:S[ỐO]|\d+(?:[.,]\d+)?)\s?(?:mm|cm|m|km|kg|kN|kPa|MPa|GPa|N\.mm|m2|m[²3]|cm2|cm[²2]|mm2|mm[²2]|t|%|V|A|W|VA|kVA|mAh|MHz|GHz|dB|m/s|km/h|°C)\b"
    r"|\d[\d.,]*\s?(?:VND|USD|EUR|JPY|đồng)\b"
    r")", re.IGNORECASE)

# Note/warning/appendix markers and section headings are matched on the
# accent-folded, case-folded first line so every diacritic spelling (LƯU Ý,
# Lưu ý, LƯU ý, ...) and OCR text without marks matches deterministically.
NOTE_WORDS = (
    "luu y", "canh bao", "than trong", "chu y", "note", "warning", "caution",
    "ket luan", "ken nghi", "de nghi", "recommendation", "conclusion",
    "phu luc", "muc luc", "appendix", "ghi chu", "doi tra", "tra cuu",
)
SECTION_WORDS = (
    "chuong", "phan ", "muc ", "dieu ", "section", "chapter", "article",
    "part ", "appendix", "phu luc", "muc luc", "table of contents", "noi dung",
    "contents", "tom tat", "summary", "ket luan", "conclusion", "phuong phap",
    "procedure", "mo ta", "description", "pham vi", "scope", "ket qua",
    "yeu cau", "requirement", "thiet ke", "design", "specification",
    "thong tin", "general", "nhiem vu", "objectives", "can cu", "co so",
    "thuyet minh", "do an", "du an", "ke hoach", "plan", "nhan xet",
    "danh gia", "evaluation", "tai lieu tham khao", "references",
)


def _folded_head(text: str, length: int = 80) -> str:
    from core.processing.unicode_normalizer import without_accents

    first = text.strip().split("\n", 1)[0][:length]
    return without_accents(first.casefold())


def is_note(text: str) -> bool:
    head = _folded_head(text)
    return any(head.startswith(word) or f" {word}" in head for word in NOTE_WORDS)


def is_section_word(text: str) -> bool:
    """True when the first line starts with a section/heading keyword."""
    head = _folded_head(text)
    return any(head.startswith(word) for word in SECTION_WORDS)


@dataclass
class TextBlock:
    """Unified internal representation of one extracted text unit.

    ``bbox`` uses the existing ``pdf_pixels_216dpi`` convention (same as
    core.ocr.ocr_router chunks). ``confidence`` is kept only when the source
    engine actually reports one; it is never fabricated and never compared
    across engines.
    """

    text: str
    page_number: int
    bbox: tuple | None = None
    source: str = "pdf_text"        # pdf_text | ocr | ocr_region
    confidence: float | None = None
    role: str | None = None         # assigned by structure analysis
    size: float | None = None       # median span size (native blocks only)
    score: float = 0.0              # assigned by the semantic summarizer


@dataclass
class PageProfile:
    page_number: int
    route: str = UNKNOWN
    state: str = "extracted"        # extracted | partial | failed | blank
    width: float = 0.0
    height: float = 0.0
    rotation: int = 0
    chars: int = 0
    ocr_calls: int = 0
    error: str | None = None
    features: dict = field(default_factory=dict)


@dataclass
class AdaptiveResult:
    chunks: list
    page_count: int
    detail: str
    status: str
    complete: bool
    mode: str
    metadata: dict
    processing: dict
    requires_review: bool = False


class PausedAdaptive(Exception):
    """Cancellation/pause requested between pages; carries partial result."""

    def __init__(self, result: AdaptiveResult):
        super().__init__("paused")
        self.result = result


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _processing(cfg: AdaptiveConfig) -> dict:
    blob = json.dumps(asdict(cfg), sort_keys=True, default=str)
    return {"parser_name": "pdf-adaptive", "parser_version": "pdf-adaptive-1.0",
            "config_hash": hashlib.sha256(blob.encode("utf-8")).hexdigest()}


# --------------------------------------------------------------------------
# Stage 1: document inspection
# --------------------------------------------------------------------------

def _inspect(doc, path) -> dict:
    try:
        meta = dict(doc.metadata or {})
    except Exception:
        meta = {}
    try:
        toc = doc.get_toc() or []
    except Exception:
        toc = []
    title = str(meta.get("title") or "").strip()
    return {
        "file_name": Path(path).name,
        "title": title or None,
        "author": str(meta.get("author") or "").strip() or None,
        "creation_date": meta.get("creationDate") or None,
        "toc": toc[:500],
    }


# --------------------------------------------------------------------------
# Stage 2: page-level feature analysis and routing
# --------------------------------------------------------------------------

def _page_features(doc, page) -> dict:
    import pymupdf

    from core.readers.pdf_reader import _font_inventory, _text_issues

    rect = page.rect
    area = max(1.0, rect.width * rect.height)
    text = page.get_text("text")
    total = len(text)
    bad = text.count("\ufffd") + sum(
        1 for c in text
        if unicodedata.category(c) == "Cc" and c not in "\t\n\r\f")
    fonts = _font_inventory(doc, page)
    issues = _text_issues(text, fonts)

    text_rects = []
    for block in page.get_text("blocks"):
        if block[6] == 0 and str(block[4]).strip():
            r = pymupdf.Rect(block[:4]) & rect
            if not r.is_empty:
                text_rects.append(r)

    rotation = page.rotation_matrix
    img_rects = []
    seen = set()
    try:
        infos = page.get_image_info()
    except Exception:
        infos = []
    for info in infos:
        try:
            r = (pymupdf.Rect(info["bbox"]) * rotation) & rect
        except Exception:
            continue
        if r.is_empty or min(r.width, r.height) < 6:
            continue
        key = tuple(round(v) for v in r)
        if key in seen:
            continue
        seen.add(key)
        img_rects.append(r)

    img_area = sum(r.get_area() for r in img_rects)
    covered = 0.0
    if img_rects and text_rects:
        for ir in img_rects:
            covered += sum((ir & tr).get_area() for tr in text_rects
                           if ir.intersects(tr))
        covered = min(covered, img_area)
    try:
        drawings = len(page.get_drawings())
    except Exception:
        drawings = 0

    return {
        "chars": len(text.strip()),
        "invalid_ratio": (bad / total) if total else 0.0,
        "issues": issues,
        "text_coverage": sum(r.get_area() for r in text_rects) / area,
        "image_count": len(img_rects),
        "image_coverage": img_area / area,
        "image_text_overlap": (covered / img_area) if img_area else 0.0,
        "drawings": drawings,
        "width": rect.width,
        "height": rect.height,
        "rotation": int(page.rotation),
    }


def _route_page(cfg: AdaptiveConfig, f: dict) -> str:
    if not cfg.ENABLE_PAGE_ROUTING:
        return NATIVE_TEXT if f["chars"] else IMAGE_SCAN
    has_text = f["chars"] > 0
    if not has_text:
        if f["image_count"] == 0 and f["drawings"] == 0:
            return BLANK
        if f["image_coverage"] >= cfg.SCAN_IMAGE_COVERAGE:
            return IMAGE_SCAN
        if f["image_count"] > 0:
            return IMAGE_ONLY
        return UNKNOWN
    if f["image_coverage"] >= cfg.SCAN_IMAGE_COVERAGE:
        # Raster full-trang kèm lớp chữ: lớp OCR có sẵn hoặc chữ ẩn trên scan.
        return OCR_LAYER
    if (f["image_coverage"] >= cfg.MIXED_IMAGE_COVERAGE
            and f["image_text_overlap"] < 0.8):
        return MIXED_CONTENT
    if f["drawings"] >= cfg.VECTOR_MIN_DRAWINGS and f["image_count"] == 0:
        return VECTOR_DRAWING
    return NATIVE_TEXT


def _layer_reliable(cfg: AdaptiveConfig, f: dict) -> bool:
    """Quality gate for an existing (possibly OCR) text layer."""
    if f["chars"] < cfg.NATIVE_MIN_CHARS:
        return False
    if f["invalid_ratio"] > cfg.DAMAGED_RATIO:
        return False
    damaged = ("control_characters", "replacement_character",
               "missing_unicode_map")
    return not any(issue in f["issues"] for issue in damaged)


# --------------------------------------------------------------------------
# Stage 3: unified extraction per route
# --------------------------------------------------------------------------

def _native_blocks(page, page_number) -> list[TextBlock]:
    """Native text with coordinates, sizes and PyMuPDF reading order."""
    import pymupdf

    from core.ocr.ocr_router import PDF_SCALE

    blocks: list[TextBlock] = []
    try:
        data = page.get_text("dict")
    except Exception:
        return blocks
    rotation = page.rotation_matrix
    for block in data.get("blocks", ()):
        if block.get("type") != 0:
            continue
        lines = []
        sizes = []
        for line in block.get("lines", ()):
            text = "".join(span.get("text", "") for span in line.get("spans", ()))
            if not text.strip():
                continue
            lines.append(text)
            for span in line.get("spans", ()):
                if str(span.get("text", "")).strip():
                    sizes.append(float(span.get("size") or 0.0))
        text = "\n".join(lines).strip()
        if not text:
            continue
        try:
            rect = (pymupdf.Rect(block["bbox"]) * rotation) & page.rect
            bbox = tuple(round(v * PDF_SCALE) for v in rect)
        except Exception:
            bbox = None
        sizes = [s for s in sizes if s > 0]
        size = sorted(sizes)[len(sizes) // 2] if sizes else None
        blocks.append(TextBlock(text=text, page_number=page_number,
                                bbox=bbox, source="pdf_text", size=size))
    return blocks


def _ocr_quality_ok(cfg: AdaptiveConfig, rows) -> bool:
    candidate = "\n".join(r.get("content", "") for r in rows)
    alpha = sum(c.isalpha() for c in candidate)
    bad = sum(1 for c in candidate
              if unicodedata.category(c) == "Cc" and c not in "\t\n\r\f")
    return (len(candidate.strip()) >= cfg.OCR_MIN_CHARS
            and alpha >= cfg.OCR_MIN_ALPHA and not bad)


def _ocr_blocks(cfg: AdaptiveConfig, page, ocr, page_number):
    """Bounded full-page OCR reusing the existing engine instance and the
    legacy adaptive retry policy (pdf_reader._ocr_candidate ordering).

    ``failure`` is returned only for actual engine exceptions: an empty OCR
    result is NOT a failure by itself (spec §5: empty OCR must not be
    silently treated as a blank page)."""
    rows: list = []
    failure = None
    calls = 0
    retry = getattr(ocr, "pdf_image_retry", None)
    large = max(page.rect.width, page.rect.height) > 2600
    order = (retry, ocr.pdf_page) if large else (ocr.pdf_page, retry)
    for read in order:
        if read is None:
            continue
        calls += 1
        try:
            found = [item for item in read(page)
                     if isinstance(item.get("content"), str) and item["content"].strip()]
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            continue
        if sum(len(z["content"]) for z in found) > sum(len(z["content"]) for z in rows):
            rows = found
        if _ocr_quality_ok(cfg, rows):
            break
    return rows, failure, calls


def _row_to_block(row, page_number, source="ocr") -> TextBlock:
    meta = row.get("provenance") or {}
    bbox = meta.get("bbox")
    confidence = meta.get("confidence")
    return TextBlock(text=str(row.get("content", "")).strip(),
                     page_number=page_number,
                     bbox=tuple(bbox) if bbox else None,
                     source=source,
                     confidence=float(confidence) if isinstance(confidence, (int, float)) else None)


def _overlap_fraction(inner, outer) -> float:
    try:
        import pymupdf
        a = pymupdf.Rect(inner)
        b = pymupdf.Rect(outer)
        if a.is_empty or b.is_empty:
            return 0.0
        return (a & b).get_area() / max(1.0, a.get_area())
    except Exception:
        return 0.0


def _dedup_vs_native(native: list[TextBlock], extra: list[TextBlock]) -> list[TextBlock]:
    """Drop OCR blocks already present in verified native text.

    Native text is never overwritten: only the unverified OCR side is removed
    when its normalized text matches or its box is mostly covered.
    """
    if not native or not extra:
        return extra
    native_texts = [normalized(b.text) for b in native if b.text.strip()]
    kept = []
    for block in extra:
        text = normalized(block.text)
        if not text:
            continue
        if any(text == nt or text in nt or nt in text
               for nt in native_texts if nt):
            continue
        if block.bbox and any(
                _overlap_fraction(block.bbox, nb.bbox) >= 0.5
                for nb in native if nb.bbox):
            continue
        kept.append(block)
    return kept


def _region_or_full_ocr(cfg: AdaptiveConfig, page, page_number, ocr, native,
                        stats: dict):
    """Region-level OCR of uncovered raster areas, else bounded full-page
    fallback merged with dedup against verified native text."""
    errors: list[str] = []
    extra: list[TextBlock] = []
    read_region = getattr(ocr, "pdf_region", None)
    if cfg.ENABLE_REGION_OCR and read_region is not None:
        from core.readers.pdf_reader import _hybrid_images

        def counting_region(pg, clip):
            stats["ocr_calls"] += 1
            return read_region(pg, clip)

        try:
            rows = _hybrid_images(page, counting_region, errors)
        except Exception as error:
            rows = []
            errors.append(f"region OCR: {type(error).__name__}: {error}")
        extra = [_row_to_block(row, page_number, source="ocr_region")
                 for row in rows]
    else:
        rows, failure, calls = _ocr_blocks(cfg, page, ocr, page_number)
        stats["ocr_calls"] += calls
        if failure:
            errors.append(failure)
        extra = _dedup_vs_native(native, [_row_to_block(row, page_number)
                                          for row in rows])
    return extra, errors


def _extract_route(cfg: AdaptiveConfig, doc, page, page_number, route,
                   features, ocr, stats):
    """Return (blocks, error, state) for one routed page."""
    error = None
    state = "extracted"

    if route == FAILED:
        return [], features.get("error"), "failed"

    if route in (IMAGE_SCAN, IMAGE_ONLY):
        if ocr is None:
            return [], ("Trang cần OCR nhưng OCR không khả dụng."), "failed"
        rows, failure, calls = _ocr_blocks(cfg, page, ocr, page_number)
        stats["ocr_calls"] += calls
        blocks = [_row_to_block(row, page_number) for row in rows]
        if not blocks:
            # Empty OCR output is NOT a blank page: keep it partial/unknown.
            state = "failed" if failure else "partial"
            error = failure or "OCR không trả về chữ trên trang raster."
        return blocks, error, state

    native = _native_blocks(page, page_number)

    if route == OCR_LAYER:
        if _layer_reliable(cfg, features):
            return native, None, "extracted"
        if ocr is None:
            error = "Lớp chữ hỏng nhưng OCR không khả dụng; giữ text gốc."
            return native, error, "partial"
        rows, failure, calls = _ocr_blocks(cfg, page, ocr, page_number)
        stats["ocr_calls"] += calls
        blocks = [_row_to_block(row, page_number) for row in rows]
        if blocks:
            return blocks, None, "extracted"
        error = failure or "Lớp chữ không tin cậy và OCR đọc lại thất bại."
        return native, error, "partial"

    if route == MIXED_CONTENT:
        if ocr is None:
            if features["image_count"]:
                error = "Trang hỗn hợp: OCR không khả dụng, chỉ giữ text native."
                state = "partial"
            return native, error, state
        extra, errors = _region_or_full_ocr(cfg, page, page_number, ocr,
                                            native, stats)
        if errors:
            error = "; ".join(errors[:3])
            state = "partial" if extra else "extracted"
        return native + extra, error, state

    if route == VECTOR_DRAWING:
        if ocr is not None and (features["image_count"]
                                or features["image_coverage"] >= cfg.MIXED_IMAGE_COVERAGE):
            extra, errors = _region_or_full_ocr(cfg, page, page_number, ocr,
                                                native, stats)
            if errors:
                error = "; ".join(errors[:3])
                state = "partial"
            return native + extra, error, state
        return native, error, state

    if route == UNKNOWN:
        if native:
            return native, None, "extracted"
        if ocr is not None and features["image_count"]:
            rows, failure, calls = _ocr_blocks(cfg, page, ocr, page_number)
            stats["ocr_calls"] += calls
            blocks = [_row_to_block(row, page_number) for row in rows]
            if blocks:
                return blocks, None, "extracted"
            error = failure or "Không trích xuất được nội dung từ trang lạ."
            return [], error, "partial"
        error = "Trang không có text và không có ảnh để OCR."
        return [], error, "partial"

    # NATIVE_TEXT (and BLANK handled by caller): damaged native layers get a
    # bounded OCR fallback, mirroring the legacy reader's behavior.
    damaged = (features["invalid_ratio"] > cfg.DAMAGED_RATIO
               or any(issue in features["issues"] for issue in
                      ("control_characters", "replacement_character",
                       "missing_unicode_map")))
    if damaged and ocr is not None and native:
        rows, failure, calls = _ocr_blocks(cfg, page, ocr, page_number)
        stats["ocr_calls"] += calls
        if _ocr_quality_ok(cfg, rows):
            blocks = [_row_to_block(row, page_number) for row in rows]
            return blocks, None, "extracted"
        error = failure or "Text native hỏng; OCR đọc lại không đạt."
        state = "partial"
    elif damaged and not native:
        error = "Lớp chữ hỏng."
        state = "partial"
    return native, error, state


def _process_page(doc, page, ocr, cfg: AdaptiveConfig):
    page_number = page.number + 1
    profile = PageProfile(page_number)
    stats = {"ocr_calls": 0}
    try:
        features = _page_features(doc, page)
    except Exception as error:
        profile.route = FAILED
        profile.state = "failed"
        profile.error = f"{type(error).__name__}: {error}"[:300]
        return profile, []
    profile.width = features["width"]
    profile.height = features["height"]
    profile.rotation = features["rotation"]
    profile.features = {k: v for k, v in features.items()
                        if k not in ("fonts",)}
    try:
        route = _route_page(cfg, features)
        if route == BLANK:
            profile.route = BLANK
            profile.state = "blank"
            return profile, []
        profile.route = route
        blocks, error, state = _extract_route(cfg, doc, page, page_number,
                                              route, features, ocr, stats)
        profile.error = error
        profile.state = state
        profile.ocr_calls = stats["ocr_calls"]
        profile.chars = sum(len(b.text.strip()) for b in blocks)
        return profile, blocks
    except Exception as error:
        profile.route = profile.route or UNKNOWN
        profile.state = "failed"
        profile.error = f"{type(error).__name__}: {error}"[:300]
        profile.ocr_calls = stats["ocr_calls"]
        return profile, []


def _bound_blocks(blocks: list[TextBlock], cap: int) -> list[TextBlock]:
    """Deterministic bounded retention for semantic mode on long pages."""
    if len(blocks) <= cap:
        return blocks
    keyed = []
    for index, block in enumerate(blocks):
        text = block.text.strip()
        if not text:
            rank = 3
        elif IDENT_RE.search(text) or is_note(text) or block.role in ("heading", "title"):
            rank = 0
        elif len(text) >= 40:
            rank = 1
        else:
            rank = 2
        keyed.append((rank, -len(text), index, block))
    keyed.sort()
    kept = sorted(keyed[:cap], key=lambda item: item[2])
    return [item[3] for item in kept]


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def _full_chunks(blocks_by_page: dict, profiles: list[PageProfile]) -> list[dict]:
    """FULL_EXTRACTION: one chunk per page, no summarization, no truncation."""
    route_by_page = {p.page_number: p.route for p in profiles}
    chunks = []
    for page_number in sorted(blocks_by_page):
        blocks = blocks_by_page[page_number]
        text = "\n".join(b.text.strip() for b in blocks if b.text.strip())
        if not text.strip():
            continue
        sources = sorted({b.source for b in blocks})
        chunks.append({
            "chunk_no": len(chunks) + 1,
            "page_number": page_number,
            "section_title": "OCR" if set(sources) <= {"ocr", "ocr_region"} else "PDF text",
            "content": text,
            "provenance": {"stage": "pdf_adaptive",
                           "route": route_by_page.get(page_number),
                           "sources": sources},
        })
    return chunks


def _full_detail(doc_info: dict, profiles: list[PageProfile],
                 total_chars: int, mode: str, cfg: AdaptiveConfig) -> str:
    routes = Counter(p.route for p in profiles)
    ocr_pages = sum(1 for p in profiles if p.ocr_calls)
    failed = sum(1 for p in profiles if p.state == "failed")
    partial = sum(1 for p in profiles if p.state == "partial")
    blank = sum(1 for p in profiles if p.state == "blank")
    title = doc_info.get("title") or doc_info.get("file_name") or "PDF"
    parts = [f"{title} — {len(profiles)} trang, {total_chars} ký tự trích xuất"
             f" ({mode.lower().replace('_', ' ')})."]
    route_notes = ", ".join(f"{route}={count}" for route, count in sorted(routes.items())
                            if route not in (NATIVE_TEXT,))
    if route_notes:
        parts.append(f"Routing: {route_notes}.")
    if ocr_pages:
        parts.append(f"OCR trên {ocr_pages} trang.")
    if blank:
        parts.append(f"{blank} trang trống.")
    if partial:
        parts.append(f"{partial} trang trích xuất một phần.")
    if failed:
        parts.append(f"{failed} trang lỗi.")
    detail = " ".join(parts)
    return detail[:cfg.MAX_DETAIL_CHARS]


def extract_pdf(path, ocr=None, *, config: AdaptiveConfig | None = None,
                progress=None, cancel=None) -> AdaptiveResult:
    """Extract one PDF. Raises only for unreadable files (batch-level errors
    are the caller's responsibility, matching registry.extract behavior)."""
    import pymupdf

    from . import summarize as _summarize

    cfg = config or AdaptiveConfig()
    doc = pymupdf.open(path)
    try:
        page_count = len(doc)
        if getattr(doc, "needs_pass", False):
            # Không giải mã PDF: báo FAILED sạch, không crash batch.
            return AdaptiveResult(
                chunks=[], page_count=page_count,
                detail="PDF được mã hóa bằng mật khẩu; không trích xuất nội dung.",
                status="FAILED", complete=False, mode="NONE",
                metadata={"encrypted": True, "page_count": page_count},
                processing=_processing(cfg), requires_review=True)
        doc_info = _inspect(doc, path)
        doc_info["page_count"] = page_count

        semantic_pre = page_count > cfg.FULL_EXTRACT_MAX_PAGES
        cap = cfg.blocks_per_page(page_count)
        profiles: list[PageProfile] = []
        blocks_by_page: dict[int, list[TextBlock]] = {}
        total_chars = 0
        paused = False

        for page in doc:
            if cancel is not None and cancel():
                paused = True
                break
            profile, blocks = _process_page(doc, page, ocr, cfg)
            if semantic_pre and len(blocks) > cap:
                blocks = _bound_blocks(blocks, cap)
            profiles.append(profile)
            if blocks:
                blocks_by_page[profile.page_number] = blocks
                total_chars += sum(len(b.text.strip()) for b in blocks)
            if progress is not None:
                progress(event="page", page=profile.page_number,
                         route=profile.route, state=profile.state,
                         chars=profile.chars, ocr_calls=profile.ocr_calls)

        if paused:
            chunks = _full_chunks(blocks_by_page, profiles)
            result = AdaptiveResult(
                chunks=chunks, page_count=page_count,
                detail=f"Tạm dừng sau {len(profiles)}/{page_count} trang.",
                status="PAUSED", complete=False, mode="INTERRUPTED",
                metadata=_metadata(doc_info, profiles, total_chars, "INTERRUPTED"),
                processing=_processing(cfg), requires_review=True)
            raise PausedAdaptive(result)

        if not semantic_pre and total_chars <= cfg.FULL_EXTRACT_MAX_CHARS:
            mode = FULL_EXTRACTION
            chunks = _full_chunks(blocks_by_page, profiles)
            detail = _full_detail(doc_info, profiles, total_chars, mode, cfg)
            failed = any(p.state == "failed" for p in profiles)
            partial = any(p.state == "partial" for p in profiles)
            if not chunks:
                status = "FAILED" if failed else "METADATA_ONLY"
                complete = False
            elif failed or partial:
                status = "PARTIAL"
                complete = False
            else:
                status = "SUCCESS"
                complete = True
        else:
            mode = SEMANTIC_EXTRACTION
            detail, chunks = _summarize.summarize_document(
                blocks_by_page, profiles, doc_info, cfg, total_chars)
            failed = any(p.state in ("failed", "partial") for p in profiles)
            if not chunks:
                status = "FAILED" if failed else "METADATA_ONLY"
            else:
                status = "PARTIAL" if failed else "SUCCESS"
            complete = False  # semantic compression removes source content
        metadata = _metadata(doc_info, profiles, total_chars, mode)
        requires_review = (status in ("PARTIAL", "FAILED", "PAUSED")
                           or mode == SEMANTIC_EXTRACTION)
        return AdaptiveResult(chunks=chunks, page_count=page_count,
                              detail=detail, status=status, complete=complete,
                              mode=mode, metadata=metadata,
                              processing=_processing(cfg),
                              requires_review=requires_review)
    finally:
        doc.close()


def _metadata(doc_info: dict, profiles: list[PageProfile], total_chars: int,
              mode: str) -> dict:
    routes = Counter(p.route for p in profiles)
    states = Counter(p.state for p in profiles)
    return {
        "mode": mode,
        "file_name": doc_info.get("file_name"),
        "title": doc_info.get("title"),
        "page_count": doc_info.get("page_count"),
        "routes": dict(sorted(routes.items())),
        "states": dict(sorted(states.items())),
        "ocr_calls": sum(p.ocr_calls for p in profiles),
        "extracted_chars": total_chars,
        "errors": [f"page {p.page_number}: {p.error}"
                   for p in profiles if p.error][:20],
    }


def fill_pdf_record(record: dict, path, ocr=None, *, config: AdaptiveConfig | None = None,
                    pause_file=None, progress=None) -> AdaptiveResult:
    """Adapter mirroring pdf_semantic.fill_adapter.fill_pdf_record: processes
    one PDF record and enriches the Silver record in place."""
    cancel = None
    if pause_file is not None:
        pause_path = Path(pause_file)
        cancel = lambda: pause_path.is_file()  # noqa: E731
    result = extract_pdf(path, ocr, config=config, progress=progress,
                         cancel=cancel)
    metadata = record.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata["pdf_adaptive"] = result.metadata
    record["metadata"] = metadata
    record["requires_review"] = bool(result.requires_review) or bool(record.get("requires_review"))
    return result