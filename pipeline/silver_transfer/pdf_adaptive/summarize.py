"""Stages 4-9: structure analysis, advisory document typing, information
scoring, deduplication, coverage-aware selection and deterministic extractive
chunking/detail for SEMANTIC_EXTRACTION mode.

No embeddings, TextRank, ML classifiers or LLM: TF-IDF over the extracted
blocks as the local corpus, regex identifiers and lightweight layout
heuristics. All weights below are initial tuning values, not production-
calibrated thresholds.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from core.processing.content_cleaner import split_text
from core.processing.unicode_normalizer import without_accents

from .extract import (
    DATE_RE,
    IDENT_RE,
    STANDARD_RE,
    is_note,
    is_section_word,
    normalized,
)

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

NUM_PREFIX_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*|[IVXLC]+|[A-Z])[.)\]:–-]\s*\S")
LIST_RE = re.compile(r"^\s*(?:[-–—•·*]|\(?[a-z0-9]{1,4}[.)\]])\s+\S")
KV_RE = re.compile(r"^[^:：\n]{2,60}[:：]\s*\S")

STOPWORDS = frozenset("""
va cua cac mot thi la duoc khi cho nay day co trong tren mot so dong den tu
ve tai voi ma neu do lai rang roi day phai co the of and to in is for on with
at by from this that be as are will can it its or an not should must may have
has was were been being do does done
""".split())

# Advisory document-type heuristics (spec §10). Keywords are stored WITHOUT
# diacritics and matched against the accent-folded, case-folded text, so both
# diacritic and non-diacritic OCR text match. Classification never gates
# extraction: a wrong or missing label only re-prioritizes.
DOC_TYPES = {
    "contract": {
        "label": "Hợp đồng/thoả thuận",
        "kw": ["hop dong", "contract", "agreement", "ben a", "ben b", "party",
               "dieu khoan", "clause", "thoa thuan", "thanh toan", "payment",
               "bao hanh", "warranty", "nghia vu", "obligation", "gia tri",
               "pham vi", "scope of work"],
    },
    "geotechnical": {
        "label": "Báo cáo khảo sát địa chất",
        "kw": ["khao sat dia chat", "geotechnical", "ho khoan", "lo khoan",
               "borehole", "spt", "dia tang", "soil layer", "muc nuoc ngam",
               "groundwater", "thi nghiem", "laboratory", "ken nghi",
               "recommendation", "cong trinh", "chuan bua", "nen dat"],
    },
    "drawing": {
        "label": "Bản vẽ kỹ thuật",
        "kw": ["ban ve", "drawing", "ty le", "scale", "khoi luong", "mat bang",
               "chi tiet", "detail", "ky hieu", "revision", "lam vieu", "hat giong",
               "ghi chu", "notes", "thang", "floor", "ky hieu ban ve"],
    },
    "calculation": {
        "label": "Tài liệu tính toán",
        "kw": ["tinh toan", "calculation", "noi luc", "kiem tra", "bien dang",
               "an toan", "mo hinh", "thuyet minh", "thiet ke", "tai trong",
               "he so", "to hop", "uc tien", "gioi han", "suc chiu tai"],
    },
    "quotation": {
        "label": "Báo giá",
        "kw": ["bao gia", "quotation", "don gia", "price", "hieu luc",
               "validity", "nha cung cap", "supplier", "thuong hieu"],
    },
    "invoice": {
        "label": "Hóa đơn",
        "kw": ["hoa don", "invoice", "so hoa don", "thanh tien",
               "don vi tinh", "thue", "tax invoice"],
    },
    "minutes": {
        "label": "Biên bản họp",
        "kw": ["bien ban", "minutes", "cuoc hop", "thao luan", "quyet dinh",
               "nhiem vu", "chu tri", "thu ky", "tham du"],
    },
    "legal": {
        "label": "Văn bản pháp lý",
        "kw": ["thong tu", "nghi dinh", "quyet dinh", "luat", "decree",
               "can cu phap ly", "cong bao", "hieu luc thi hanh",
               "ban hành", "co quan"],
    },
    "catalogue": {
        "label": "Catalogue sản phẩm",
        "kw": ["catalogue", "catalog", "thong so ky thuat", "specification",
               "model", "nha san xuat", "manufacturer", "xuat xu", "origin",
               "san pham", "product", "tang", "dong co"],
    },
    "inspection": {
        "label": "Báo cáo kiểm định/quan trắc",
        "kw": ["kiem dinh", "inspection", "quan trac", "monitoring",
               "giam sat", "bien ban kiem tra", "ket qua kiem tra", "han che",
               "dat yeu cau", "khong dat"],
    },
    "schedule": {
        "label": "Tiến độ/kế hoạch",
        "kw": ["tien do", "schedule", "ke hoach", "plan", "gantt", "milestone",
               "hoan thanh", "ngay bat dau", "thoi han"],
    },
    "manual": {
        "label": "Hướng dẫn/Sổ tay",
        "kw": ["huong dan", "manual", "thao tac", "quy trinh", "procedure",
               "bao tri", "maintenance", "lap dat", "installation", "an toan",
               "chung", "buoc"],
    },
}


def _tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def _search_form(text: str) -> str:
    return without_accents(normalized(text))


# --------------------------------------------------------------------------
# Deduplication (spec §12)
# --------------------------------------------------------------------------

def _dedup(blocks, height_map: dict, cfg) -> tuple[list, dict]:
    """Repeated header/footer detection (text similarity + relative position)
    and exact normalized-text hashing. The first occurrence of a repeated
    edge block is kept as document identity; later repeats are dropped."""
    if not cfg.ENABLE_DEDUPLICATION:
        return list(blocks), {}
    n_pages = len({b.page_number for b in blocks})
    edge_counts: Counter = Counter()
    for b in blocks:
        if not b.bbox or b.page_number not in height_map:
            continue
        h = height_map[b.page_number] * 3.0  # bbox lives in pdf_pixels_216dpi
        if h <= 0:
            continue
        if b.bbox[1] / h < 0.10 or b.bbox[3] / h > 0.90:
            key = normalized(b.text)
            if key:
                edge_counts[key] += 1
    threshold = max(3, int(0.5 * max(1, n_pages)))
    edge_keys = {k for k, c in edge_counts.items() if n_pages >= 4 and c >= threshold}

    seen: set[str] = set()
    kept = []
    stats = Counter()
    for b in blocks:
        key = normalized(b.text)
        if not key:
            kept.append(b)
            continue
        if key in edge_keys:
            if key in seen:
                stats["header_footer"] += 1
                continue
            seen.add(key)
            b.role = "header"
            kept.append(b)
            stats["header_footer_kept"] += 1
            continue
        if key in seen:
            stats["exact_duplicate"] += 1
            continue
        seen.add(key)
        kept.append(b)
    return kept, dict(stats)


# --------------------------------------------------------------------------
# Structure analysis: roles (spec §8)
# --------------------------------------------------------------------------

def _assign_roles(blocks, doc_info) -> None:
    by_page = defaultdict(list)
    for b in blocks:
        by_page[b.page_number].append(b)
    for page, pblocks in by_page.items():
        sizes = sorted(b.size for b in pblocks if b.size)
        median_size = sizes[len(sizes) // 2] if sizes else None
        heights = sorted((b.bbox[3] - b.bbox[1]) / 3.0 for b in pblocks if b.bbox)
        median_h = heights[len(heights) // 2] if heights else None
        for b in pblocks:
            text = b.text.strip()
            if not text:
                b.role = "empty"
                continue
            first = text.split("\n", 1)[0]
            alpha = sum(c.isalpha() for c in text)
            upper = sum(c.isupper() for c in text if c.isalpha())
            upper_ratio = upper / alpha if alpha else 0.0
            big = bool(median_size and b.size and b.size >= 1.15 * median_size)
            tall = bool(median_h and b.bbox
                        and (b.bbox[3] - b.bbox[1]) / 3.0 >= 1.5 * median_h)
            if is_note(first):
                b.role = "note"
            elif is_section_word(first) and len(text) <= 120:
                b.role = "heading"
            elif (NUM_PREFIX_RE.match(first) and len(text) <= 100
                  and (big or (alpha and upper_ratio > 0.6))):
                b.role = "heading"
            elif big and len(text) <= 120 and len(text.split()) <= 12:
                b.role = "heading"
            elif tall and len(text) <= 80 and (alpha and upper_ratio > 0.5):
                b.role = "heading"
            elif len(text.splitlines()) <= 3 and KV_RE.match(first):
                b.role = "key_value"
            elif LIST_RE.match(first):
                b.role = "list_item"
            else:
                b.role = "paragraph"
    # Document title: page-1 largest block, or a block matching the PDF title.
    title = (doc_info.get("title") or "").strip()
    first_page = min(by_page) if by_page else None
    if first_page is not None and by_page[first_page]:
        candidates = by_page[first_page]
        sized = [b for b in candidates if b.size]
        if sized:
            top = max(sized, key=lambda b: (b.size, -len(b.text)))
            if len(top.text.strip()) <= 160:
                top.role = "title"
        if title:
            needle = normalized(title)
            for b in candidates:
                if needle and needle in normalized(b.text):
                    b.role = "title"
                    break


# --------------------------------------------------------------------------
# Sections (spec §8/§13)
# --------------------------------------------------------------------------

def _usable_title(name: str) -> bool:
    """Reject OCR-garbage section titles (symbols, fragments, too short)."""
    letters = sum(c.isalnum() for c in name)
    return len(name) >= 4 and letters >= 4 and letters >= 0.5 * len(name.strip())


def _sections(blocks, doc_info, page_count: int, cfg: int) -> list[dict]:
    """Section boundaries from TOC, then headings, then page grouping."""
    boundaries: list[tuple[int, str | None]] = []
    toc = doc_info.get("toc") or []
    entries = []
    for entry in toc:
        try:
            if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                page = int(entry[2])
                name = str(entry[1]).strip()
                if page >= 1 and name and _usable_title(name):
                    entries.append((page, name[:120]))
        except (TypeError, ValueError):
            continue
    entries.sort()
    for page, name in entries:
        if not boundaries or page > boundaries[-1][0]:
            boundaries.append((page, name))
    boundaries = boundaries[:400]

    if not boundaries:
        headings = [b for b in blocks if b.role == "heading"]
        if len(headings) >= 2:
            for b in headings[:400]:
                name = b.text.strip().split("\n", 1)[0][:120]
                if not _usable_title(name):
                    continue
                if not boundaries or b.page_number > boundaries[-1][0]:
                    boundaries.append((b.page_number, name))

    pages = sorted({b.page_number for b in blocks})
    if not pages:
        return []
    if not boundaries or boundaries[0][0] > pages[0]:
        boundaries.insert(0, (pages[0], None))
    if len(boundaries) < 2:
        # No reliable section detection: deterministic page grouping.
        target = max(1, cfg)
        n = max(1, min(target, len(pages)))
        boundaries = []
        base, extra = divmod(len(pages), n)
        start = 0
        for i in range(n):
            size = base + (1 if i < extra else 0)
            boundaries.append((pages[start], None))
            start += size
            if start >= len(pages):
                break
    sections = []
    for i, (start_page, name) in enumerate(boundaries):
        end_page = boundaries[i + 1][0] - 1 if i + 1 < len(boundaries) else pages[-1]
        if end_page < start_page:
            continue
        sblocks = [b for b in blocks if start_page <= b.page_number <= end_page]
        if not sblocks:
            continue
        sections.append({"title": name, "start": start_page, "end": end_page,
                         "blocks": sblocks})
    return sections


# --------------------------------------------------------------------------
# Advisory document-type classification (spec §10)
# --------------------------------------------------------------------------

def _classify(blocks, sections) -> str | None:
    sample = [b for b in blocks if b.role in ("heading", "title")][:2000]
    sample += [b for b in blocks[:2000]
               if b.role in ("paragraph", "key_value", "note")]
    text = _search_form("\n".join(b.text for b in sample[:4000]))
    if not text.strip():
        return None
    best, best_score = None, 0
    for name, spec in DOC_TYPES.items():
        score = sum(text.count(kw) for kw in spec["kw"])
        if score > best_score:
            best, best_score = name, score
    return best


# --------------------------------------------------------------------------
# Scoring (spec §11)
# --------------------------------------------------------------------------

def _score(blocks, sections, doc_type, cfg) -> None:
    n = len(blocks)
    token_sets = [set(_tokens(b.text)) for b in blocks]
    df: Counter = Counter()
    for ts in token_sets:
        df.update(ts)
    idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
    type_kws = DOC_TYPES.get(doc_type, {}).get("kw", [])[:8]
    structural_weight = {"heading": 2.0, "title": 2.5, "note": 1.2,
                         "key_value": 0.8, "list_item": 0.3, "header": -1.0,
                         "empty": -3.0}
    first_ids = set()
    for section in sections:
        if section["blocks"]:
            first_ids.add(id(section["blocks"][0]))
    for i, b in enumerate(blocks):
        uniq = token_sets[i]
        relevance = min(3.0, sum(idf.get(t, 1.0) for t in uniq)
                        / math.sqrt(len(uniq) + 1.0))
        entity = min(3.0, 0.8 * len(IDENT_RE.findall(b.text))
                     + 0.5 * len(DATE_RE.findall(b.text))
                     + 0.6 * len(STANDARD_RE.findall(b.text)))
        density = min(1.0, 4.0 * sum(c.isdigit() for c in b.text) / max(1, len(b.text)))
        represent = 0.5 if id(b) in first_ids else 0.0
        boost = 0.0
        if type_kws:
            search = _search_form(b.text)
            if any(kw in search for kw in type_kws):
                boost = 0.4
        b.score = (structural_weight.get(b.role, 0.0) + relevance + entity
                   + density + represent + boost)


# --------------------------------------------------------------------------
# Coverage-aware selection and chunk assembly (spec §11/§13)
# --------------------------------------------------------------------------

def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b) if inter else 0.0


def _select_section(section, budget: int, selected_sets: list, token_sets: dict,
                    pos: dict) -> list:
    """Must-keep identifiers/headings/notes first, then score-greedy fill with
    a bounded Jaccard redundancy check."""
    sblocks = section["blocks"]
    must = []
    ident_count = note_count = 0
    for b in sorted(sblocks, key=lambda b: pos[id(b)]):
        if b.role in ("heading", "title"):
            must.append(b)
        elif b.role == "note" and note_count < 4:
            must.append(b)
            note_count += 1
        elif IDENT_RE.search(b.text) and ident_count < 6:
            must.append(b)
            ident_count += 1
    must_ids = {id(b) for b in must}
    chosen = list(must)
    used = sum(len(b.text) for b in chosen)
    for b in sorted((b for b in sblocks if id(b) not in must_ids),
                    key=lambda b: (-b.score, pos[id(b)])):
        if used + len(b.text) > budget:
            continue
        ts = token_sets[id(b)]
        if ts and any(_jaccard(ts, prev) >= 0.85 for prev in selected_sets[-300:]):
            if not IDENT_RE.search(b.text):
                continue
        chosen.append(b)
        used += len(b.text)
        if len(selected_sets) < 400:
            selected_sets.append(ts)
    chosen.sort(key=lambda b: pos[id(b)])
    return chosen


def _assemble(sections, blocks, doc_info, profiles, cfg, doc_type):
    page_count = len(profiles) or 1
    target = cfg.target_chunks(page_count)
    total_size = sum(max(1, sum(len(b.text) for b in s["blocks"])) for s in sections)
    total_budget = target * cfg.MAX_CHUNK_CHARS
    pos = {id(b): i for i, b in enumerate(blocks)}
    token_sets = {id(b): set(_tokens(b.text)) for b in blocks}
    selected_sets: list[set] = []
    per_section = []
    for section in sections:
        size = max(1, sum(len(b.text) for b in section["blocks"]))
        budget = max(cfg.MAX_CHUNK_CHARS, int(total_budget * size / max(1, total_size)))
        chosen = _select_section(section, budget, selected_sets, token_sets, pos)
        if not chosen:
            continue
        content = "\n".join(b.text.strip() for b in chosen if b.text.strip())
        if not content.strip():
            continue
        pages = sorted({b.page_number for b in chosen})
        title = section["title"] or f"Trang {section['start']}–{section['end']}"
        score_sum = sum(b.score for b in chosen)
        has_ident = any(IDENT_RE.search(b.text) for b in chosen)
        has_note = any(b.role == "note" for b in chosen)
        per_section.append({"title": title, "content": content, "pages": pages,
                            "priority": (score_sum, has_ident, has_note)})

    cap = target + max(5, target // 4)
    omitted = []
    if len(per_section) > cap:
        ranked = sorted(per_section,
                        key=lambda s: (-s["priority"][0], -int(s["priority"][1]),
                                       -int(s["priority"][2]), s["title"]))
        keep_ids = {id(s) for s in ranked[:cap]}
        omitted = [s["title"] for s in ranked[cap:]]
        # Preserve document order for kept sections.
        per_section = [s for s in per_section if id(s) in keep_ids]
    chunks = []
    for section in per_section:
        parts = ([p for p in split_text(section["content"])]
                 if len(section["content"]) > 2 * cfg.MAX_CHUNK_CHARS
                 else [section["content"]])
        for j, part in enumerate(parts):
            if not part.strip():
                continue
            title = (section["title"] if len(parts) == 1
                     else f"{section['title']} ({j + 1}/{len(parts)})")
            chunks.append({
                "chunk_no": len(chunks) + 1,
                "page_number": section["pages"][0],
                "section_title": title,
                "content": part,
                "provenance": {"stage": "pdf_adaptive", "mode": "semantic",
                               "source_pages": section["pages"],
                               "doc_type": doc_type},
            })
    return chunks, omitted


# --------------------------------------------------------------------------
# Keywords and detail (spec §9/§13)
# --------------------------------------------------------------------------

def _keywords(blocks, cfg) -> list[str]:
    sample = blocks[:20000]
    n = len(sample)
    if not n:
        return []
    df: Counter = Counter()
    for b in sample:
        df.update(set(_tokens(b.text)))
    score: Counter = Counter()
    for b in sample:
        for t in set(_tokens(b.text)):
            if len(t) < 3 or t.isdigit():
                continue
            score[t] += math.log((n + 1) / (df[t] + 1)) + 1.0
    common = {t for t, d in df.items() if d > 0.5 * n}
    ranked = sorted(((-v, t) for t, v in score.items()
                     if t not in STOPWORDS and t not in common))
    return [t for _, t in ranked[:cfg.MAX_KEYWORDS]]


def _detail(doc_info, sections, blocks, chunks, doc_type, omitted, profiles,
            total_chars, cfg) -> str:
    label = DOC_TYPES.get(doc_type, {}).get("label", "Tài liệu")
    title = doc_info.get("title") or doc_info.get("file_name") or ""
    if title.lower().endswith(".pdf"):
        title = title[:-4]
    page_count = len(profiles) or doc_info.get("page_count") or 0
    parts = [label + (f" «{title}»" if title else "")
             + f" — {page_count} trang, {total_chars} ký tự đã trích xuất"
             " (tóm tắt ngữ nghĩa; nội dung đầy đủ nằm trong tệp gốc)."]
    sec_titles = [s["title"] for s in sections if s.get("title")][:10]
    if sec_titles:
        parts.append("Nội dung chính: " + "; ".join(sec_titles) + ".")
    if chunks:
        parts.append(f"{len(chunks)} nhóm nội dung có thể tìm kiếm.")
    keywords = _keywords(blocks, cfg)
    if keywords:
        parts.append("Từ khóa: " + ", ".join(keywords[:25]) + ".")
    failed = sum(1 for p in profiles if p.state == "failed")
    partial = sum(1 for p in profiles if p.state == "partial")
    if failed:
        parts.append(f"{failed} trang lỗi không trích xuất được.")
    if partial:
        parts.append(f"{partial} trang trích xuất một phần.")
    if omitted:
        parts.append(f"Bỏ qua {len(omitted)} nhóm ít quan trọng nhất để giữ ngân sách chunk"
                     + (": " + "; ".join(omitted[:6]) if len(omitted) <= 6 else "") + ".")
    detail = " ".join(parts)
    if len(detail) > cfg.MAX_DETAIL_CHARS:
        detail = detail[:cfg.MAX_DETAIL_CHARS].rsplit(" ", 1)[0] + "…"
    return detail


def summarize_document(blocks_by_page: dict, profiles: list, doc_info: dict,
                       cfg, total_chars: int):
    """Entry point used by extract_pdf for SEMANTIC_EXTRACTION mode."""
    flat = [b for page in sorted(blocks_by_page) for b in blocks_by_page[page]]
    flat = [b for b in flat if b.text.strip()]
    if not flat:
        return "", []
    height_map = {p.page_number: (p.height or 0.0) for p in profiles}
    blocks, dedup_stats = _dedup(flat, height_map, cfg)
    if not blocks:
        return "", []
    _assign_roles(blocks, doc_info)
    sections = _sections(blocks, doc_info, len(profiles), cfg.target_chunks(len(profiles) or 1))
    if not sections:
        return "", []
    doc_type = _classify(blocks, sections)
    _score(blocks, sections, doc_type, cfg)
    chunks, omitted = _assemble(sections, blocks, doc_info, profiles, cfg, doc_type)
    detail = _detail(doc_info, sections, blocks, chunks, doc_type, omitted,
                     profiles, total_chars, cfg)
    return detail, chunks