"""Stages 9-13 of the adaptive Word pipeline: section analysis, advisory
document typing, information scoring, deduplication, coverage-aware
selection and deterministic extractive chunking/detail for
SEMANTIC_EXTRACTION mode.

Reuses the shared TF-IDF scoring vocabulary, DOC_TYPES heuristics, selection
and keyword utilities of pdf_adaptive (same offline, no-LLM design); no
embeddings, TextRank, ML classifiers or LLM. All weights are initial tuning
values, not production-calibrated thresholds.
"""
from __future__ import annotations

import math
from collections import Counter

from core.processing.content_cleaner import split_text

from ..pdf_adaptive.extract import DATE_RE, IDENT_RE, STANDARD_RE, normalized
from ..pdf_adaptive.summarize import (
    DOC_TYPES,
    _classify,
    _jaccard,
    _keywords,
    _search_form,
    _select_section,
    _tokens,
    _usable_title,
)

# Structural importance per scoring role (pdf_adaptive weights extended with
# the Word block vocabulary: tables, captions, formulas, OCR, header/footer).
WEIGHTS = {"title": 2.5, "heading": 2.0, "caption": 1.2, "note": 1.2,
           "key_value": 0.8, "list_item": 0.3, "table": 1.0, "formula": 1.0,
           "header": -1.0, "footer": -1.0, "paragraph": 0.0, "textbox": 0.0,
           "ocr": 0.2, "empty": -3.0}


def _role(block) -> str:
    if block.role:
        return block.role
    return "ocr" if block.block_type == "IMAGE_OCR" else "paragraph"


# --------------------------------------------------------------------------
# Deduplication (spec §17)
# --------------------------------------------------------------------------

def _dedup(blocks: list, cfg) -> tuple:
    """Exact normalized-text hashing keeps the first occurrence; repeated
    headers/footers and repeated image OCR (already hash-deduped at
    extraction) collapse here. Blocks carrying different numbers, dates,
    identifiers or negations normalize differently and are never merged."""
    if not cfg.ENABLE_DEDUPLICATION:
        return list(blocks), {}
    seen: set = set()
    kept = []
    stats: Counter = Counter()
    for block in blocks:
        key = normalized(block.text)
        if not key:
            kept.append(block)
            continue
        if key in seen:
            stats["duplicate"] += 1
            continue
        seen.add(key)
        kept.append(block)
    return kept, dict(stats)


# --------------------------------------------------------------------------
# Sections (spec §13): heading hierarchy first, deterministic grouping else
# --------------------------------------------------------------------------

def _section_name(block) -> str:
    if block.section_path:
        return " › ".join(block.section_path)[:120]
    return block.text.strip().split("\n", 1)[0][:120]


def _sections(blocks: list, cfg, total_chars: int) -> list:
    headings = []
    for block in blocks:
        if _role(block) in ("heading", "title"):
            name = _section_name(block)
            if _usable_title(name):
                headings.append((block.order, name))
    if len(headings) >= 2:
        starts = []
        if blocks and blocks[0].order < headings[0][0]:
            starts.append((blocks[0].order, None))
        starts.extend(headings[:400])
        sections = []
        for index, (start, name) in enumerate(starts):
            end = starts[index + 1][0] - 1 if index + 1 < len(starts) else None
            sblocks = [b for b in blocks
                       if b.order >= start and (end is None or b.order <= end)]
            if sblocks:
                sections.append({"title": name, "start": start, "end": end,
                                 "blocks": sblocks})
        return sections
    # No reliable hierarchy: deterministic character-budget grouping over
    # document order. Section titles stay None (never invented).
    target = cfg.target_chunks_for_chars(total_chars)
    count = max(1, min(target, len(blocks)))
    per = max(1, total_chars // count)
    sections = []
    current: list = []
    size = 0
    for block in blocks:
        current.append(block)
        size += len(block.text)
        if size >= per and len(sections) < count - 1:
            sections.append({"title": None, "start": current[0].order,
                             "end": current[-1].order, "blocks": current})
            current = []
            size = 0
    if current:
        sections.append({"title": None, "start": current[0].order,
                         "end": current[-1].order, "blocks": current})
    return sections


# --------------------------------------------------------------------------
# Scoring (spec §16)
# --------------------------------------------------------------------------

def _score(blocks: list, sections: list, doc_type, cfg) -> None:
    n = len(blocks)
    token_sets = [set(_tokens(b.text)) for b in blocks]
    df: Counter = Counter()
    for ts in token_sets:
        df.update(ts)
    idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
    type_kws = DOC_TYPES.get(doc_type, {}).get("kw", [])[:8]
    first_ids = set()
    for section in sections:
        if section["blocks"]:
            first_ids.add(id(section["blocks"][0]))
    for i, block in enumerate(blocks):
        uniq = token_sets[i]
        relevance = min(3.0, sum(idf.get(t, 1.0) for t in uniq)
                        / math.sqrt(len(uniq) + 1.0))
        entity = min(3.0, 0.8 * len(IDENT_RE.findall(block.text))
                     + 0.5 * len(DATE_RE.findall(block.text))
                     + 0.6 * len(STANDARD_RE.findall(block.text)))
        density = min(1.0, 4.0 * sum(c.isdigit() for c in block.text)
                      / max(1, len(block.text)))
        represent = 0.5 if id(block) in first_ids else 0.0
        boost = 0.0
        if type_kws:
            search = _search_form(block.text)
            if any(kw in search for kw in type_kws):
                boost = 0.4
        block.score = (WEIGHTS.get(_role(block), 0.0) + relevance + entity
                       + density + represent + boost)


# --------------------------------------------------------------------------
# Coverage-aware selection and chunk assembly (spec §16/§18)
# --------------------------------------------------------------------------

def _assemble(sections: list, blocks: list, doc_info: dict, cfg, doc_type,
              total_chars: int) -> tuple:
    target = cfg.target_chunks_for_chars(total_chars)
    total_size = sum(max(1, sum(len(b.text) for b in s["blocks"])) for s in sections)
    total_budget = target * cfg.MAX_CHUNK_CHARS
    pos = {id(b): i for i, b in enumerate(blocks)}
    token_sets = {id(b): set(_tokens(b.text)) for b in blocks}
    selected_sets: list = []
    per_section = []
    for index, section in enumerate(sections):
        size = max(1, sum(len(b.text) for b in section["blocks"]))
        budget = max(cfg.MAX_CHUNK_CHARS,
                     int(total_budget * size / max(1, total_size)))
        chosen = _select_section(section, budget, selected_sets, token_sets, pos)
        if not chosen:
            continue
        content = "\n".join(b.text.strip() for b in chosen if b.text.strip())
        if not content.strip():
            continue
        title = section["title"] or f"Phần {index + 1}"
        score_sum = sum(b.score for b in chosen)
        has_ident = any(IDENT_RE.search(b.text) for b in chosen)
        has_table = any(b.role == "table" for b in chosen)
        per_section.append({"title": title, "content": content,
                            "priority": (score_sum, has_ident, has_table),
                            "location": chosen[0].source_location})

    cap = target + max(5, target // 4)
    omitted = []
    if len(per_section) > cap:
        ranked = sorted(per_section,
                        key=lambda s: (-s["priority"][0], -int(s["priority"][1]),
                                       -int(s["priority"][2]), s["title"]))
        keep_ids = {id(s) for s in ranked[:cap]}
        omitted = [s["title"] for s in ranked[cap:]]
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
            provenance = {"stage": "word_adaptive", "mode": "semantic",
                          "doc_type": doc_type}
            if section.get("location"):
                provenance["source_location"] = section["location"]
            chunks.append({"chunk_no": len(chunks) + 1, "page_number": None,
                           "section_title": title, "content": part,
                           "provenance": provenance})
    return chunks, omitted


# --------------------------------------------------------------------------
# Keywords and detail (spec §18)
# --------------------------------------------------------------------------

def _detail(doc_info: dict, sections: list, blocks: list, chunks: list,
            doc_type, omitted: list, cfg, total_chars: int) -> str:
    label = DOC_TYPES.get(doc_type, {}).get("label", "Tài liệu Word")
    title = doc_info.get("title") or doc_info.get("file_name") or ""
    for extension in (".docx", ".docm", ".doc"):
        if title.lower().endswith(extension):
            title = title[:-len(extension)]
            break
    parts = [f"{label} «{title}»" if title else label]
    parts[-1] += (f" — {len(blocks)} khối, {total_chars} ký tự đã trích xuất "
                  "(tóm tắt ngữ nghĩa; nội dung đầy đủ nằm trong tệp gốc).")
    sec_titles = [s["title"] for s in sections if s.get("title")][:10]
    if sec_titles:
        parts.append("Nội dung chính: " + "; ".join(sec_titles) + ".")
    if chunks:
        parts.append(f"{len(chunks)} nhóm nội dung có thể tìm kiếm.")
    keywords = _keywords(blocks, cfg)
    if keywords:
        parts.append("Từ khóa: " + ", ".join(keywords[:25]) + ".")
    if omitted:
        parts.append(f"Bỏ qua {len(omitted)} nhóm ít quan trọng nhất để giữ ngân sách chunk"
                     + (": " + "; ".join(omitted[:6]) if len(omitted) <= 6 else "") + ".")
    stats = doc_info.get("extraction_stats") or {}
    if stats.get("image_ocr_failed"):
        parts.append(f"{stats['image_ocr_failed']} ảnh OCR lỗi.")
    if stats.get("images_ocr_empty"):
        parts.append(f"{stats['images_ocr_empty']} ảnh OCR không trả về chữ.")
    if stats.get("comments"):
        parts.append(f"{stats['comments']} bình luận không trích xuất.")
    if stats.get("blocks_dropped"):
        parts.append(f"Giới hạn bộ nhớ: bỏ {stats['blocks_dropped']} khối.")
    detail = " ".join(parts)
    if len(detail) > cfg.MAX_DETAIL_CHARS:
        detail = detail[:cfg.MAX_DETAIL_CHARS].rsplit(" ", 1)[0] + "…"
    return detail


def summarize_document(blocks: list, doc_info: dict, cfg, total_chars: int) -> tuple:
    """Entry point used by the Word driver for SEMANTIC_EXTRACTION mode."""
    flat = [b for b in blocks if b.text.strip()]
    if not flat:
        return "", []
    blocks, _ = _dedup(flat, cfg)
    if not blocks:
        return "", []
    sections = _sections(blocks, cfg, total_chars)
    if not sections:
        return "", []
    doc_type = _classify(blocks, sections)
    _score(blocks, sections, doc_type, cfg)
    chunks, omitted = _assemble(sections, blocks, doc_info, cfg, doc_type,
                                total_chars)
    detail = _detail(doc_info, sections, blocks, chunks, doc_type, omitted,
                     cfg, total_chars)
    return detail, chunks