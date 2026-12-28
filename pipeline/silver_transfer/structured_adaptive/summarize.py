"""Semantic compression for the structured-data/code/markup extractor.

Scoring, deduplication, coverage-aware section selection and chunk/detail
assembly for the FULL and HIERARCHICAL_SEMANTIC modes. Deterministic and
offline; reuses the shared TF-IDF scoring vocabulary and selection machinery
from pdf_adaptive (``_tokens``, ``_select_section``, ``_search_form``,
``_usable_title``) and the entity/date/identifier regexes from
pdf_adaptive.extract, exactly like word_adaptive and pptx_adaptive do.

This module never imports ``extract`` (no import cycle): blocks are duck
typed and block-type/role vocabulary is string literals shared by convention.
"""
from __future__ import annotations

import math
from collections import Counter

from core.processing.content_cleaner import split_text

from ..pdf_adaptive.extract import DATE_RE, IDENT_RE, STANDARD_RE, normalized
from ..pdf_adaptive.summarize import (
    _search_form,
    _select_section,
    _tokens,
    _usable_title,
)

# Structural importance per scoring role (pptx_adaptive vocabulary extended
# with the structured/code roles: definitions, comments, schema, profiles).
WEIGHTS = {"title": 2.5, "heading": 2.0, "definition": 1.5, "table_row": 1.0,
           "profile": 1.0, "schema": 0.8, "key_value": 0.8, "example": 0.6,
           "record": 0.5, "comment": 0.3, "text": 0.0, "bad_line": 0.2,
           "import": 0.2, "limit": -2.0, "boilerplate": -1.0,
           "empty": -3.0}

_ROLE_BY_TYPE = {"HEADER": "heading", "DEFINITION": "definition",
                 "COMMENT": "comment", "KEY": "key_value",
                 "TABLE_ROW": "table_row", "PROFILE": "profile",
                 "SCHEMA": "schema", "EXAMPLE": "example", "RECORD": "record",
                 "TEXT": "text", "STRING": "text"}

# Sections longer than this many blocks are split into consecutive runs of
# at most this size (positional labels, never invented topics — mirrors the
# pptx slide-grouping rule).
SECTION_RUN = 30


def _role(block) -> str:
    if block.role:
        return block.role
    return _ROLE_BY_TYPE.get(block.block_type, "text")


# --------------------------------------------------------------------------
# Deduplication: exact normalized-text hashing keeps the first occurrence
# (repeated log-like lines, repeated boilerplate). Blocks carrying different
# numbers, dates or identifiers normalize differently and are never merged.
# --------------------------------------------------------------------------

def _dedup(blocks: list) -> tuple:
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
# Sections (spec §13): one section per semantic group the extractor recorded
# (top-level key, statement type, table, at-rule, class, run of definitions).
# Oversized sections split into bounded positional runs.
# --------------------------------------------------------------------------

def _section_label(block) -> str:
    section = getattr(block, "section", None)
    if section:
        return " / ".join(str(part) for part in section)
    if block.key_path:
        return str(block.key_path[0])
    return ""


def _sections(blocks: list) -> list:
    order: list = []
    per_key: dict = {}
    for block in blocks:
        label = _section_label(block)
        if label not in per_key:
            per_key[label] = {"title": label or None, "blocks": []}
            order.append(label)
        per_key[label]["blocks"].append(block)
    sections = [per_key[label] for label in order]
    grouped = []
    for section in sections:
        blocks_in = section["blocks"]
        if len(blocks_in) <= SECTION_RUN:
            grouped.append(section)
            continue
        title = section["title"]
        for start in range(0, len(blocks_in), SECTION_RUN):
            run = blocks_in[start:start + SECTION_RUN]
            label = (f"{title} — khối {start + 1}–{start + len(run)}"
                     if title else f"Khối {start + 1}–{start + len(run)}")
            grouped.append({"title": label, "blocks": run})
    return grouped


# --------------------------------------------------------------------------
# Scoring (spec §16)
# --------------------------------------------------------------------------

def score_blocks(blocks: list, sections: list) -> None:
    n = len(blocks)
    token_sets = [set(_tokens(b.text)) for b in blocks]
    df: Counter = Counter()
    for ts in token_sets:
        df.update(ts)
    idf = {t: math.log((n + 1) / (d + 1)) + 1.0 for t, d in df.items()}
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
        block.score = (WEIGHTS.get(_role(block), 0.0) + relevance + entity
                       + density + represent)


# --------------------------------------------------------------------------
# FULL/PROFILE chunking: sequential groups under MAX_CHUNK_CHARS with the
# section label of the first block; long content is split at readable
# boundaries by the shared content_cleaner.
# --------------------------------------------------------------------------

def _fallback_title(text: str) -> str:
    """First usable line of a block as chunk title.

    ``_usable_title`` is a boolean predicate in pdf_adaptive, so it must never
    be used as the title itself — this always returns a string.
    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and _usable_title(stripped):
            return stripped[:80]
    return ""


def full_chunks(blocks: list, cfg, fmt: str) -> list:
    chunks = []
    group: list = []
    size = 0
    title = None

    def _flush():
        nonlocal group, size, title
        if not group:
            return
        content = "\n".join(group)
        parts = ([p for p in split_text(content)]
                 if len(content) > 2 * cfg.MAX_CHUNK_CHARS else [content])
        for j, part in enumerate(parts):
            if not part.strip():
                continue
            label = title if len(parts) == 1 else f"{title or 'Nội dung'} ({j + 1}/{len(parts)})"
            chunks.append({"chunk_no": len(chunks) + 1, "page_number": None,
                           "section_title": label or "Nội dung", "content": part,
                           "provenance": {"stage": "structured_adaptive",
                                          "mode": "full", "format": fmt}})
        group, size, title = [], 0, None

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        if title is None:
            title = _section_label(block) or _fallback_title(text)
        piece = len(text) + (1 if group else 0)
        if group and size + piece > cfg.MAX_CHUNK_CHARS:
            _flush()
            title = _section_label(block) or title
            piece = len(text)
        group.append(text)
        size += piece
    _flush()
    return chunks


# --------------------------------------------------------------------------
# HIERARCHICAL_SEMANTIC: coverage-aware selection and chunk assembly
# (mirrors pptx_adaptive._assemble; non-paginated => page_number None).
# --------------------------------------------------------------------------

def assemble_semantic(sections: list, blocks: list, cfg, fmt: str,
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
        has_profile = any(_role(b) in ("profile", "schema") for b in chosen)
        per_section.append({"title": title, "content": content,
                            "priority": (score_sum, has_ident, has_profile),
                            "location": chosen[0].source_location})

    cap = target + max(5, target // 4)
    omitted = []
    if len(per_section) > cap:
        ranked = sorted(per_section,
                        key=lambda s: (-s["priority"][0], -int(s["priority"][1]),
                                       -int(s["priority"][2]), s["title"]))
        keep_ids = {id(s) for s in ranked[:cap]}
        omitted = [s["title"] for s in ranked[cap:] if s["title"]]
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
            chunks.append({"chunk_no": len(chunks) + 1, "page_number": None,
                           "section_title": title, "content": part,
                           "provenance": {"stage": "structured_adaptive",
                                          "mode": "semantic", "format": fmt,
                                          **({"source_location": section["location"]}
                                             if section.get("location") else {})}})
    return chunks, omitted


# --------------------------------------------------------------------------
# Keywords and detail (spec §16)
# --------------------------------------------------------------------------

def keywords_of(blocks: list, cfg) -> list:
    counter: Counter = Counter()
    for block in blocks:
        if _role(block) in ("boilerplate", "limit", "empty"):
            continue
        search = _search_form(block.text)
        for token in _tokens(block.text):
            if len(token) > 2 and token in search:
                counter[token] += 1
    ranked = [t for t, _ in counter.most_common(cfg.MAX_KEYWORDS * 3)]
    keywords = ranked[:cfg.MAX_KEYWORDS]
    return keywords


def detail_line(doc_info: dict, cfg, mode: str, stats: dict, total_chars: int,
                omitted: list, fmt_label: str, chunks: list) -> str:
    title = doc_info.get("title") or doc_info.get("file_name") or ""
    parts = [f"{fmt_label} «{title}»" if title else fmt_label]
    counts = []
    for key, label in (("records", "bản ghi"), ("statements", "câu lệnh"),
                       ("elements", "phần tử"), ("definitions", "định nghĩa"),
                       ("rules", "quy tắc"), ("tables", "bảng"),
                       ("comments", "bình luận")):
        value = stats.get(key)
        if value:
            counts.append(f"{value} {label}")
    if counts:
        parts.append(", ".join(counts))
    mode_label = {"FULL_EXTRACTION": "FULL",
                  "SELECTIVE_COMPONENT_PROFILING": "PROFILE có chọn lọc",
                  "HIERARCHICAL_SEMANTIC": "SEMANTIC"}.get(mode, mode)
    parts.append(f"chế độ {mode_label}, {total_chars} ký tự, {len(chunks)} khối")
    notes = []
    if stats.get("components_profiled"):
        notes.append(f"{stats['components_profiled']} thành phần quá lớn được profile")
    if stats.get("redactions"):
        notes.append(f"đã che {stats['redactions']} giá trị nhạy cảm (giữ tên trường)")
    if stats.get("bad_lines"):
        notes.append(f"{stats['bad_lines']} dòng lỗi cú pháp giữ nguyên văn")
    if stats.get("parse_error"):
        notes.append(f"lỗi cú pháp: {stats['parse_error']} — trích xuất văn bản thuần")
    if stats.get("render_truncated") or stats.get("read_truncated"):
        notes.append("vượt giới hạn đọc/trích xuất, có nội dung không đưa vào chunk")
    if stats.get("duplicate_keys"):
        notes.append(f"{stats['duplicate_keys']} khóa trùng trong object")
    if stats.get("replacements"):
        notes.append(f"{stats['replacements']} ký tự không giải mã được")
    if stats.get("entity_defs_skipped"):
        notes.append("bỏ qua khai báo thực thể XML (không tải entity/DTD — nội dung tham chiếu thực thể có thể mất)")
    if omitted:
        notes.append(f"bỏ qua {len(omitted)} nhóm trong chế độ semantic")
    if notes:
        parts.append("; ".join(notes))
    detail = " — ".join(parts)
    return detail[:cfg.MAX_DETAIL_CHARS]