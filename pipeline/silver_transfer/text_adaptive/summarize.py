"""Stages 9-14 of the adaptive text pipeline: deterministic PROFILE-mode
summarisation.

Emits compact, searchable, coverage-aware chunks: identity first, then the
mandatory-retention diagnostics (rare critical errors are never frequency-
dropped), event templates, table profiles, key-value parameters, status lines
and representative stacks, and finally the prose sections selected with the
shared pdf_adaptive TF-IDF vocabulary and bounded-Jaccard redundancy check.

Raw log-entry blocks already represented by the event/table profiles are
excluded from prose selection so PROFILE mode never duplicates its own
profiles. No LLM, no embeddings, no network; every choice is deterministic.
"""
from __future__ import annotations

from types import SimpleNamespace

from core.processing.content_cleaner import split_text

from ..pdf_adaptive.extract import IDENT_RE
from ..pdf_adaptive.summarize import (
    _classify,
    _keywords,
    _score,
    _select_section,
    _tokens,
)

from .extract import (
    CATEGORY_LABELS,
    _event_like_line,
    _normalized_key,
)

SEVERITY_ORDER = {"FATAL": 0, "CRITICAL": 1, "SEVERE": 2, "ERROR": 3,
                  "WARNING": 4, "NOTICE": 5, "INFO": 6, "DEBUG": 7,
                  "TRACE": 8, "UNKNOWN": 9}


def _event_like(text: str) -> bool:
    """True when the first line of a block is a raw log entry head (severity
    or timestamp). Such blocks are already represented by the event profiles
    and are dropped from prose selection in log-dominated contexts."""
    return _event_like_line(text.strip().split("\n", 1)[0][:120])


def _table_ranges(extractor) -> list:
    return [(p.start_line, p.end_line) for p in extractor.tables.profiles
            if p.start_line and p.end_line]


def _in_table(block, ranges: list) -> bool:
    if block.start_line is None or block.end_line is None or not ranges:
        return False
    span = block.end_line - block.start_line + 1
    for start, end in ranges:
        overlap = min(block.end_line, end) - max(block.start_line, start) + 1
        if overlap > 0 and overlap >= 0.8 * span:
            return True
    return False


def _retained_keys(extractor) -> set:
    """Normalized keys of everything the profiles already retain, so prose
    selection never re-emits the same diagnostic/status/stack text."""
    events = extractor.events
    keys = set()
    for entry in events.distinct_critical.values():
        keys.add(_normalized_key(entry.message))
    for entry in events.distinct_warning.values():
        keys.add(_normalized_key(entry.message))
    for item in events.status_lines:
        keys.add(_normalized_key(item["message"]))
    for item in events.stacks:
        keys.add(_normalized_key(item["message"]))
    keys.discard("")
    return keys


def _diag_line(entry) -> str:
    span = f"dòng {entry.first_line}"
    if entry.last_line != entry.first_line:
        span += f"–{entry.last_line}"
    times = f" ×{entry.count}" if entry.count > 1 else ""
    message = entry.message.replace("\n", " | ")[:300]
    return f"[{entry.severity}] ({span}{times}) {message}"


def _protected_entries(extractor, cfg, features: dict, category: str,
                       total_chars: int, file_name) -> list:
    """Mandatory sections emitted first and never dropped by the budget."""
    events = extractor.events
    tables = extractor.tables
    cap = cfg.MAX_REPRESENTATIVE_EXAMPLES
    entries: list = []

    ident = []
    ident.append(f"Tệp: {file_name}" if file_name else "Tệp: (không rõ tên)")
    encoding = extractor.encoding or "utf-8"
    note = f" ({extractor.encoding_note})" if extractor.encoding_note else ""
    ident.append(f"Đuôi: {features.get('extension') or '?'} · "
                 f"Bảng mã: {encoding}{note}")
    ident.append(f"Dung lượng: {features.get('file_size', 0)} byte · "
                 f"{extractor.counters.physical_lines} dòng · "
                 f"{total_chars} ký tự giải mã")
    ident.append(f"Phân loại: {CATEGORY_LABELS.get(category, category)}")
    ident.append("Chế độ: PROFILE_EXTRACTION — hồ sơ hoá chọn lọc, không phải toàn văn.")
    if events.events:
        severities = ", ".join(
            f"{name}={count}"
            for name, count in sorted(events.severity_counts.items(),
                                      key=lambda kv: (SEVERITY_ORDER.get(kv[0], 9), kv[0])))
        ident.append(f"{events.events} sự kiện · mức: {severities}")
    if extractor.redactions:
        ident.append(f"Đã che {extractor.redactions} giá trị nhạy cảm (giữ tên "
                     "trường); nội dung có thể thiếu.")
    entries.append({"title": "Danh tính tệp", "content": "\n".join(ident),
                    "lines": None})

    crits = sorted(events.distinct_critical.values(),
                   key=lambda d: (SEVERITY_ORDER.get(d.severity, 9), d.first_line))
    if crits:
        lines = [_diag_line(entry) for entry in crits[:cap]]
        if len(crits) > cap:
            lines.append(f"... và {len(crits) - cap} thông báo FATAL/CRITICAL/ERROR "
                         "khác (đã giữ có giới hạn trong hồ sơ metadata).")
        entries.append({"title": "Lỗi nghiêm trọng (giữ bắt buộc)",
                        "content": "\n".join(lines), "lines": None})

    warns = sorted(events.distinct_warning.values(),
                   key=lambda d: (SEVERITY_ORDER.get(d.severity, 9), d.first_line))
    if warns:
        lines = [_diag_line(entry) for entry in warns[:cap]]
        if len(warns) > cap:
            lines.append(f"... và {len(warns) - cap} cảnh báo riêng biệt khác.")
        entries.append({"title": "Cảnh báo đáng chú ý",
                        "content": "\n".join(lines), "lines": None})

    tops = sorted(events.templates.values(), key=lambda s: (-s.count, s.template))
    if tops:
        lines = []
        for stat in tops[:cap]:
            line = f"×{stat.count} [{stat.severity}] {stat.template}"
            if stat.identifiers:
                line += " · ảnh hưởng: " + ", ".join(stat.identifiers[:5])
            line += f" (dòng {stat.first_line}–{stat.last_line})"
            lines.append(line)
        if events.template_overflow:
            lines.append(f"... và {events.template_overflow} mẫu khác (tràn giới "
                         f"hạn {cfg.MAX_TEMPLATES} mẫu, số đếm xấp xỉ).")
        entries.append({"title": "Mẫu sự kiện nổi bật",
                        "content": "\n".join(lines), "lines": None})

    if tables.profiles or tables.overflow:
        lines = []
        for profile in tables.profiles[:10]:
            lines.extend(profile.render())
        if len(tables.profiles) > 10:
            lines.append(f"... và {len(tables.profiles) - 10} bảng khác (trong "
                         "hồ sơ metadata).")
        if tables.overflow:
            lines.append(f"Bỏ {tables.overflow} bảng do tràn giới hạn "
                         f"{cfg.MAX_TABLES}.")
        entries.append({"title": "Bảng dữ liệu",
                        "content": "\n".join(lines), "lines": None})

    if extractor.kv.pairs:
        items = sorted(extractor.kv.pairs.items())
        lines = []
        for key, entry in items[:40]:
            values = " | ".join(value for value, _line in
                                entry["values"][:cfg.MAX_KV_VALUES_PER_KEY])
            suffix = f" (×{entry['count']})" if entry["count"] > 1 else ""
            if entry["overflow"]:
                suffix += f" · +{entry['overflow']} giá trị khác"
            lines.append(f"{key} = {values}{suffix}")
        if len(items) > 40:
            lines.append(f"... và {len(items) - 40} tham số khác.")
        entries.append({"title": "Tham số (khóa-giá trị)",
                        "content": "\n".join(lines), "lines": None})

    if events.status_lines:
        lines = [f"(dòng {item['line']}) {item['message'][:200]}"
                 for item in events.status_lines[:20]]
        if len(events.status_lines) > 20:
            lines.append(f"... và {len(events.status_lines) - 20} dòng trạng thái khác.")
        entries.append({"title": "Dòng trạng thái",
                        "content": "\n".join(lines), "lines": None})

    if events.stacks:
        lines = []
        for item in events.stacks[:2]:
            lines.append(f"--- Stack (dòng {item['line']}) ---")
            lines.extend(item["message"].split("\n")[:12])
        if len(events.stacks) > 2:
            lines.append(f"... và {len(events.stacks) - 2} stack trace khác.")
        entries.append({"title": "Stack trace đại diện",
                        "content": "\n".join(lines), "lines": None})

    return entries


def _prose_sections(blocks: list, cfg, total_chars: int) -> list:
    """Group blocks by the heading titles tracked during extraction; without
    headings, deterministic character-budget grouping over document order
    (titles stay None, never invented)."""
    if not blocks:
        return []
    groups: list = []
    prev = object()
    current_title = None
    current: list = []
    for block in blocks:
        if block.section is not prev:
            if current:
                groups.append((current_title, current))
            current_title = block.section
            current = []
        prev = block.section
        current.append(block)
    if current:
        groups.append((current_title, current))

    if len(groups) == 1 and groups[0][0] is None:
        target = cfg.target_chunks()
        count = max(1, min(target, len(blocks)))
        per = max(1, total_chars // count)
        sections: list = []
        cur: list = []
        size = 0
        for block in blocks:
            cur.append(block)
            size += len(block.text)
            if size >= per and len(sections) < count - 1:
                sections.append({"title": None, "blocks": cur})
                cur = []
                size = 0
        if cur:
            sections.append({"title": None, "blocks": cur})
        return sections
    return [{"title": title, "blocks": sblocks} for title, sblocks in groups]


def _select_prose(sections: list, blocks: list, cfg) -> tuple:
    """Budget-proportional, score-greedy selection with a bounded Jaccard
    redundancy check (shared pdf_adaptive machinery)."""
    target = cfg.target_chunks()
    total_size = sum(max(1, sum(len(b.text) for b in s["blocks"])) for s in sections)
    total_budget = target * cfg.MAX_CHUNK_CHARS
    pos = {id(b): i for i, b in enumerate(blocks)}
    token_sets = {id(b): set(_tokens(b.text)) for b in blocks}
    selected_sets: list = []
    per_section: list = []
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
        lines = [b for b in chosen if b.start_line is not None]
        span = None
        if lines:
            span = (min(b.start_line for b in lines),
                    max((b.end_line or b.start_line) for b in lines))
        per_section.append({
            "title": section["title"] or f"Phần {index + 1}",
            "content": content,
            "lines": span,
            "priority": (sum(b.score for b in chosen),
                         any(IDENT_RE.search(b.text) for b in chosen)),
        })

    cap = target + max(5, target // 4)
    omitted: list = []
    if len(per_section) > cap:
        ranked = sorted(per_section,
                        key=lambda s: (-s["priority"][0], -int(s["priority"][1]),
                                       s["title"]))
        keep_ids = {id(s) for s in ranked[:cap]}
        omitted = [s["title"] for s in ranked[cap:]]
        per_section = [s for s in per_section if id(s) in keep_ids]
    return per_section, omitted


def _build_chunks(entries: list, cfg) -> list:
    chunks: list = []
    for entry in entries:
        content = entry["content"]
        if not content.strip():
            continue
        parts = ([p for p in split_text(content)]
                 if len(content) > 2 * cfg.MAX_CHUNK_CHARS
                 else [content])
        for j, part in enumerate(parts):
            title = (entry["title"] if len(parts) == 1
                     else f"{entry['title']} ({j + 1}/{len(parts)})")
            provenance = {"stage": "text_adaptive", "mode": "profile"}
            if entry.get("lines"):
                provenance["source_lines"] = list(entry["lines"])
            chunks.append({"chunk_no": len(chunks) + 1, "page_number": None,
                           "section_title": title, "content": part,
                           "provenance": provenance})
    return chunks


def _detail(extractor, cfg, features: dict, category: str, total_chars: int,
            file_name, chunks: list, omitted: list, keywords: list) -> str:
    label = CATEGORY_LABELS.get(category, "tệp văn bản")
    events = extractor.events
    parts = [f"Tệp {label}" + (f" «{file_name}»" if file_name else "")
             + f" — {extractor.counters.physical_lines} dòng, {total_chars} ký tự "
               "(hồ sơ hoá chọn lọc; nội dung đầy đủ nằm trong tệp gốc)."]
    if events.events:
        severities = ", ".join(
            f"{name}={count}"
            for name, count in sorted(events.severity_counts.items(),
                                      key=lambda kv: (SEVERITY_ORDER.get(kv[0], 9), kv[0])))
        parts.append(f"{events.events} sự kiện được nhóm; mức: {severities}.")
    if extractor.tables.profiles:
        parts.append(f"{len(extractor.tables.profiles)} bảng, "
                     f"{sum(p.rows for p in extractor.tables.profiles)} dòng dữ liệu.")
    if extractor.kv.pairs:
        parts.append(f"{len(extractor.kv.pairs)} tham số khóa-giá trị.")
    if chunks:
        parts.append(f"{len(chunks)} nhóm nội dung có thể tìm kiếm.")
    if keywords:
        parts.append("Từ khóa: " + ", ".join(keywords[:25]) + ".")
    if omitted:
        parts.append(f"Bỏ qua {len(omitted)} nhóm ít quan trọng nhất để giữ ngân sách chunk"
                     + (": " + "; ".join(omitted[:6]) if len(omitted) <= 6 else "") + ".")
    if extractor.redactions:
        parts.append(f"Đã che {extractor.redactions} giá trị nhạy cảm (giữ tên trường).")
    detail = " ".join(parts)
    if len(detail) > cfg.MAX_DETAIL_CHARS:
        detail = detail[:cfg.MAX_DETAIL_CHARS].rsplit(" ", 1)[0] + "…"
    return detail


def summarize_profile(blocks: list, extractor, cfg, features: dict,
                      category: str, total_chars: int) -> tuple:
    """Entry point used by _assemble for PROFILE_EXTRACTION mode. Returns
    (detail, chunks); deterministic and budget-bounded."""
    events = extractor.events
    file_name = getattr(extractor, "file_name", None)
    ranges = _table_ranges(extractor)
    retained = _retained_keys(extractor)

    candidates: list = []
    heads = 0
    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        if _in_table(block, ranges):
            continue
        if _normalized_key(text) in retained:
            continue
        candidates.append(block)
        if _event_like(text):
            heads += 1

    # In log-dominated contexts the raw event-head blocks are dropped: the
    # templates/diagnostics profiles already carry them (no duplication).
    if candidates and events.templates and (
            category == "EVENT_LOG" or heads >= 0.6 * len(candidates)):
        prose = [b for b in candidates if not _event_like(b.text.strip())]
    else:
        prose = candidates

    entries = _protected_entries(extractor, cfg, features, category,
                                 total_chars, file_name)
    omitted: list = []
    sections = _prose_sections(prose, cfg, total_chars)
    if prose and sections:
        doc_type = _classify(prose, sections)
        _score(prose, sections, doc_type, cfg)
        selected, omitted = _select_prose(sections, prose, cfg)
        entries.extend(selected)

    chunks = _build_chunks(entries, cfg)

    kw_source = prose or [SimpleNamespace(text=stat.first_raw)
                          for stat in sorted(events.templates.values(),
                                             key=lambda s: (-s.count, s.template))[:20]]
    keywords = _keywords(kw_source, cfg) if kw_source else []
    detail = _detail(extractor, cfg, features, category, total_chars,
                     file_name, chunks, omitted, keywords)
    return detail, chunks