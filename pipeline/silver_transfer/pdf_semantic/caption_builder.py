"""Caption and chunk synthesis (spec sections 19, 20).

The description answers: what document is this, which project (if evidenced),
what does it contain, which work items matter, what are the key evidenced
facts, and what conclusions the document itself states. Everything comes from
the Document Memory; nothing is invented and raw OCR noise never enters the
caption. Vectors are never included.
"""
from __future__ import annotations

from .table_merger import _json_list, table_to_text

# Fields whose presence in a caption is most useful for retrieval.
KEY_FACT_FIELDS = (
    "contract_number", "contract_value", "currency", "effective_date",
    "signing_date", "party_a", "party_b", "scope_of_work", "payment_terms",
    "drawing_number", "drawing_title", "project_name", "discipline",
    "document_code", "document_title", "record_number", "inspection_type",
    "work_item", "inspection_result", "quotation_number", "supplier",
    "total", "subtotal", "report_number", "report_period", "progress",
    "letter_number", "subject", "sender", "recipient", "certificate_type",
    "certificate_number", "material_name", "meeting_date", "decisions",
)

PLACEHOLDER_TITLES = {"", "trang dau", "không xác định", "unknown", "n/a", "khác"}

CATEGORY_LEAD = {
    "technical_drawing": "Bản vẽ kỹ thuật",
    "contract": "Hợp đồng",
    "report": "Báo cáo",
    "construction_document": "Tài liệu kỹ thuật thi công",
    "acceptance_record": "Biên bản nghiệm thu",
    "quotation_boq": "Báo giá/BOQ",
    "legal_document": "Văn bản pháp lý",
    "official_letter": "Công văn",
    "material_certificate": "Chứng chỉ xuất xứ/chất lượng vật tư",
    "meeting_minutes": "Biên bản họp",
    "photo_report": "Báo cáo hình ảnh hiện trường",
    "other": "Tài liệu",
}


def _fact_line(fact: dict) -> str:
    value = str(fact["value"]).strip()
    if len(value) > 160:
        value = value[:157] + "…"
    page = fact.get("source_page")
    where = f" (trang {page})" if page else ""
    return f"{fact['field'].replace('_', ' ')}: {value}{where}"


def build_description(category: str, facts: list[dict], sections: list[dict],
                      metadata_ctx: dict, tables: list[dict],
                      pending_count: int = 0) -> str:
    """Compose the Silver description from evidenced facts only.

    `facts` must already be gate-filtered (prompt #4): critical values appear
    only when verified. Use `audit_description` on the result to flag number
    tokens that no verified fact backs.
    """
    parts = []
    lead = CATEGORY_LEAD.get(category, "Tài liệu")
    title = next((f["value"] for f in facts
                  if f["field"] in ("contract_title", "drawing_title", "document_title",
                                    "report_title", "meeting_title") and f["value"]),
                 None)
    sentence = f"{lead} {('“' + str(title).strip('“”\"') + '”') if title else ''}".strip()
    project = metadata_ctx.get("project_name") or next(
        (f["value"] for f in facts if f["field"] == "project_name" and f["value"]), None)
    code = metadata_ctx.get("project_code")
    if project:
        sentence += f" của dự án {project}" + (f" ({code})" if code and code != project else "")
    parts.append(sentence + ".")

    parties = [f["value"] for f in facts
               if f["field"] in ("party_a", "party_b", "supplier", "customer",
                                 "sender", "recipient", "manufacturer") and f["value"]]
    if parties:
        unique = list(dict.fromkeys(str(p) for p in parties))
        parts.append("Các bên liên quan: " + " và ".join(unique[:4]) + ".")

    section_titles = [s["title"] for s in sections if s.get("title")
                      and s["title"].strip().casefold() not in PLACEHOLDER_TITLES]
    if section_titles:
        unique = list(dict.fromkeys(section_titles))
        # Review prompt #5: sample titles at an even stride over the WHOLE
        # document so late sections of a long file are represented — never
        # only the first 8 (head bias).
        if len(unique) <= 8:
            shown = unique
        else:
            idx = sorted({round(i * (len(unique) - 1) / 7) for i in range(8)})
            shown = [unique[i] for i in idx]
        parts.append("Nội dung chính gồm: " + "; ".join(shown) + ".")

    work_item = metadata_ctx.get("work_item") or next(
        (f["value"] for f in facts if f["field"] == "work_item" and f["value"]), None)
    if work_item:
        parts.append(f"Hạng mục liên quan: {work_item}.")

    key_facts = []
    seen = set()
    for fact in facts:
        if fact["field"] in KEY_FACT_FIELDS and fact["value"] is not None \
                and fact["field"] not in seen:
            seen.add(fact["field"])
            key_facts.append(_fact_line(fact))
    if key_facts:
        parts.append("Thông tin quan trọng: " + "; ".join(key_facts[:10]) + ".")

    if tables:
        big = max(tables, key=lambda t: len(_json_list(t.get("rows"))))
        parts.append(f"Tài liệu có bảng biểu dữ liệu "
                     f"({len(_json_list(big.get('rows')))} hàng, "
                     f"trang {big.get('start_page')}–{big.get('end_page')}).")

    conclusions = [f["value"] for f in facts
                   if f["field"] in ("inspection_result", "conclusion", "decisions")
                   and f["value"]]
    if conclusions:
        parts.append("Kết luận ghi trong tài liệu: " + str(conclusions[0])[:200] + ".")

    if pending_count:
        parts.append(f"Có {pending_count} giá trị quan trọng chưa xác minh, cần xem lại.")

    filing = metadata_ctx.get("filing_sentence")
    if filing:
        parts.append(filing)
    return " ".join(parts)


def audit_description(description: str, verified_tokens: set) -> list[str]:
    """Number tokens in a composed description that no verified fact backs."""
    from .evidence_gate import scan_for_unverified
    return scan_for_unverified(description, verified_tokens)


def build_chunks(sections: list[dict], page_summaries: dict, facts_by_section: dict,
                 tables: list[dict], tools_used: list | None = None) -> list[dict]:
    """Topic chunks: one per section plus dedicated chunks for every table.

    No silent truncation (prompt #1/#5): every fact line of a section and
    every table — even tables with fewer than 3 rows — becomes chunk content;
    oversized text is split downstream by split_chunks, never dropped here.
    Each chunk carries section_id, evidence_pages and the tools that produced
    it (prompt #13).
    """
    tools = list(tools_used or [])
    chunks = []
    for section in sections:
        section_id = section["section_id"]
        start, end = section["start_page"], section.get("end_page") or section["start_page"]
        pages = range(start, end + 1)
        summary_lines = [f"Trang {p}: {page_summaries[p]}" for p in pages
                         if page_summaries.get(p)]
        section_facts = [f for f in facts_by_section.get(section_id, [])
                         if f["value"] is not None]
        fact_lines = [_fact_line(f) for f in section_facts]
        title = str(section.get("title") or "").strip()
        if title.casefold() in PLACEHOLDER_TITLES:
            title = ""  # placeholder titles from the VLM are noise, never captions
        content_parts = []
        if title:
            content_parts.append(f"Phần: {title}.")
        if summary_lines:
            content_parts.append(" ".join(summary_lines))
        if fact_lines:
            content_parts.append("Dữ liệu chính: " + "; ".join(fact_lines) + ".")
        content = " ".join(part for part in content_parts if part).strip()
        if not content:
            continue
        evidence_pages = sorted({f.get("source_page") for f in section_facts
                                 if f.get("source_page")} | set(pages))
        chunks.append({
            "section_title": title or f"Trang {start}",
            "page_number": start,
            "content": content,
            "provenance": {"source_pages": list(pages), "stage": "pdf_semantic",
                           "section_id": section_id,
                           "evidence_pages": evidence_pages,
                           "tools_used": tools},
        })
    for table in tables:
        rows = _json_list(table.get("rows"))
        # Every table gets a chunk (prompt #5): small tables are search-worthy
        # data, not noise to discard.
        text = table_to_text(table)
        row_pages = sorted({_row_source_page(row, table) for row in rows})
        evidence_pages = row_pages or list(range(table["start_page"],
                                                 table["end_page"] + 1))
        chunks.append({
            "section_title": f"Bảng {table['table_id']} (trang {table['start_page']}"
                             f"–{table['end_page']})",
            "page_number": table["start_page"],
            "content": text,
            "provenance": {"source_pages": evidence_pages,
                           "stage": "pdf_semantic", "table_id": table["table_id"],
                           "section_id": table.get("section_id"),
                           "evidence_pages": evidence_pages,
                           # Review prompt #1: table cells come from VLM
                           # extraction and are NOT individually verified —
                           # the chunk says so instead of implying certainty.
                           "verification": "vlm_extracted_unverified",
                           "tools_used": tools},
        })
    return chunks


def _row_source_page(row, table: dict) -> int:
    """Per-row page provenance kept by TableMerger.persist (prompt #5)."""
    if isinstance(row, dict) and row.get("page"):
        return int(row["page"])
    return int(table.get("start_page") or 0)