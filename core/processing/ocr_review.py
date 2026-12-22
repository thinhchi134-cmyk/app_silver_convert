"""Lưu thông tin kỹ thuật OCR ảnh tách khỏi nội dung Silver."""

import json
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from core.processing.unicode_normalizer import normalize_record


def _suspect_reading(text):
    """Flag conflicting script/phonetic evidence, without rewriting names or codes."""
    if "\ufffd" in text or any(unicodedata.category(c) == "Cc" and c not in "\r\n\t" for c in text):
        return True
    words = re.findall(r"[^\W\d_]+", text.casefold())
    if not any(c in "đ\u0300\u0301\u0303\u0309\u0323\u031b\u0306\u0302"
               for c in unicodedata.normalize("NFD", text.casefold())):
        return False
    plain = ["".join(c for c in unicodedata.normalize("NFD", word)
                     if not unicodedata.combining(c)) for word in words]
    # Require two suspect accented words. Do not reject a code or a single foreign name.
    suspect = 0
    for word, base in zip(words, plain):
        if word == base:
            continue
        vowel_groups = re.findall("[aeiouy]+", base)
        if (len(vowel_groups) != 1 or len(vowel_groups[0]) > 3
                or re.match(r"^(?!ngh)[bcdfghjklmnpqrstvwxzđ]{3,}", base)
                or any(c in "äëïöüÿß" for c in word)
                or sum(c in "\u0300\u0301\u0303\u0309\u0323"
                       for c in unicodedata.normalize("NFD", word)) > 1):
            suspect += 1
    return suspect >= 2


def is_aero_final(aero):
    """V3 decisions take precedence over compatibility row states."""
    decision = aero.get("decision")
    state = decision.get("state") if decision else aero.get("state")
    return state in {"verified", "accepted"}


def filter_aero_filled(path):
    """Keep the unfiltered evidence in silver_base. Filter before indexing."""
    with TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory) / path.name
        with path.open(encoding="utf-8-sig") as source, temp.open("w", encoding="utf-8") as out:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                kept = []
                for chunk in row.get("chunks") or ():
                    meta = chunk.get("provenance") or {}
                    aero = meta.get("aero")
                    if meta.get("stage") == "ocr" and aero and not is_aero_final(aero):
                        continue
                    kept.append(chunk)
                if len(kept) != len(row.get("chunks") or ()):
                    row["chunks"] = kept
                    if "chunk_count" in row:
                        row["chunk_count"] = len(kept)
                    line = json.dumps(row, ensure_ascii=False) + "\n"
                out.write(line)
        temp.replace(path)


def export_aero_content(base):
    """Export exactly the final AERO readings that were ACCEPTED (AERO V3 §14.3).

    Regions conflict/unresolved (state review_required|conflict|unresolved) bị
    loại khỏi file này và được ghi vào aero_unresolved.jsonl bằng
    export_aero_unresolved — không xuất nội dung đang xung đột, không mất dữ
    liệu chưa xử lý được."""
    target = base.with_name("aero_final.jsonl")
    with TemporaryDirectory(dir=base.parent) as directory:
        temp = Path(directory) / target.name
        with base.open(encoding="utf-8-sig") as source, temp.open("w", encoding="utf-8", newline="\n") as out:
            for line in source:
                if not line.strip():
                    continue
                for chunk in json.loads(line).get("chunks") or ():
                    meta = chunk.get("provenance") or {}
                    if meta.get("stage") != "ocr" or not meta.get("aero"):
                        continue
                    aero = meta["aero"]
                    if not is_aero_final(aero):
                        continue
                    text = unicodedata.normalize("NFC", chunk.get("content") or "").strip()
                    if text:
                        out.write(json.dumps({"content": text}, ensure_ascii=False) + "\n")
        temp.replace(target)
    return target


def export_aero_unresolved(base):
    """Export regions chưa đủ bằng chứng (AERO V3 §14.4 + V3.1 R6) — KHÔNG
    làm mất dữ liệu chưa xử lý được. Mỗi dòng: {document_id, version_id,
    file_path, page_number, bbox, candidates, reason, classification,
    aero_state, disputed?, reread_attempted?}.

    candidates là DANH SÁCH OBJECT {text, confidence, engine} (R6 — đồng bộ
    confidence của từng ứng viên với unresolved), lấy từ
    provenance.aero.unresolved/decision; thiếu thông tin decision ⇒ fallback
    content của chunk làm ứng viên duy nhất với reason theo state. Reading bị
    nghi ngờ (suspect) nhưng không nằm trong trạng thái unresolved và không
    được export_aero_content phát hành final ⇒ vẫn ghi vào đây với reason
    "suspect_reading_not_final" (không mất dữ liệu).
    """
    target = base.with_name("aero_unresolved.jsonl")
    with TemporaryDirectory(dir=base.parent) as directory:
        temp = Path(directory) / target.name
        with base.open(encoding="utf-8-sig") as source, temp.open("w", encoding="utf-8", newline="\n") as out:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                for chunk in row.get("chunks") or ():
                    meta = chunk.get("provenance") or {}
                    if meta.get("stage") != "ocr" or not meta.get("aero"):
                        continue
                    aero = meta["aero"]
                    state = aero.get("state")
                    base_entry = {
                        "document_id": row.get("document_id"),
                        "version_id": row.get("version_id"),
                        "file_path": row.get("file_path"),
                        "page_number": chunk.get("page_number"),
                        "bbox": meta.get("bbox"),
                    }
                    content = unicodedata.normalize("NFC", chunk.get("content") or "").strip()
                    dstate = (aero.get("decision") or {}).get("state")
                    if dstate in ("deferred", "searchable") \
                            or state == "searchable":
                        continue
                    if is_aero_final(aero):
                        continue
                    info = aero.get("decision") or aero.get("unresolved") or {}
                    fallback = ("suspect_reading_not_final" if state == "observed" and _suspect_reading(content)
                                else f"aero_state_{state}")
                    raw_cands = [c for c in (info.get("candidates") or ())
                                 if isinstance(c, dict) and c.get("text")]
                    if not raw_cands and content:
                        raw_cands = [{"text": content,
                                      "confidence": meta.get("confidence"),
                                      "engine": meta.get("model")}]
                    entry = dict(base_entry)
                    entry.update({
                        "candidates": [{"text": c.get("text"),
                                        "confidence": c.get("confidence"),
                                        "engine": c.get("engine")}
                                       for c in raw_cands],
                        "reason": info.get("reason") or fallback,
                        "classification": info.get("classification"),
                        "aero_state": state,
                    })
                    disputed = info.get("disputed")
                    if disputed:
                        entry["disputed"] = disputed
                    if info.get("reread_attempted") is not None:
                        entry["reread_attempted"] = info["reread_attempted"]
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
        temp.replace(target)
    return target


_AERO_SEARCH_STATES = ("verified", "searchable")


def export_aero_search(base):
    """Export verified + searchable cho search index (V4 §5) — searchable
    KHÔNG vào silver_filled/aero_final (không ghi đè nội dung verified trong
    Silver/handoff); chỉ tham gia SEARCH với state riêng để xếp hạng.
    Mỗi dòng: {document_id, region_id, content, state, page_number, bbox}."""
    target = base.with_name("aero_search.jsonl")
    with TemporaryDirectory(dir=base.parent) as directory:
        temp = Path(directory) / target.name
        with base.open(encoding="utf-8-sig") as source, temp.open("w", encoding="utf-8", newline="\n") as out:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                for i, chunk in enumerate(row.get("chunks") or ()):
                    meta = chunk.get("provenance") or {}
                    if meta.get("stage") != "ocr" or not meta.get("aero"):
                        continue
                    aero = meta["aero"]
                    state = (aero.get("decision") or {}).get("state") \
                        or aero.get("state")
                    if state not in _AERO_SEARCH_STATES:
                        continue
                    text = unicodedata.normalize(
                        "NFC", chunk.get("content") or "").strip()
                    if not text:
                        continue
                    out.write(json.dumps({
                        "document_id": row.get("document_id"),
                        "version_id": row.get("version_id"),
                        "region_id": str(aero.get("region")
                                         or aero.get("evidence_ref")
                                         or f"line:{i}"),
                        "content": text,
                        "state": state,
                        "page_number": chunk.get("page_number"),
                        "bbox": meta.get("bbox"),
                    }, ensure_ascii=False) + "\n")
        temp.replace(target)
    return target


def separate_image_ocr_details(silver):
    with TemporaryDirectory(prefix=".ocr-review-", dir=silver.parent) as directory:
        clean = Path(directory) / silver.name
        review = Path(directory) / "ocr_review.jsonl"
        changed = False
        with silver.open(encoding="utf-8-sig") as source, \
                clean.open("w", encoding="utf-8", newline="\n") as output, \
                review.open("w", encoding="utf-8", newline="\n") as diagnostics:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                for chunk in row.get("chunks") or ():
                    provenance = chunk.get("provenance") or {}
                    keep = {"stage", "archive_member", "member_extension"}
                    if provenance.get("stage") != "ocr" or set(provenance) <= keep:
                        continue
                    diagnostics.write(json.dumps({
                        "document_id": row.get("document_id"),
                        "version_id": row.get("version_id"),
                        "file_path": row.get("file_path"),
                        "chunk_no": chunk.get("chunk_no"),
                        "content": chunk.get("content"),
                        "provenance": provenance,
                    }, ensure_ascii=False) + "\n")
                    chunk["provenance"] = {k: provenance[k] for k in keep if k in provenance}
                    changed = True
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        if changed:
            review.replace(silver.with_name(review.name))
            clean.replace(silver)


def export_clean_content(silver):
    """Project the final batch after labeling, without parser or diagnostic fields."""
    target = silver.with_name("silver_content.jsonl")
    with TemporaryDirectory(dir=silver.parent) as directory:
        temp = Path(directory) / target.name
        with silver.open(encoding="utf-8-sig") as source, temp.open("w", encoding="utf-8", newline="\n") as out:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                clean = {k: row[k] for k in ("document_id", "version_id", "project_code",
                         "file_name", "file_path", "proposed_label_codes", "summary", "keywords",
                         "member_summaries") if k in row}
                clean["chunks"] = [
                    {k: item[k] for k in ("chunk_no", "page_number", "content", "content_no_marks") if k in item}
                    for item in row.get("chunks") or ()
                ]
                out.write(json.dumps(normalize_record(clean), ensure_ascii=False) + "\n")
        temp.replace(target)
    return target
