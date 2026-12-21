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


def export_aero_content(base):
    """Export exactly the final AERO readings, before later labeling or spelling edits."""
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
                    text = unicodedata.normalize("NFC", chunk.get("content") or "").strip()
                    if text and (meta["aero"].get("state") == "verified" or not _suspect_reading(text)):
                        out.write(json.dumps({"content": text}, ensure_ascii=False) + "\n")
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
