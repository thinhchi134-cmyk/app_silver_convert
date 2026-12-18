"""Lưu thông tin kỹ thuật OCR ảnh tách khỏi nội dung Silver."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from core.processing.unicode_normalizer import normalize_record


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
