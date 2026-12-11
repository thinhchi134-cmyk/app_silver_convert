"""Lưu thông tin kỹ thuật OCR ảnh tách khỏi nội dung Silver."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory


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
                    if provenance.get("stage") != "ocr" or provenance.get("coordinate_space") != "image_pixels":
                        continue
                    diagnostics.write(json.dumps({
                        "document_id": row.get("document_id"),
                        "version_id": row.get("version_id"),
                        "file_path": row.get("file_path"),
                        "chunk_no": chunk.get("chunk_no"),
                        "content": chunk.get("content"),
                        "provenance": provenance,
                    }, ensure_ascii=False) + "\n")
                    chunk["provenance"] = {
                        key: value for key, value in provenance.items()
                        if key not in {"bbox", "confidence", "coordinate_space", "model"}
                    }
                    changed = True
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        if changed:
            review.replace(silver.with_name(review.name))
            clean.replace(silver)
