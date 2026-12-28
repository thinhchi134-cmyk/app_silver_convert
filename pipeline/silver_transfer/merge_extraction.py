"""Attach recovered text and artifact references to the Silver snapshot."""

from collections import defaultdict
import json
from pathlib import PureWindowsPath
from .chunking import split_text

# hàm records(path) đọc các bản ghi JSONL từ tệp được chỉ định và trả về từng bản ghi dưới dạng từ điển. 
# Nó bỏ qua các dòng trống và giải mã JSON từ mỗi dòng.
def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

# nhận dạng duy nhất cho mỗi bản ghi dựa trên document_id và version_id.
def identity(row):
    return row.get("document_id"), row.get("version_id")

# hàm để hợp nhất các bản ghi từ nhiều nguồn vào một bản ghi cơ sở.
def merge(base, destination, sources):
    extracted = defaultdict(list)
    texts = defaultdict(list)
    for stage, folder, report in sources:
        previews = defaultdict(list)
        for row in records(folder / "preview_manifest.jsonl"):
            previews[identity(row)].append(row)
        for row in records(folder / report):
            key = identity(row)
            extracted[key].append({
                "stage": stage,
                "status": row.get("status", row.get("result")),
                "metadata": row.get("metadata"),
                "converted_path": row.get("converted_path"),
                "previews": previews[key],
                **({"error": row["error"]} if row.get("error") else {}),
            })
        for row in records(folder / "text_chunks.jsonl"):
            texts[identity(row)].append((stage, row))
    # hợp nhất các bản ghi từ các nguồn vào bản ghi cơ sở, thêm thông tin trích xuất và các đoạn văn bản nếu có.
    with destination.open("x", encoding="utf-8") as output:
        for row in records(base):
            key = identity(row)
            if key in extracted and row.get("status") == "UNSUPPORTED":
                extension = PureWindowsPath(row.get("file_name") or "").suffix.lower()
                if extension not in {".dwg", ".dxf", ".bak"}:
                    row["derived_extraction"] = extracted[key]
                chunks = row.setdefault("chunks", [])
                seen = {(chunk.get("page_number"), chunk["content"].strip()) for chunk in chunks}
                for stage, item in texts[key]:
                    if item.get("cad_proxy_inventory"):
                        continue
                    content = item["content"].strip()
                    page = item.get("page_number")
                    for part in split_text(content):
                        normalized = part.strip()
                        # Keep CAD style and title context until font repair and final deduplication.
                        if not normalized or (extension != ".dwg" and (page, normalized) in seen):
                            continue
                        seen.add((page, normalized))
                        provenance = {"stage": stage, "chunk_id": item["chunk_id"]}
                        if item.get("verified_encoding"):
                            provenance["verified_encoding"] = item["verified_encoding"]
                        if item.get("cad_text_styles"):
                            provenance["cad_text_styles"] = item["cad_text_styles"]
                        if item.get("cad_font"):
                            provenance["cad_font"] = item["cad_font"]
                        chunks.append({
                            "chunk_no": len(chunks) + 1,
                            "page_number": page,
                            "section_title": item.get("locator"),
                            "content": part,
                            "provenance": provenance,
                        })
                if extension in {".svg", ".dwg", ".ai"}:
                    conversions = extracted[key]
                    recovered = any(
                        item["status"] in {"SUCCESS", "RECOVERED"} and
                        (item["converted_path"] or item["previews"])
                        for item in conversions
                    )
                    if chunks or recovered:
                        row["status"] = "PARTIAL" if chunks else "METADATA_ONLY"
                        row["detail"] = (
                            "Đã trích xuất nội dung từ tệp hoặc bản chuyển đổi." if chunks
                            else "Đã tạo tệp dẫn xuất hoặc bản xem trước. Chưa có văn bản trích xuất."
                        )
                    else:
                        reasons = "; ".join(dict.fromkeys(
                            f"{item['status']}: {item['error']}" if item.get("error") else str(item["status"])
                            for item in conversions
                        ))
                        row["detail"] = f"Chưa trích xuất được {extension}: {reasons}"[:2000]
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
