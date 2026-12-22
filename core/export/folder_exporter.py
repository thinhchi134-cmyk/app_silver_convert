"""Export server JSONL chunks from a completed Silver Transfer batch manifest."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path, PureWindowsPath
import re
import filecmp
from tempfile import TemporaryDirectory
from .jsonl_exporter import read_rows
from core.processing.image_outputs import batch_lines

# Giới hạn kích thước chunk dữ liệu để đảm bảo rằng mỗi chunk không vượt quá 20.000 ký tự.
CHUNK_LIMIT = 20_000
# Thiết lập múi giờ cho việc tải lên các tệp, ở đây là UTC+7.
UPLOAD_ZONE = timezone(timedelta(hours=7))
# Hàm read_rows(path) được sử dụng để đọc các dòng từ một tệp JSONL (JSON Lines) và trả về từng dòng dưới dạng đối tượng JSON.

#hàm identity(row) được sử dụng để lấy cặp (document_id, version_id) từ một bản ghi, giúp xác định duy nhất một phiên bản tài liệu.
def identity(row):
    return row["document_id"], row["version_id"]

#hàm để xác định loại tệp dựa trên thông tin trong bản ghi và nhóm xử lý. Nó kiểm tra các điều kiện khác nhau để phân loại tệp thành các loại như "anh_ocr", "excel", "van_ban", hoặc dựa trên phần mở rộng tệp.
def file_kind(record, route):
    if route == "anh-ocr":
        if any((c.get("provenance") or {}).get("stage") == "image_caption"
               for c in record["chunks"]):
            return "anh_mo_ta"
        if any((chunk.get("provenance") or {}).get("stage") == "ocr"
               and chunk.get("content", "").strip() for chunk in record["chunks"]):
            return "anh_ocr"
        if ((record["status"] == "METADATA_ONLY"
             or any((chunk.get("provenance") or {}).get("stage") == "vlm" for chunk in record["chunks"]))
                and "No OCR text passed the confidence filter." in (record.get("detail") or "")):
            return "anh_ko_ocr"
        return "anh_ocr_can_kiem_tra"
    extension = PureWindowsPath(record["file_name"]).suffix.lower().removeprefix(".")
    if extension in {"xls", "xlsx", "xlsm"}:
        return "excel"
    if route == "van-ban":
        return "van_ban"
    return extension if re.fullmatch(r"[a-z0-9]{1,12}", extension) else route.replace("-", "_")

#hàm grouped_rows(path, field) được sử dụng để nhóm các bản ghi từ một tệp JSONL dựa trên một trường cụ thể. Nó trả về một từ điển mà mỗi khóa là giá trị của trường đó và giá trị là danh sách các bản ghi tương ứng.
def grouped_rows(path, field):
    groups = defaultdict(list)
    if path.is_file():
        for row in read_rows(path):
            groups[row[field]].append(row)
    return groups

#hàm sẽ được sử dụng để thêm một chunk dữ liệu vào một bản ghi. Nó chia nội dung thành các chunk nhỏ hơn nếu vượt quá giới hạn kích thước và thêm thông tin về tiêu đề, số trang, và giai đoạn xử lý.
def append_chunk(record, title, content, stage):
    for offset in range(0, len(content), CHUNK_LIMIT):
        record["chunks"].append({
            "chunk_no": len(record["chunks"]) + 1,
            "page_number": None,
            "section_title": title,
            "content": content[offset:offset + CHUNK_LIMIT],
            "provenance": {"stage": stage},
        })

# Đối chiếu bảng Parquet với manifest rồi thêm cấu trúc bảng và từng hàng vào bản ghi.
def append_parquet(record, entry, folder):
    from pyarrow.parquet import ParquetFile

    name = PureWindowsPath(entry["parquet_path"]).name
    path = folder / name
    table = ParquetFile(path)
    if table.metadata.num_rows != entry["rows"] or table.schema_arrow.names != entry["columns"]:
        raise ValueError(f"Parquet differs from table manifest: {path}")
    title = f"Parquet: {entry.get('sheet_name') or record['file_name']}"[:180]
    header = json.dumps({
        "table": name,
        "sheet": entry.get("sheet_name"),
        "columns": entry["columns"],
        "row_count": entry["rows"],
    }, ensure_ascii=False)
    append_chunk(record, title, header, "parquet")
    buffer = []
    size = 0
    row_number = 0
    for batch in table.iter_batches(batch_size=256):
        columns = [column.to_pylist() for column in batch.columns]
        for cells in zip(*columns):
            row_number += 1
            line = json.dumps({"row": row_number, "values": cells}, ensure_ascii=False, default=str)
            if buffer and size + len(line) + 1 > CHUNK_LIMIT:
                append_chunk(record, title, "\n".join(buffer), "parquet")
                buffer, size = [], 0
            buffer.append(line)
            size += len(line) + 1
    if buffer:
        append_chunk(record, title, "\n".join(buffer), "parquet")
    if row_number != entry["rows"]:
        raise ValueError(f"Parquet row inventory mismatch: {path}")

# Kiểm tra manifest và xuất JSONL theo dự án, thời điểm tải lên và loại tệp.
def _write_upload(source, target):
    """Keep the document envelope, but publish one text field per OCR chunk."""
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        for row in read_rows(source):
            row["chunks"] = [
                {"content": c["content"]} if (c.get("provenance") or {}).get("stage") == "ocr"
                else c for c in row["chunks"]
            ]
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


class IncrementalExport:
    """Replay completed batches in job order on resume; never append to a published file."""
    def __init__(self, root, limit):
        self.root = root
        self.limit = limit
        self.seen = set()
        self.numbers = Counter()
        self.owners = {}

    def publish(self, batch):
        manifest = {"layout_version": 2, "batch_size_limit": self.limit, "batches": [batch]}
        return export(self.root, manifest, session=self)


def export(root, manifest, selected_group=None, *, session=None):
    if manifest.get("layout_version") != 2:
        raise ValueError("Upload export requires a project/upload-time manifest (layout_version 2).")
    limit = manifest["batch_size_limit"]
    if type(limit) is not int or not 1 <= limit <= 5000:
        raise ValueError("Invalid batch size.")
    ready = root / "upload_ready"
    if session is None and ready.exists():
        raise FileExistsError(ready)
    skipped = set()
    skipped_report = root / "skipped_batches.json"
    if session is None and skipped_report.is_file():
        skipped = set(json.loads(skipped_report.read_text(encoding="utf-8")).get("batch_ids", []))
    selected = [batch for batch in manifest["batches"]
                if batch["batch_id"] not in skipped
                and (not selected_group or batch["processing_group"].casefold() == selected_group.casefold())]
    expected = {identity(record) for batch in selected for record in batch["records"]}
    if (selected and not expected) or len(expected) != sum(batch["record_count"] for batch in selected):
        raise ValueError("Missing or duplicate document versions in manifest.")
    if session and not session.seen.isdisjoint(expected):
        raise ValueError("Duplicate document version across batches.")
    seen = set()
    counts = Counter()
    files = {}
    upload_folder_owners = session.owners if session else {}
    with TemporaryDirectory(prefix=".silver-export-", dir=root) as staging:
        staged = Path(staging)
        for batch in selected:
            project = batch["project"]
            route = batch["processing_group"]
            if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", project)
                    or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", route)):
                raise ValueError("Invalid project or processing group in manifest.")
            run = (root / batch["output_dir"]).resolve()
            if not run.is_relative_to(root.resolve()):
                raise ValueError("Batch path escapes output directory.")
            stamp = datetime.fromisoformat(batch["uploaded_at"].replace("Z", "+00:00"))
            if stamp.utcoffset() is None:
                raise ValueError("Upload time must include a timezone.")
            local_time = stamp.astimezone(UPLOAD_ZONE)
            daytime = local_time.strftime("%Y%m%d-%H%M%S")
            upload_project = project.replace('_', '-')
            if upload_project == "inbox-to-code" or upload_project.startswith("inbox-to-code-"):
                upload_project = re.sub(r"-[0-9a-f]{12}$", "", upload_project)
            tables = grouped_rows(run / "handoff/tables_manifest.jsonl", "asset_id")
            children = grouped_rows(run / "exotic/archive_children.jsonl", "parent_document_id")
            special = grouped_rows(run / "handoff/special_metadata.jsonl", "asset_id")
            batch_expected = {identity(record) for record in batch["records"]}
            if any(count > 1 and document in children
                   for document, count in Counter(doc for doc, _ in batch_expected).items()):
                raise ValueError(f"Archive inventory cannot distinguish versions in {run}")
            for record in map(json.loads, batch_lines(run / "silver_filled.jsonl")):
                record_id = identity(record)
                if record_id in seen:
                    raise ValueError(f"Duplicate version: {record_id}")
                if record_id not in batch_expected:
                    # Tệp nguồn không resolve được (AMBIGUOUS/thiếu tệp): pipeline vẫn
                    # ghi đủ bản ghi vào silver_filled.jsonl để báo lỗi, nhưng lô này
                    # chỉ publish các bản ghi đã khớp. Bỏ qua bản ghi chưa qua xử lý;
                    # bản ghi có nội dung mà không nằm trong manifest là lỗi thật.
                    if record.get("chunks"):
                        raise ValueError(f"Unexpected version with content: {record_id}")
                    continue
                seen.add(record_id)
                for table in tables.pop(record["version_id"], []):
                    if table["document_id"] != record["document_id"]:
                        raise ValueError("Table manifest references a different document.")
                    if table.get("parquet_path"):
                        append_parquet(record, table, run / "handoff/tables")
                    elif table.get("rows") or not table.get("empty"):
                        raise ValueError("Table manifest is missing a Parquet path.")
                    else:
                        append_chunk(record, "Bảng rỗng", json.dumps({
                            "sheet": table.get("sheet_name"), "columns": table["columns"], "row_count": 0,
                        }, ensure_ascii=False), "parquet")
                members = children.pop(record["document_id"], [])
                for child in members:
                    append_chunk(record, "Danh mục tệp trong archive",
                                 json.dumps({k: child[k] for k in ("name", "status", "size") if k in child},
                                            ensure_ascii=False), "archive_inventory")
                for entry in special.pop(record["version_id"], []):
                    kind = entry.get("kind")
                    if kind in {"archive", "svg"} and entry.get("metadata") and not (
                        kind == "archive" and members
                    ):
                        append_chunk(record, f"Thông tin trích xuất: {kind}",
                                     json.dumps(entry["metadata"], ensure_ascii=False),
                                     "special_metadata")
                kind = file_kind(record, route)
                group = f"{kind}_{daytime}"
                group_key = project, group
                number = counts[group_key] // limit + 1
                if session:
                    number += session.numbers[group_key]
                target = Path(project) / group / f"{project}_{group}_chunks{number}_silverfill.jsonl"
                path = staged / target
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[group_key] += 1
                upload_kind = "anh_khong_ocr" if kind == "anh_ko_ocr" else kind
                upload_folder = f"{upload_project}_{upload_kind}"
                owner = upload_folder_owners.setdefault(upload_folder, project)
                if owner != project:
                    raise ValueError(f"Upload folder name collision: {owner} and {project} -> {upload_folder}")
                upload_name = f"{upload_project}_chunk{number}_{local_time:%Y%m%d_%H%M%S}.jsonl"
                files[target] = Path(upload_folder) / upload_name
            if tables or children or special:
                raise ValueError(f"Derived records without a matching version in {run}")
        if seen != expected:
            raise ValueError(f"Output is missing {len(expected - seen)} expected versions.")
        if len(set(files.values())) != len(files):
            raise ValueError("Duplicate paths in the upload directory.")
        staged_ready = staged / "upload_ready"
        staged_ready.mkdir()
        pending = []
        for path in sorted(files):
            upload_path = staged_ready / files[path]
            upload_path.parent.mkdir(parents=True, exist_ok=True)
            _write_upload(staged / path, upload_path)
            for src, dst in ((staged / path, root / path), (upload_path, ready / files[path])):
                if not dst.resolve().is_relative_to(root.resolve()):
                    raise ValueError(f"Export path escapes output directory: {dst}")
                if dst.exists():
                    if session and filecmp.cmp(src, dst, shallow=False):
                        continue
                    raise FileExistsError(f"Conflicting export: {dst}")
                if session or src != upload_path:
                    pending.append((src, dst))
        for src, dst in pending:
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
        if session:
            session.seen.update(seen)
            for key, count in counts.items():
                session.numbers[key] += (count + limit - 1) // limit
            return len(files)
        staged_ready.rename(ready)
    print(f"Upload ready: {len(files)} JSONL files, {len(seen)} records at {ready}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--processing-group")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    export(args.run.resolve(), manifest, args.processing_group)


if __name__ == "__main__":
    main()
