"""Đọc cấu trúc và toàn bộ hàng của các bảng SQLite thông thường."""

from base64 import b64encode
from contextlib import closing
import json
import sqlite3

from .base_reader import chunk

# đọc tệp SQLite, trích xuất tên các bảng thường, cột và toàn bộ hàng dữ liệu.
def identifier(value):
    return '"' + value.replace('"', '""') + '"'

# encodes các giá trị nhị phân thành Base64 để lưu trữ trong JSON. Nếu giá trị không phải là bytes, ném ra TypeError.
def encode_blob(value):
    if isinstance(value, bytes):
        return {"base64": b64encode(value).decode("ascii")}
    raise TypeError(f"Kiểu SQLite không hỗ trợ: {type(value).__name__}")

# đọc tệp SQLite, trích xuất tên các bảng thường, cột và toàn bộ hàng dữ liệu. 
#Trả về danh sách các cụm văn bản, metadata (None), thông tin chi tiết về số lượng hàng và bảng, trạng thái xử lý và cờ chỉ ra xem có dữ liệu hay không.
def read(path, ext, ocr):
    with path.open("rb") as stream:
        if stream.read(16) != b"SQLite format 3\0":
            return [], None, "Tệp DB không có chữ ký SQLite. Cần xác định phần mềm nguồn để đọc.", "UNSUPPORTED", False

    chunks = []
    row_count = 0
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.text_factory = lambda value: value.decode("utf-8", errors="replace")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("BEGIN")
        tables = sorted(
            row[1] for row in db.execute("PRAGMA main.table_list")
            if row[2] == "table" and not row[1].startswith("sqlite_")
        )
        for table in tables:
            columns = db.execute(
                "SELECT name, type FROM pragma_table_xinfo(?, 'main') WHERE hidden != 1 ORDER BY cid",
                (table,),
            ).fetchall()
            if not columns:
                continue
            schema = ", ".join(f"{name} ({kind})" if kind else name for name, kind in columns)
            chunks.append(chunk(len(chunks) + 1, f"Bảng {table}. Cột: {schema}.", f"SQLite · {table}"))
            fields = [identifier(name) for name, _ in columns]
            names = [name for name, _ in columns]
            for row in db.execute(f"SELECT {', '.join(fields)} FROM main.{identifier(table)}"):
                content = json.dumps(dict(zip(names, row)), ensure_ascii=False, default=encode_blob)
                chunks.append(chunk(len(chunks) + 1, content, f"SQLite · {table}"))
                row_count += 1
    detail = (
        f"SQLite: đã trích xuất {row_count} hàng từ {len(tables)} bảng thường. "
        "Giá trị nhị phân được mã hóa Base64."
    )
    return chunks, None, detail, "PARTIAL" if chunks else "METADATA_ONLY", False
