"""Read Berkeley DB B-tree/Hash/Recno/Queue records without write access."""

from .base_reader import chunk
from .database_values import json_record, positive_env


def read(path, ext=None, ocr=None):
    try:
        try:
            from berkeleydb import db as bdb
        except ImportError:
            from bsddb3 import db as bdb
    except ImportError:
        content = f"Berkeley DB. Tên tệp: {path.name}. Kích thước: {path.stat().st_size} byte."
        return [chunk(1, content, "Berkeley DB")], None, "Đã nhận diện Berkeley DB, nhưng thiếu package Python berkeleydb (hoặc bsddb3).", "METADATA_ONLY", False

    maximum = positive_env("SILVER_BERKELEY_MAX_RECORDS", 20000)
    handle = bdb.DB()
    cursor = None
    rows = []
    error_text = None
    try:
        handle.open(str(path), None, bdb.DB_UNKNOWN, bdb.DB_RDONLY)
        db_type = handle.get_type() if hasattr(handle, "get_type") else "unknown"
        cursor = handle.cursor()
        item = cursor.first()
        while item:
            key, value = item
            rows.append((key, value))
            if len(rows) >= maximum:
                break
            item = cursor.next()
    except Exception as error:
        error_text = f"{type(error).__name__}: {error}"
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass
        try:
            handle.close()
        except Exception:
            pass

    if not rows:
        content = f"Berkeley DB. Tên tệp: {path.name}. Kích thước: {path.stat().st_size} byte."
        detail = "Không đọc được bản ghi Berkeley DB. " + (error_text or "Cơ sở dữ liệu rỗng hoặc không tương thích.")
        return [chunk(1, content, "Berkeley DB")], None, detail, "METADATA_ONLY", False
    chunks = [chunk(i + 1, json_record({"key": key, "value": value}), "Berkeley DB") for i, (key, value) in enumerate(rows)]
    detail = f"Berkeley DB: đã trích xuất {len(rows)} cặp khóa/giá trị; kiểu truy cập {db_type}."
    if len(rows) >= maximum:
        detail += f" Đã chạm SILVER_BERKELEY_MAX_RECORDS={maximum}."
    if error_text:
        detail += " Lỗi: " + error_text
    partial = bool(error_text) or len(rows) >= maximum
    return chunks, None, detail, "PARTIAL" if partial else "SUCCESS", not partial
