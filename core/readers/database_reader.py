"""Nhận diện database theo chữ ký, chỉ đọc và trích xuất khi có reader an toàn."""

from base64 import b64encode
import json
import os
from .base_reader import chunk
from . import sqlite_reader, text_reader


SQLITE_HEADER = b"SQLite format 3\x00"
ACCESS_SIGNATURES = {
    b"Standard Jet DB": "Microsoft Access Jet (MDB)",
    b"Standard ACE DB": "Microsoft Access ACE (ACCDB)",
}
ESE_SIGNATURE = b"\xef\xcd\xab\x89"

# Berkeley DB metadata-page magic values. The page-size check reduces false positives.
BERKELEY_MAGICS = {
    0x00053162: "Berkeley DB B-tree",
    0x00061561: "Berkeley DB Hash",
    0x00042253: "Berkeley DB Recno",
    0x00040988: "Berkeley DB Queue",
}

LEVELDB_TABLE_MAGIC = bytes.fromhex("57fb808b247547db")
ROCKSDB_TABLE_MAGICS = {
    bytes.fromhex("f7cff485b741e288"): "RocksDB block-based table",
    bytes.fromhex("6495bf6396224282"): "RocksDB plain table",
    bytes.fromhex("73f5c1f0d0896792"): "RocksDB cuckoo table",
}


def _access_format(header):
    if len(header) >= 19 and header[:4] == b"\x00\x01\x00\x00":
        for signature, name in ACCESS_SIGNATURES.items():
            if header[4:19] == signature:
                return name
    return None


def _berkeley_format(header):
    if len(header) < 24:
        return None
    magic_bytes = header[12:16]
    for byteorder in ("little", "big"):
        name = BERKELEY_MAGICS.get(int.from_bytes(magic_bytes, byteorder))
        page_size = int.from_bytes(header[20:24], byteorder)
        if name and 512 <= page_size <= 65536 and page_size & (page_size - 1) == 0:
            return name
    return None


def _directory_family(path):
    """Recognize a LevelDB/RocksDB directory from several mutually supporting files."""
    try:
        names = {entry.name.casefold() for entry in path.parent.iterdir() if entry.is_file()}
    except OSError:
        return None
    has_current = "current" in names
    has_manifest = any(name.startswith("manifest-") for name in names)
    has_tables = any(name.endswith((".ldb", ".sst")) for name in names)
    if has_current and has_manifest and has_tables:
        if any(name.startswith("options-") for name in names):
            return "RocksDB directory"
        return "LevelDB/RocksDB directory"
    return None


def identify(path):
    """Return a recognized format name or None without trusting the filename suffix."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(668)
        if header.startswith(SQLITE_HEADER):
            return "SQLite"
        access = _access_format(header)
        if access:
            return access
        # ESE stores 0x89abcdef at offset four in a full database header.
        if size >= 668 and len(header) >= 8 and header[4:8] == ESE_SIGNATURE:
            return "Microsoft ESE"
        berkeley = _berkeley_format(header)
        if berkeley:
            return berkeley
        if size >= 8:
            stream.seek(-8, os.SEEK_END)
            footer = stream.read(8)
            if footer == LEVELDB_TABLE_MAGIC:
                return "LevelDB table"
            if footer in ROCKSDB_TABLE_MAGICS:
                return ROCKSDB_TABLE_MAGICS[footer]
    return _directory_family(path)


def _metadata_result(path, family, detail):
    size = path.stat().st_size
    content = f"Định dạng: {family}. Tên tệp: {path.name}. Kích thước: {size} byte."
    return [chunk(1, content, f"Database · {family}")], None, detail, "METADATA_ONLY", False


def _odbc_value(value):
    return "{" + str(value).replace("}", "}}") + "}"


def _access_read(path, family):
    try:
        import pyodbc
    except ImportError:
        return _metadata_result(
            path, family,
            "Đã nhận diện Microsoft Access. Muốn trích xuất bảng cần pyodbc và Microsoft Access Database Engine ODBC driver.",
        )

    expected = ("Microsoft Access Driver (*.mdb, *.accdb)", "Microsoft Access Driver (*.mdb)")
    installed = set(pyodbc.drivers())
    driver = next((candidate for candidate in expected if candidate in installed), None)
    if not driver:
        return _metadata_result(
            path, family,
            "Đã nhận diện Microsoft Access nhưng máy chưa có Access ODBC driver. Cài Microsoft Access Database Engine để đọc bảng.",
        )
    connection = None
    chunks = []
    rows_read = 0
    try:
        connection_string = (
            f"DRIVER={_odbc_value(driver)};DBQ={_odbc_value(path.resolve())};READONLY=TRUE;"
        )
        connection = pyodbc.connect(
            connection_string, timeout=5,
        )
        cursor = connection.cursor()
        tables = sorted(
            row.table_name for row in cursor.tables(tableType="TABLE")
            if row.table_name and not row.table_name.casefold().startswith("msys")
        )
        for table in tables:
            columns = [row.column_name for row in cursor.columns(table=table) if row.column_name]
            if not columns:
                continue
            chunks.append(chunk(len(chunks) + 1, f"Bảng {table}. Cột: {', '.join(columns)}.", f"Access · {table}"))
            quoted_table = "[" + table.replace("]", "]]" ) + "]"
            quoted_columns = ", ".join("[" + name.replace("]", "]]" ) + "]" for name in columns)
            cursor.execute(f"SELECT {quoted_columns} FROM {quoted_table}")
            while True:
                batch = cursor.fetchmany(500)
                if not batch:
                    break
                for row in batch:
                    value = json.dumps(
                        dict(zip(columns, row)), ensure_ascii=False,
                        default=lambda item: {"base64": b64encode(item).decode("ascii")}
                        if isinstance(item, bytes) else str(item),
                    )
                    chunks.append(chunk(len(chunks) + 1, value, f"Access · {table}"))
                    rows_read += 1
    except Exception as error:
        detail = f"Đã nhận diện {family}, nhưng ODBC không đọc được dữ liệu: {type(error).__name__}: {error}"
        if chunks:
            return chunks, None, detail, "PARTIAL", False
        return _metadata_result(path, family, detail)
    finally:
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass

    if not chunks:
        return _metadata_result(path, family, "Đã kết nối Access nhưng không tìm thấy bảng dữ liệu người dùng.")
    return chunks, None, f"{family}: đã đọc {rows_read} dòng từ {len(tables)} bảng.", "PARTIAL", False


def _looks_like_text(path):
    with path.open("rb") as stream:
        sample = stream.read(8192)
    if not sample:
        return True
    if sample.startswith((b"\xff\xfe", b"\xfe\xff", b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        return True
    if b"\x00" in sample:
        return False
    printable = sum(byte in (9, 10, 12, 13) or 32 <= byte <= 126 or byte >= 160 for byte in sample)
    return printable / len(sample) >= 0.90


def read(path, ext, ocr):
    family = identify(path)
    if family == "SQLite":
        return sqlite_reader.read(path, ext, ocr)
    if family and family.startswith("Microsoft Access"):
        return _access_read(path, family)
    if family == "Microsoft ESE":
        from . import ese_reader
        return ese_reader.read(path, ext, ocr)
    if family and family.startswith("Berkeley DB"):
        from . import berkeley_reader
        return berkeley_reader.read(path, ext, ocr)
    if ext in {".leveldb", ".rocksdb"}:
        from . import keyvalue_reader
        return keyvalue_reader.read(path, ext, ocr)
    if family and (family.startswith("LevelDB") or family.startswith("RocksDB")):
        from . import keyvalue_reader
        if ext in {".ldb", ".sst"} and keyvalue_reader.directory_family(path):
            return _metadata_result(
                path, family,
                "Đây là tệp thành phần của kho LevelDB/RocksDB. Nội dung kho được đọc một lần từ bản ghi CURRENT để tránh nhân bản dữ liệu.",
            )
        from . import keyvalue_reader
        return keyvalue_reader.read(path, ext, ocr)
    if ext in {".edb", ".fdb", ".sdb"}:
        # .EDB is also an ETABS model; retain its existing ETABS-specific path if not ESE.
        if ext == ".edb":
            from . import etabs_reader
            return etabs_reader.read(path, ext, ocr)
        return _metadata_result(
            path, f"tệp {ext}",
            f"Chưa nhận diện được database {ext} theo chữ ký đã biết. Cần xác định phần mềm tạo tệp trước khi chọn reader.",
        )
    if _looks_like_text(path):
        return text_reader.read_code(path, ext, ocr)

    with path.open("rb") as stream:
        header = stream.read(16).hex(" ")
    return [], None, (
        f"Tệp mang đuôi {ext or '(không đuôi)'} nhưng không khớp chữ ký database đã biết; "
        f"header 16 byte: {header or '(rỗng)'}. Có thể là định dạng riêng hoặc không phải database."
    ), "UNSUPPORTED", False
