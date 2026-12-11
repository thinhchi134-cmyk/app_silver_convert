"""Read LevelDB/RocksDB directories via a safe temporary snapshot or read-only API."""

from pathlib import Path
import os
import shutil
from tempfile import TemporaryDirectory

from .base_reader import chunk
from .database_values import json_record, positive_env


def directory_family(path):
    try:
        names = {entry.name.casefold() for entry in path.parent.iterdir() if entry.is_file()}
    except OSError:
        return None
    if "current" not in names or not any(name.startswith("manifest-") for name in names):
        return None
    if not any(name.endswith((".ldb", ".sst")) for name in names):
        return None
    return "RocksDB" if any(name.startswith("options-") for name in names) else "LevelDB"


def _meta(path, family, message):
    return [chunk(1, f"Định dạng: {family}. Thư mục: {path.parent.name}. Tệp chỉ mục: {path.name}.", family)], None, message, "METADATA_ONLY", False


def _copy_database(source, target, byte_limit):
    total = 0
    for root, _dirs, files in os.walk(source):
        _dirs[:] = [name for name in _dirs if not (Path(root) / name).is_symlink()]
        for name in files:
            file_path = Path(root) / name
            if file_path.is_symlink():
                continue
            total += file_path.stat().st_size
            if total > byte_limit:
                raise ValueError(f"database snapshot exceeds {byte_limit} bytes")
    shutil.copytree(
        source, target, dirs_exist_ok=True, symlinks=True,
        ignore=lambda directory, names: [name for name in names if (Path(directory) / name).is_symlink()],
    )
    return total


def _leveldb_read(directory, max_records):
    import plyvel
    with plyvel.DB(str(directory), create_if_missing=False) as database:
        rows = []
        iterator = database.iterator()
        try:
            for key, value in iterator:
                rows.append((key, value))
                if len(rows) >= max_records:
                    break
        finally:
            iterator.close()
    return rows


def _rocksdb_read(directory, max_records):
    from rocksdict import AccessType, Rdict
    database = Rdict(str(directory), access_type=AccessType.read_only())
    rows = []
    try:
        for key, value in database.items():
            rows.append((key, value))
            if len(rows) >= max_records:
                break
    finally:
        database.close()
    return rows


def read(path, ext=None, ocr=None):
    family = directory_family(path)
    if not family:
        return _meta(path, "LevelDB/RocksDB", "Không nhận ra cấu trúc thư mục CURRENT + MANIFEST + SST/ LDB.")
    maximum = positive_env("SILVER_KEYVALUE_MAX_RECORDS", 20000)
    chunks = []
    error_text = None
    copied_bytes = None

    if family == "RocksDB":
        try:
            rows = _rocksdb_read(path.parent, maximum)
        except ImportError:
            return _meta(path, family, "Thiếu package rocksdict. Reader chỉ mở RocksDB bằng chế độ read-only.")
        except Exception as error:
            rows = []
            error_text = f"{type(error).__name__}: {error}"
    else:
        # Try the already-supported read-only RocksDB binding first. It can
        # open many LevelDB-compatible stores without requiring native
        # LevelDB headers or compiling plyvel on Windows.
        try:
            rows = _rocksdb_read(path.parent, maximum)
            error_text = None
        except Exception as error:
            rows = []
            error_text = f"rocksdict: {type(error).__name__}: {error}"

        # Keep plyvel as an optional fallback for LevelDB stores that
        # rocksdict cannot open. Work on a bounded temporary copy so a read
        # never modifies the source database.
        if not rows:
            try:
                import plyvel
            except ImportError:
                plyvel = None
            if plyvel is not None:
                snapshot_limit = positive_env("SILVER_LEVELDB_SNAPSHOT_LIMIT_BYTES", 2 * 1024 * 1024 * 1024)
                temp_root = os.environ.get("SILVER_DB_TEMP")
                try:
                    with TemporaryDirectory(prefix="silver-leveldb-", dir=temp_root) as temporary:
                        snapshot = Path(temporary) / "database"
                        copied_bytes = _copy_database(path.parent, snapshot, snapshot_limit)
                        rows = _leveldb_read(snapshot, maximum)
                except Exception as error:
                    error_text += f" | plyvel: {type(error).__name__}: {error}"
            elif error_text:
                error_text += " | plyvel chưa cài (tùy chọn dự phòng)."
            else:
                error_text = "Không đọc được bằng rocksdict; plyvel chưa cài (tùy chọn dự phòng)."

    if not rows:
        detail = f"Đã nhận diện thư mục {family} nhưng chưa đọc được cặp khóa/giá trị."
        if error_text:
            detail += " " + error_text
        return _meta(path, family, detail)
    chunks = [chunk(i + 1, json_record({"key": key, "value": value}), f"{family} · key/value") for i, (key, value) in enumerate(rows)]
    detail = f"{family}: đã trích xuất {len(rows)} cặp khóa/giá trị."
    if copied_bytes is not None:
        detail += f" Đã đọc từ bản sao tạm ({copied_bytes} byte)."
    if len(rows) >= maximum:
        detail += f" Đã chạm giới hạn SILVER_KEYVALUE_MAX_RECORDS={maximum}."
    if error_text:
        detail += " Lỗi đọc: " + error_text
    partial = bool(error_text) or len(rows) >= maximum
    return chunks, None, detail, "PARTIAL" if partial else "SUCCESS", not partial
