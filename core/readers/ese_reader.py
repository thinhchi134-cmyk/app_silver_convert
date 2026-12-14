"""Extract tables and records from Microsoft ESE databases using optional pyesedb."""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from .base_reader import chunk
from .database_values import positive_env, value_for_json


def _metadata(path, detail):
    return [chunk(1, f"Định dạng: Microsoft ESE. Tên tệp: {path.name}. Kích thước: {path.stat().st_size} byte.", "ESE database")], None, detail, "METADATA_ONLY", False


def _column_names(record, count):
    names = []
    for index in range(count):
        try:
            name = record.get_column_name(index)
        except Exception:
            name = None
        names.append(str(name or f"column_{index + 1}"))
    return names


def _record_value(record, index):
    try:
        data = record.get_value_data(index)
        if data is None:
            return None
        try:
            text = record.get_value_data_as_string(index)
            if text is not None:
                return value_for_json(text)
        except Exception:
            pass
        try:
            number = record.get_value_data_as_integer(index)
            if number is not None:
                return number
        except Exception:
            pass
        return value_for_json(data)
    except Exception as error:
        return {"read_error": f"{type(error).__name__}: {error}"}


def _table_by_index(database, index):
    getter = getattr(database, "get_table_by_index", None)
    if getter is not None:
        return getter(index)
    getter = getattr(database, "get_table", None)
    if getter is not None:
        return getter(index)
    return database.tables[index]


def _read_with_esedbexport(path, executable, max_records):
    chunks = []
    records = tables = 0
    with TemporaryDirectory(prefix="silver-esedb-") as temporary:
        target = Path(temporary) / "tables"
        source_copy = Path(temporary) / "input" / path.name
        source_copy.parent.mkdir()
        shutil.copyfile(path, source_copy)
        timeout = positive_env("SILVER_ESE_TIMEOUT_SECONDS", 900)
        completed = subprocess.run(
            [executable, "-m", "tables", "-t", str(target), str(source_copy)],
            capture_output=True, text=True, errors="replace", timeout=timeout, check=False,
        )
        export_dir = Path(f"{target}.export")
        files = sorted(export_dir.rglob("*.csv")) if export_dir.exists() else []
        if completed.returncode != 0 and not files:
            message = (completed.stderr or completed.stdout or "esedbexport failed").strip()
            return [], f"esedbexport exit {completed.returncode}: {message[:1200]}"
        for csv_path in files:
            tables += 1
            table_name = csv_path.stem
            chunks.append(chunk(len(chunks) + 1, f"Bảng ESE đã xuất: {table_name}.", f"ESE · {table_name}"))
            try:
                with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
                    for row in csv.DictReader(stream):
                        if records >= max_records:
                            break
                        safe_row = {str(key): value_for_json(value) for key, value in row.items() if key is not None}
                        chunks.append(chunk(len(chunks) + 1, json.dumps(safe_row, ensure_ascii=False, separators=(",", ":")), f"ESE · {table_name}"))
                        records += 1
            except Exception as error:
                chunks.append(chunk(len(chunks) + 1, f"Không đọc được CSV bảng {table_name}: {type(error).__name__}: {error}", f"ESE · {table_name}"))
            if records >= max_records:
                break
        if not chunks:
            message = (completed.stderr or completed.stdout or "esedbexport produced no CSV tables").strip()
            return [], message[:1200]
        note = f"esedbexport đã xuất {records} dòng từ {tables} bảng."
        if completed.returncode != 0:
            note += f" Lệnh trả mã {completed.returncode}: {(completed.stderr or '').strip()[:800]}"
        if records >= max_records:
            note += f" Đã chạm giới hạn SILVER_ESE_MAX_RECORDS={max_records}."
        return chunks, note


def read(path, ext=None, ocr=None):
    try:
        import pyesedb
    except ImportError:
        executable = os.environ.get("SILVER_ESEDBEXPORT") or shutil.which("esedbexport")
        if not executable:
            return _metadata(path, "Đã nhận diện ESE, nhưng chưa có pyesedb hoặc esedbexport. Cài binding libesedb hoặc thêm esedbexport vào PATH để trích xuất bảng.")
        maximum = positive_env("SILVER_ESE_MAX_RECORDS", 20000)
        try:
            chunks, detail = _read_with_esedbexport(path, executable, maximum)
        except subprocess.TimeoutExpired:
            return _metadata(path, "esedbexport vượt quá SILVER_ESE_TIMEOUT_SECONDS. Tệp được giữ nguyên, chưa trích xuất dữ liệu.")
        except Exception as error:
            return _metadata(path, f"Không chạy được esedbexport: {type(error).__name__}: {error}")
        if not chunks:
            return _metadata(path, f"ESE nhận diện được nhưng chưa xuất được bảng. {detail}")
        partial = "Đã chạm giới hạn" in detail or "trả mã" in detail
        return chunks, None, detail, "PARTIAL" if partial else "SUCCESS", not partial

    max_records = positive_env("SILVER_ESE_MAX_RECORDS", 20000)
    max_tables = positive_env("SILVER_ESE_MAX_TABLES", 500)
    database = pyesedb.file()
    chunks = []
    tables_read = records_read = 0
    issues = []
    stopped_by_limit = False
    try:
        database.open(str(path))
        table_count = database.get_number_of_tables()
        for table_index in range(min(table_count, max_tables)):
            try:
                table = _table_by_index(database, table_index)
                table_name = str(table.get_name() or f"table_{table_index + 1}")
                record_count = table.get_number_of_records()
                if record_count:
                    sample = table.get_record(0)
                    column_count = sample.get_number_of_values()
                    columns = _column_names(sample, column_count)
                else:
                    columns = []
                chunks.append(chunk(
                    len(chunks) + 1,
                    f"Bảng {table_name}. Số bản ghi theo ESE: {record_count}. Cột: {', '.join(columns) or '(không có metadata cột)'}.",
                    f"ESE · {table_name}",
                ))
                tables_read += 1
                for record_index in range(record_count):
                    if records_read >= max_records:
                        stopped_by_limit = True
                        break
                    try:
                        record = table.get_record(record_index)
                        count = record.get_number_of_values()
                        fields = _column_names(record, count)
                        row = {fields[i]: _record_value(record, i) for i in range(count)}
                        failed_fields = [name for name, value in row.items() if isinstance(value, dict) and "read_error" in value]
                        if failed_fields:
                            issues.append(f"{table_name} record {record_index}: failed fields {', '.join(failed_fields[:8])}")
                        chunks.append(chunk(len(chunks) + 1, json.dumps(row, ensure_ascii=False, separators=(",", ":")), f"ESE · {table_name}"))
                        records_read += 1
                    except Exception as error:
                        issues.append(f"{table_name} record {record_index}: {type(error).__name__}: {error}")
                if stopped_by_limit:
                    break
            except Exception as error:
                issues.append(f"Table {table_index}: {type(error).__name__}: {error}")
        if table_count > max_tables:
            stopped_by_limit = True
    except Exception as error:
        issues.append(f"ESE open/read: {type(error).__name__}: {error}")
    finally:
        try:
            database.close()
        except Exception:
            pass

    if not chunks:
        return _metadata(path, "ESE đã nhận diện nhưng không trích xuất được bảng. " + (issues[0] if issues else "Không có bảng đọc được."))
    detail = f"ESE: đã đọc {records_read} bản ghi từ {tables_read}/{table_count if 'table_count' in locals() else 0} bảng."
    if stopped_by_limit:
        detail += f" Đã chạm giới hạn SILVER_ESE_MAX_RECORDS={max_records} hoặc SILVER_ESE_MAX_TABLES={max_tables}."
    if issues:
        detail += " Lỗi đọc: " + " | ".join(issues[:10])[:1500]
    status = "PARTIAL" if issues or stopped_by_limit else "SUCCESS"
    return chunks, None, detail, status, status == "SUCCESS"
