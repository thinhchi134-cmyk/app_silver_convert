"""Hồ sơ job và các bản tổng hợp có thể tạo lại từ lô đã hoàn tất."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from uuid import uuid4
from core.processing.image_outputs import batch_folders, batch_lines


ERROR_STATES = {"FAILED", "MISSING", "AMBIGUOUS", "HASH_MISMATCH", "UNSUPPORTED"}

# Sửa dòng này để đổi thư mục tạm mặc định của job, gồm cả giải nén ZIP.
DEFAULT_JOB_TEMP_DIR = Path(__file__).resolve().parents[2] / "data" / "temp"

# đặt tên thư mục đầu ra dựa trên thời gian bắt đầu, sử dụng múi giờ UTC+7.
def output_folder_name(started):
    local = started.astimezone(timezone(timedelta(hours=7)))
    return f"silver-batches-{local:%Y%m%d-%H%M%S}"

# tạo môi trường tạm thời cho job, đặt các biến môi trường TMPDIR, TEMP, TMP và PADDLE_PDX_CACHE_HOME. Khi thoát khỏi ngữ cảnh, khôi phục các biến môi trường trước đó.
@contextmanager
def job_environment(scratch, cache, *, cad_images=None, raw_root=None, ifc_elements=None,
                    cad_unicode_debug=None):
    values = {"TMPDIR": scratch, "TEMP": scratch, "TMP": scratch}
    values["SILVER_FONT_CACHE"] = str(cache / "fonts")
    values["PADDLE_PDX_CACHE_HOME"] = os.environ.get("PADDLE_PDX_CACHE_HOME") or str(cache / "paddlex")
    if cad_images is not None:
        values.update(SILVER_CAD_IMAGES=str(cad_images), SILVER_CAD_SOURCE=str(raw_root))
    if ifc_elements is not None:
        values.update(SILVER_IFC_ELEMENTS=str(ifc_elements), SILVER_IFC_SOURCE=str(raw_root))
    if cad_unicode_debug is not None:
        values["SILVER_CAD_UNICODE_DEBUG_DIR"] = str(cad_unicode_debug)
    previous = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

# lưu thông tin JSON vào file, ghi vào file tạm thời trước và sau đó đổi tên sang file đích để tránh ghi đè không hoàn chỉnh.
def save_json(path, info):
    # Keep the old checkpoint intact even if a Windows sync client holds it open.
    temp = path.with_name(f".{path.stem}-{uuid4().hex}.tmp")
    data = json.dumps(info, ensure_ascii=False, indent=2)
    temp.write_text(data, encoding="utf-8")
    for attempt in range(10):
        try:
            temp.replace(path)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 9:
                raise
            time.sleep(min(0.05 * 2**attempt, 1.0))
#chạy một lệnh con với các đối số args, ghi đầu ra vào log và in ra màn hình. Nếu lệnh trả về mã lỗi khác 0, ném ngoại lệ CalledProcessError.
def run_command(args, log, *, cwd=None):
    root = str(Path(__file__).resolve().parents[2])
    with subprocess.Popen(
        args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
             "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))},
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.startswith("SILVER_PROGRESS "):
                continue
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, args)

def save_batch_errors(folder):
    report = folder / "errors.jsonl"
    temp = report.with_suffix(".tmp")
    with (folder / "silver_filled.jsonl").open(encoding="utf-8-sig") as source, temp.open("w", encoding="utf-8") as dest:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") in ERROR_STATES:
                error = {key: row.get(key) for key in ("document_id", "version_id", "file_path", "status", "detail")}
                dest.write(json.dumps(error, ensure_ascii=False) + "\n")
    publish_errors(temp, report)


def publish_errors(temp, report):
    if temp.stat().st_size:
        temp.replace(report)
    else:
        temp.unlink()
        report.unlink(missing_ok=True)


def summarize_errors(output, jobs, completed, *, stopped_batch=None, stopped_batches=()):
    report = output / "errors.jsonl"
    temp = report.with_suffix(".tmp")
    with temp.open("wb") as dest:
        for batch, _, folder in jobs:
            if batch["batch_id"] in completed:
                for part in batch_folders(folder):
                    source = part / "errors.jsonl"
                    if source.is_file():
                        with source.open("rb") as stream:
                            shutil.copyfileobj(stream, dest)
        entries = ([stopped_batch] if stopped_batch else []) + list(stopped_batches)
        for entry in entries:
            dest.write((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))
    publish_errors(temp, report)


def summarize(output, jobs, completed, partial=None):
    result = output / "output.jsonl"
    result_temp = result.with_suffix(".tmp")
    with result_temp.open("w", encoding="utf-8") as all_rows:
        for batch, _, folder in jobs:
            if batch["batch_id"] not in completed:
                continue
            for line in batch_lines(folder / "silver_filled.jsonl"):
                all_rows.write(line.rstrip("\r\n") + "\n")
        if partial:
            with partial.open(encoding="utf-8") as stream:
                shutil.copyfileobj(stream, all_rows)
    result_temp.replace(result)

# lưu trữ các bản ghi từ một lô đã hoàn tất vào thư mục "interrupted" trong thư mục đầu ra, sử dụng tên tệp ngẫu nhiên để tránh xung đột.
def retain_partial(output, directory):
    partial = output / "interrupted"
    partial.mkdir(exist_ok=True)
    directory.rename(partial / uuid4().hex)

# ghi lại một sự kiện với dấu thời gian UTC, in ra màn hình và ghi vào log.
def log_event(log, message):
    line = f"{datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')} {message}"
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()
