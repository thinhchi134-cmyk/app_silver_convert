"""Publish Silver templates without invoking readers or resolving raw files."""

import json
from pathlib import Path, PureWindowsPath
import subprocess
import shutil
from tempfile import TemporaryDirectory, mkdtemp
from uuid import NAMESPACE_URL, uuid4, uuid5

from core.export.folder_exporter import export
from core.export.jsonl_exporter import read_rows
from core.source.folder_scanner import scan_folder
from core.processing.pause import PAUSED_EXIT_CODE
from core.processing.record_progress import emit_record
from core.source.local_client import file_index
from core.source.exclusions import excluded_record
from core.processing.filename_normalizer import clean_filename


def filter_pending_template(source, root, destination):
    """Match the whole local relative path, even under a different server root."""
    _, index = file_index(root)
    selected = {}
    ambiguous = set()
    total = 0
    for row in read_rows(source):
        total += 1
        if excluded_record(row):
            continue
        path = PureWindowsPath(row.get("source_path") or row.get("file_path") or "")
        if not path.name or ".." in path.parts:
            continue
        parts = path.parts[1:] if path.anchor else path.parts
        if path.is_absolute() and path.is_relative_to(root):
            parts = path.relative_to(root).parts
            offsets = (0,)
        else:
            offsets = range(len(parts)) if path.is_absolute() else (0,)
        for offset in offsets:
            key = "/".join(parts[offset:]).casefold()
            matches = index.get(key) or index.get(clean_filename(key))
            if not matches or len(matches) != 1:
                continue
            local = matches[0]
            if local in selected and selected[local] != row:
                ambiguous.add(local)
            else:
                selected[local] = row
            break
    for local in ambiguous:
        selected.pop(local)
    if not selected:
        raise ValueError("Không có đường dẫn duy nhất khớp giữa template và thư mục nguồn.")
    with destination.open("w", encoding="utf-8") as stream:
        for row in selected.values():
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return f"Khớp {len(selected)}/{total} dòng template với nguồn. Bỏ qua {len(ambiguous)} tệp có nhiều bản ghi khác nhau."


def write_pending_batch(template, directory, pause_file, reuse, raw, scan_root):
    directory.mkdir(parents=True, exist_ok=True)
    base = directory / "silver_base.jsonl"
    filled = directory / "silver_filled.jsonl"
    saved = {}
    if reuse and (reuse / base.name).is_file():
        saved = {(r["document_id"], r["version_id"]): r for r in read_rows(reuse / base.name)}
    defaults = {}
    if scan_root:
        scan = uuid5(NAMESPACE_URL, str(scan_root))
        defaults = dict(source_id=str(uuid5(NAMESPACE_URL, raw.as_uri().casefold())),
                        scan_id=str(scan), processing_batch_id=str(uuid5(scan, str(template))))
    with base.open("w", encoding="utf-8") as stream:
        for row in read_rows(template):
            key = row["document_id"], row["version_id"]
            if scan_root:
                defaults["observation_id"] = str(uuid5(scan, str(key)))
            record = saved.get(key) or pending_record(row, defaults)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            emit_record("record_written", record, path=base)
            if pause_file and pause_file.is_file():
                raise subprocess.CalledProcessError(PAUSED_EXIT_CODE, "pending")
    shutil.copyfile(base, filled)


def pending_record(row, defaults):
    record = {**defaults, **row}
    record.setdefault("schema_version", "1.0")
    record.setdefault("file_name", PureWindowsPath(row["file_path"]).name)
    record.setdefault("title", record["file_name"])
    record.setdefault("content_hash", None)
    record.update(
        processed_file_path=None,
        processing=dict.fromkeys(("parser_name", "parser_version", "config_hash"), "FILL_IN"),
        status="PENDING", content_complete=False, page_count=None,
        chunks=[], proposed_label_codes=[], detail="",
    )
    record.pop("description", None)
    return record


def export_pending(source, destination, template="", project=""):
    root = Path(source).resolve(strict=not template)
    target = Path(destination).resolve()
    if target.is_relative_to(root):
        raise ValueError("Chọn nơi lưu bên ngoài thư mục nguồn.")
    target.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parents[2] / "pipeline/split_silver_template.mjs"
    # Keep split files outside the sync folder. A transient Windows lock
    # during cleanup must not turn a completed export into a failed job.
    with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        defaults = {}
        if template and root.is_dir():
            incoming = work / "matched.jsonl"
            filter_pending_template(Path(template), root, incoming)
        elif template:
            incoming = Path(template)
        else:
            incoming = work / "scan.jsonl"
            scan_folder(root, project or None, incoming)
            defaults = {"source_id": str(uuid5(NAMESPACE_URL, root.as_uri().casefold())),
                        "scan_id": str(uuid4()), "processing_batch_id": str(uuid4())}
        pending = work / "pending.jsonl"
        with pending.open("x", encoding="utf-8") as stream:
            for row in read_rows(incoming):
                if defaults:
                    defaults["observation_id"] = str(uuid4())
                    if not project:
                        row.pop("project_code", None)
                stream.write(json.dumps(pending_record(row, defaults), ensure_ascii=False) + "\n")
        split = work / "split"
        result = subprocess.run(
            ["node", script, pending, split, "5000", "-", "", root],
            capture_output=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            raise ValueError(result.stderr[:800])
        manifest = json.loads((split / "manifest.json").read_text(encoding="utf-8"))
        export(work, manifest, pending_templates=split)
        ready = Path(mkdtemp(prefix="inventory-", dir=target)) / "upload_ready"
        shutil.move(str(work / "upload_ready"), str(ready))
        shutil.move(str(work / "tong-hop.jsonl"), str(ready.parent / "tong-hop.jsonl"))
    return ready, manifest["unique_records"], manifest["duplicate_records_skipped"]
