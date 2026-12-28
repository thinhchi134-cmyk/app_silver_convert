"""Track incomplete archive members and publish replacement Silver rows."""

import json
from core.processing.unicode_normalizer import normalize_record
from pathlib import Path

from core.converters.archives.archive_summary import ArchiveChunks
from core.converters.archives.container_extract import ARCHIVES
from core.processing.metadata_extractor import source_hash
from core.readers.registry import extract
from core.source.local_client import file_index, resolve_file


REPORT = "zip_partial.jsonl"
PATCH = "zip_patch.jsonl"


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_rows(path, records):
    temp = path.with_suffix(".tmp")
    try:
        with temp.open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                json.dump(record, stream, ensure_ascii=False)
                stream.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def identity(row):
    return row["document_id"], row["version_id"]


def partial_rows(output, base):
    patch = output / PATCH
    replacements = {identity(row): row for row in rows(patch)} if patch.is_file() else {}
    for row in rows(base):
        row = replacements.get(identity(row), row)
        name = row.get("file_name") or row.get("file_path") or ""
        done = (row.get("archive_progress") or {}).get("archives", {}).get("")
        if not done and Path(name).suffix.casefold() in ARCHIVES and row.get("status") == "PARTIAL":
            yield row


def member(chunk):
    return chunk.get("provenance", {}).get("archive_member")


def save_report(output, base):
    def entries():
        for row in partial_rows(output, base):
            files = row.get("archive_progress", {}).get("files")
            yield {
                "document_id": row["document_id"],
                "version_id": row["version_id"],
                "file_path": row.get("file_path") or row.get("file_name"),
                "status": row["status"],
                "files_discovered": len(files) if files is not None else None,
                "files_processed": sum(state != "PENDING" for state in files.values()) if files is not None else None,
                "files_completed": sum(state in ("COMPLETE", "SUMMARIZED") for state in files.values()) if files is not None else None,
                "files_in_jsonl": len({key for chunk in row.get("chunks", []) if (key := member(chunk))}),
                "detail": row.get("detail", ""),
            }
    write_rows(output / REPORT, entries())


def retry(output, base, raw, ocr, *, oda_path=None, archive_temp_dir=None):
    index = file_index(raw)
    patch = output / PATCH
    replacements = {identity(row): row for row in rows(patch)} if patch.is_file() else {}
    for row in partial_rows(output, base):
        path, error = resolve_file(row, raw, *index)
        if error:
            print(f"{row.get('file_path')}: {error}", flush=True)
            continue
        progress = row.get("archive_progress")
        if not progress:
            print(f"{path}: chạy lại job gốc để tạo checkpoint theo file con.", flush=True)
            continue
        if source_hash(path) != progress["sha256"]:
            print(f"{path}: File nén nguồn đã thay đổi. Tạo job mới cho phiên bản này.", flush=True)
            continue
        try:
            new_chunks, _, detail, status, complete = extract(
                path, ocr, oda_path=oda_path, archive_temp_dir=archive_temp_dir,
                archive_progress=progress,
            )
        except (OSError, ValueError) as error:
            print(f"{path}: {error}", flush=True)
            continue
        if status != "SUCCESS":
            status = "PARTIAL"
        updated_members = {member(chunk) for chunk in new_chunks}
        output_chunks = ArchiveChunks()
        for chunk in row.get("chunks", []):
            if member(chunk) not in updated_members:
                output_chunks.add(chunk)
        for chunk in new_chunks:
            output_chunks.add(chunk)
        chunks = output_chunks.render()
        if output_chunks.truncated:
            status, complete = "PARTIAL", False
            detail += " Đã lược nội dung theo giới hạn dung lượng archive."
        row.update(chunks=chunks, status=status, detail=detail, content_complete=complete)
        replacements[identity(row)] = normalize_record(row)
        print(f"{path}: {status}. {detail}", flush=True)
    write_rows(patch, replacements.values())
    save_report(output, base)
