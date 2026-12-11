"""Tạo đầu vào Silver cục bộ từ thư mục đã chọn."""

import json
import os
from pathlib import Path
import stat
from uuid import NAMESPACE_URL, uuid5

from core.source.exclusions import excluded_path


def raise_scan_error(error):
    raise error


def scan_folder(root, project, destination, *, limit=None):
    count = 0
    with destination.open("w", encoding="utf-8", newline="\n") as stream:
        if excluded_path(str(root), directory=True):
            return
        for directory, folders, files in os.walk(root, onerror=raise_scan_error):
            folders[:] = sorted(
                name for name in folders
                if not excluded_path(name, directory=True)
                and not (Path(directory) / name).is_symlink()
                and not (
                    getattr((Path(directory) / name).lstat(), "st_file_attributes", 0)
                    & stat.FILE_ATTRIBUTE_REPARSE_POINT
                )
            )
            for name in sorted(files):
                if excluded_path(name):
                    continue
                path = Path(directory) / name
                if path.is_symlink() or not path.is_file():
                    continue
                info = path.stat()
                document = uuid5(NAMESPACE_URL, path.as_uri().casefold())
                version = uuid5(document, f"{info.st_size}:{info.st_mtime_ns}")
                record = {
                    "document_id": str(document), "version_id": str(version),
                    "project_code": project, "file_name": name, "file_path": str(path),
                    "chunks": [],
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                if count == limit:
                    return
