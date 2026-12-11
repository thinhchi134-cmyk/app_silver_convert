"""Bỏ tệp giấy phép, tệp khóa CAD và nội dung thư mục crack khỏi dữ liệu Silver."""

from pathlib import PureWindowsPath


def excluded_path(value, *, directory=False):
    if not isinstance(value, str) or not value.strip():
        return False
    path = PureWindowsPath(value)
    folders = path.parts if directory else path.parts[:-1]
    return any(part.rstrip(" .").casefold() == "crack" for part in folders) or (
        not directory and (
            path.name.rstrip(" .").casefold() in {"lservrc", "lservc", "thumbs.db"}
            or path.suffix.casefold() in {".dwl", ".dwl2"}
        )
    )


def excluded_record(record):
    return any(excluded_path(record.get(key)) for key in ("file_path", "source_path", "file_name"))
