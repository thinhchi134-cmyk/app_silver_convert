"""Thống kê thư mục bằng metadata của hệ thống tệp."""

from os import scandir
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_ISDIR, S_ISREG


def entry_stat(entry):
    info = entry.stat(follow_symlinks=False)
    if getattr(info, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT:
        return None
    return info


def child_directories(root):
    with scandir(root) as entries:
        return sorted(
            ((entry.name, entry.path) for entry in entries
             if entry.is_dir(follow_symlinks=False)
             and (info := entry_stat(entry)) is not None and S_ISDIR(info.st_mode)),
            key=lambda folder: folder[0].casefold(),
        )


def folder_size(root, cancelled):
    pending = [root]
    count = size = errors = 0
    while pending and not cancelled():
        try:
            with scandir(pending.pop()) as entries:
                for entry in entries:
                    if cancelled():
                        break
                    try:
                        info = entry_stat(entry)
                    except OSError:
                        errors += 1
                        continue
                    if info is None:
                        continue
                    if S_ISDIR(info.st_mode):
                        pending.append(entry.path)
                    elif S_ISREG(info.st_mode):
                        count += 1
                        size += info.st_size
        except OSError:
            errors += 1
    return count, size, errors
