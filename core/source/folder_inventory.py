"""Directory listings only. Never open source files or follow directory links."""

import json
import os
import stat
from pathlib import Path
from tempfile import mkdtemp


def _is_junction(entry):
    if os.name != "nt":
        return False
    return (entry.stat(follow_symlinks=False).st_reparse_tag
            == stat.IO_REPARSE_TAG_MOUNT_POINT)


def export_inventory(source, destination):
    root = Path(source).resolve(strict=True)
    target = Path(destination).resolve(strict=True)
    if not root.is_dir() or not target.is_dir():
        raise ValueError("Nguồn và nơi lưu phải là thư mục.")
    if target.is_relative_to(root):
        raise ValueError("Chọn nơi lưu bên ngoài thư mục nguồn.")

    output = Path(mkdtemp(prefix="inventory-", dir=target)) / "inventory.jsonl"
    temp = output.with_suffix(".partial")
    pending = [root]
    folders = files = errors = 0
    with temp.open("x", encoding="utf-8") as stream:
        while pending:
            folder = pending.pop()
            groups = {}
            children = []
            links = []
            issues = []
            try:
                with os.scandir(folder) as entries:
                    for entry in entries:
                        try:
                            if entry.is_symlink():
                                links.append(entry.name)
                            elif entry.is_dir(follow_symlinks=False):
                                if _is_junction(entry):
                                    links.append(entry.name)
                                else:
                                    children.append(entry.name)
                            elif entry.is_file(follow_symlinks=False):
                                suffix = Path(entry.name).suffix.lower()
                                groups.setdefault(suffix, []).append(entry.name)
                        except OSError as exc:
                            issues.append(f"{entry.name} — {exc}")
            except OSError as exc:
                issues.append(str(exc))
            children.sort(key=str.casefold)
            pending.extend(folder / name for name in reversed(children))
            count = sum(map(len, groups.values()))
            record = {
                "root": str(root),
                "folder": folder.relative_to(root).as_posix(),
                "subfolders": children,
                "file_count": count,
                "files_by_extension": {
                    ext: sorted(names, key=str.casefold) for ext, names in sorted(groups.items())
                },
            }
            if links:
                record["skipped_links"] = sorted(links)
            if issues:
                record["errors"] = issues
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            folders += 1
            files += count
            errors += len(issues)
    temp.rename(output)
    return output, folders, files, errors
