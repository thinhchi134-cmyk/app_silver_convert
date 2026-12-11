"""Thống kê đuôi tệp trong một thư mục local hoặc SMB."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import os
from pathlib import Path
import re
import stat
import sys

from core.source.exclusions import excluded_path


def iter_files(root, errors):
    if excluded_path(str(root), directory=True):
        return
    for directory, folders, files in os.walk(root, onerror=errors.append):
        retained = []
        for name in folders:
            if excluded_path(name, directory=True):
                continue
            try:
                info = (Path(directory) / name).lstat()
            except OSError as error:
                errors.append(error)
                continue
            if not stat.S_ISLNK(info.st_mode) and not (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            ):
                retained.append(name)
        folders[:] = retained
        for name in files:
            if not excluded_path(name):
                yield Path(directory) / name


def write_inventory(root, output, *, numeric_output=None, no_extension_output=None,
                    unsupported_output=None):
    root = root.resolve(strict=True)
    output = output.resolve()
    if not root.is_dir():
        raise ValueError("Nguồn phải là một thư mục.")
    details = {
        "numeric": numeric_output.resolve() if numeric_output else None,
        "missing": no_extension_output.resolve() if no_extension_output else None,
    }
    unsupported = unsupported_output.resolve() if unsupported_output else None
    reports = [output, *(path for path in details.values() if path is not None)]
    if unsupported is not None:
        reports.append(unsupported)
    if len(set(reports)) != len(reports):
        raise ValueError("Mỗi báo cáo cần một đường dẫn đầu ra riêng.")
    for path in reports:
        if path.is_relative_to(root):
            raise ValueError("Đặt báo cáo CSV bên ngoài thư mục đang quét.")
        if path.exists():
            raise ValueError(f"Báo cáo đã tồn tại. Hãy chọn tên mới: {path}")
        if not path.parent.is_dir():
            raise ValueError(f"Thư mục lưu báo cáo chưa tồn tại: {path.parent}")

    if unsupported is not None:
        from core.readers.file_type_detector import NUMERIC_SUFFIX
        from core.readers.registry import SUPPORTED

        known_extensions = SUPPORTED | {".dwg", ".jfif"}

    counts = Counter()
    errors = []
    with ExitStack() as stack:
        writers = {}
        for kind, path in details.items():
            if path is not None:
                stream = stack.enter_context(path.open("x", encoding="utf-8-sig", newline=""))
                writers[kind] = csv.writer(stream)
                writers[kind].writerow(("ten_file", "duoi_file", "duong_dan"))
        for file in iter_files(root, errors):
            extension = file.suffix.casefold()
            counts[extension] += 1
            if not extension:
                writer = writers.get("missing")
            elif "numeric" in writers and re.fullmatch(r"\.[0-9]+(?:,[0-9]+)*", extension):
                writer = writers.get("numeric")
            else:
                continue
            if writer is not None:
                writer.writerow((file.name, extension, str(file)))
    total = sum(counts.values())
    with ExitStack() as stack:
        writer = csv.writer(stack.enter_context(output.open("x", encoding="utf-8-sig", newline="")))
        writer.writerow(("duoi_file", "so_tep", "ty_le_phan_tram"))
        unsupported_writer = None
        if unsupported is not None:
            unsupported_writer = csv.writer(
                stack.enter_context(unsupported.open("x", encoding="utf-8-sig", newline=""))
            )
            unsupported_writer.writerow(("duoi_file", "so_tep", "ty_le_phan_tram"))
        for extension, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            row = (extension or "(không có đuôi)", count, f"{100 * count / total:.2f}")
            writer.writerow(row)
            if (unsupported_writer is not None and extension and extension not in known_extensions
                    and not NUMERIC_SUFFIX.fullmatch(extension)):
                unsupported_writer.writerow(row)
    return counts, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Đường dẫn thư mục local hoặc UNC.")
    parser.add_argument("--out", required=True, type=Path, help="File CSV tổng hợp mới.")
    parser.add_argument("--numeric-out", type=Path, help="CSV liệt kê tệp có đuôi dạng số, ví dụ .1 hoặc .0,1.")
    parser.add_argument("--no-extension-out", type=Path, help="CSV liệt kê tệp không có đuôi.")
    parser.add_argument("--unsupported-out", type=Path, help="CSV thống kê đuôi chưa có bộ đọc.")
    args = parser.parse_args()
    try:
        counts, errors = write_inventory(args.root, args.out, numeric_output=args.numeric_out,
                                         no_extension_output=args.no_extension_out,
                                         unsupported_output=args.unsupported_out)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    total = sum(counts.values())
    print(f"Tổng số tệp đã đếm: {total:,}")
    print(f"Số loại đuôi tệp: {len(counts) - int('' in counts)}")
    print(f"Tệp không có đuôi: {counts['']:,}")
    print(f"Lỗi truy cập khi quét: {len(errors):,}")
    for error in errors[:10]:
        print(error, file=sys.stderr)

    print(f"Báo cáo CSV: {args.out.resolve()}")
    for path in (args.numeric_out, args.no_extension_out, args.unsupported_out):
        if path is not None:
            print(f"Danh sách chi tiết: {path.resolve()}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
