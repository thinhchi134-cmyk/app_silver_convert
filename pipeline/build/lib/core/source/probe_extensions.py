"""Lấy mẫu header theo đuôi tệp, chỉ đọc và không khởi chạy tệp."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from core.readers.file_type_detector import detect_from_header
from core.readers.exe_reader import read_pe_machine
from core.source.extension_inventory import iter_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("extensions", nargs="+", help="Đuôi cần lấy mẫu, ví dụ .edb .u.")
    parser.add_argument("--per-extension", type=int, default=5)
    args = parser.parse_args()
    if args.per_extension < 1:
        parser.error("--per-extension phải từ 1 trở lên.")
    root = args.root.resolve(strict=True)
    if not root.is_dir():
        parser.error("Nguồn phải là thư mục.")
    wanted = {extension.casefold() for extension in args.extensions}
    counts = Counter()
    errors = []
    for path in iter_files(root, errors):
        ext = path.suffix.casefold()
        if ext not in wanted or counts[ext] >= args.per_extension:
            continue
        try:
            with path.open("rb") as file:
                header = file.read(256)
            detected = detect_from_header(path)
            if not detected and read_pe_machine(path) is not None:
                detected = ".exe"
            text_hint = bool(header) and all(byte in (9, 10, 13) or 32 <= byte <= 126 for byte in header)
            record = {
                "extension": ext, "file_path": str(path), "size_bytes": path.stat().st_size,
                "detected": detected, "ascii_prefix": text_hint,
                "header_hex": header[:16].hex(" ") if not text_hint else None,
            }
        except (OSError, ValueError) as error:
            errors.append(error)
            continue
        print(json.dumps(record, ensure_ascii=True))
        counts[ext] += 1
        if all(counts[extension] == args.per_extension for extension in wanted):
            break
    print(f"Số mẫu theo đuôi: {dict(counts)}. Lỗi truy cập/đọc: {len(errors)}.", file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
