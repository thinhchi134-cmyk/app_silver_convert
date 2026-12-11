"""Thống kê khả năng đọc theo đuôi tệp từ template Silver JSONL."""

import json
from collections import Counter, defaultdict
from pathlib import PureWindowsPath

from core.processing.filename_normalizer import clean_filename
from core.source.exclusions import excluded_record


def summarize_template(template):
    from core.readers.file_type_detector import NUMERIC_SUFFIX
    from core.readers.registry import DWG_ALIASES, ETABS_COMPANION_ONLY, SUPPORTED

    counts = Counter()
    missing_files = defaultdict(list)
    conversion_extensions = {".dwg", ".dwt", ".svg", ".ai", ".jfif", ".xps"} | DWG_ALIASES
    known_extensions = SUPPORTED | conversion_extensions
    invalid = excluded = 0
    with template.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                invalid += 1
                continue
            if not isinstance(record, dict):
                invalid += 1
                continue
            if excluded_record(record):
                excluded += 1
                continue
            original_path = next(
                (record[key] for key in ("file_path", "source_path", "file_name")
                 if isinstance(record.get(key), str) and record[key].strip()),
                "",
            )
            path = PureWindowsPath(clean_filename(original_path))
            if not path.name:
                invalid += 1
                continue
            extension = path.suffix.casefold()
            counts[extension] += 1
            if extension and extension not in known_extensions and not NUMERIC_SUFFIX.fullmatch(extension):
                missing_files[extension].append((path.name, original_path))

    rows = []
    for extension, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if not extension or NUMERIC_SUFFIX.fullmatch(extension):
            status = "Cần kiểm tra header tệp nguồn"
        elif extension in ETABS_COMPANION_ONLY:
            status = "Cần mô hình hoặc log ETABS cùng tên"
        elif extension in conversion_extensions:
            status = "Có luồng chuyển đổi hoặc OCR"
        elif extension in SUPPORTED:
            status = "Có luồng xử lý"
        else:
            status = "Chưa có bộ đọc"
        rows.append((extension or "(không có đuôi)", count, status))
    return rows, invalid, excluded, missing_files
