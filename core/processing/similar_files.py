"""Tìm các file tương tự trong cùng một folder của Silver/template JSONL.

Không dùng model — kiểm tra tất định trên tên file, đuôi file và folder:
1. Folder so khớp sau chuẩn hóa (bỏ dấu, chữ thường): chỉ so các record có
   cùng folder cha; folder khác thì bỏ qua ("folder có chung không").
2. Tên: bỏ đuôi, chuẩn hóa (bỏ dấu, chữ thường, còn chữ/số, gộp khoảng trắng)
   rồi so khớp difflib; đạt ngưỡng `min_similarity` (mặc định 0.72) thì là
   file tương tự. Variant mất dấu kiểu "Ti_n dô thi_t k_" vẫn khớp
   "Tiến đô thiết kế" vì cả hai cùng rút gọn.
3. Đuôi file không bắt buộc giống (bản backup .bak/.dwg, cùng tờ .pdf/.xlsx
   vẫn là tương tự) nhưng được ghi nhận vào `same_ext`.

Kết quả ghi vào từng record: `similar_files` (tối đa `max_per_record`, mặc
định 5) — mỗi phần tử {file_name, file_path, same_ext, similarity}; record
không có file tương tự nào thì không có trường này.
"""

from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path, PurePath
import re
import unicodedata

DEFAULT_MIN_SIMILARITY = 0.72
DEFAULT_MAX_PER_RECORD = 5
_MAX_STEM_CHARS = 200


def _squash(text):
    """Bỏ dấu, chữ thường, chỉ giữ chữ/số, gộp khoảng trắng."""
    text = unicodedata.normalize("NFD", str(text).casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _folder_of(record):
    """Folder cha chuẩn hóa; rỗng nếu record không có file_path."""
    path = str(record.get("file_path") or "")
    if not path:
        return ""
    parts = PurePath(path.replace("\\", "/")).parts
    return _squash("/".join(parts[:-1]))


def _stem_and_ext(record):
    """Tên không đuôi + đuôi chữ thường của record."""
    name = str(record.get("file_name") or "")
    if not name:
        path = str(record.get("file_path") or "")
        name = PurePath(path.replace("\\", "/")).name
    stem, suffix = PurePath(name).stem, PurePath(name).suffix.casefold()
    return _squash(stem)[:_MAX_STEM_CHARS], suffix


def _similarity(stem_a, stem_b):
    if not stem_a or not stem_b:
        return 0.0
    return SequenceMatcher(None, stem_a, stem_b, autojunk=False).ratio()


def find_similar_files(silver, *, out=None, min_similarity=DEFAULT_MIN_SIMILARITY,
                       max_per_record=DEFAULT_MAX_PER_RECORD):
    """Quét JSONL, ghi `similar_files` vào từng record. out=None là ghi tại chỗ."""
    silver = Path(silver)
    target = Path(out) if out is not None else silver
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target.with_suffix(target.suffix + ".similar.tmp")
    groups = defaultdict(list)
    records = []
    with silver.open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                records.append((None, line if line.endswith("\n") else line + "\n"))
                continue
            records.append((record, line))
            if not isinstance(record, dict):
                continue
            stem, extension = _stem_and_ext(record)
            if not stem:
                continue
            groups[_folder_of(record)].append((len(records) - 1, record, stem, extension))
    matched = 0
    for folder, members in groups.items():
        if not folder or len(members) < 2:
            continue
        for position, (index, record, stem, extension) in enumerate(members):
            matches = []
            for other_index, other, other_stem, other_extension in members:
                if other_index == index:
                    continue
                ratio = _similarity(stem, other_stem)
                if ratio < min_similarity:
                    continue
                matches.append((ratio, other_extension == extension, other))
            if not matches:
                continue
            matches.sort(key=lambda item: (-item[0], not item[1], str(item[2].get("file_name"))))
            record["similar_files"] = [
                {"file_name": str(other.get("file_name") or ""),
                 "file_path": str(other.get("file_path") or ""),
                 "same_ext": same_ext, "similarity": round(ratio, 2)}
                for ratio, same_ext, other in matches[:max_per_record]
            ]
            matched += 1
    with temp_path.open("w", encoding="utf8", newline="\n") as output:
        for record, line in records:
            if record is None:
                output.write(line)
            else:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
    temp_path.replace(target)
    return {
        "source_file": str(silver),
        "output_file": str(target),
        "records": len(records),
        "records_with_similar": matched,
        "folders": sum(1 for folder, members in groups.items() if folder and len(members) >= 2),
        "min_similarity": min_similarity,
        "max_per_record": max_per_record,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Tìm file tương tự cùng folder trong Silver/template JSONL "
                    "(tất định, không dùng model); ghi kết quả vào trường similar_files.")
    parser.add_argument("--silver", required=True, type=Path,
                        help="JSONL cần quét (template hoặc Silver đã điền)")
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY,
                        help="Ngưỡng khớp tên đã chuẩn hóa (mặc định %(default)s)")
    parser.add_argument("--max-per-record", type=int, default=DEFAULT_MAX_PER_RECORD,
                        help="Số file tương tự tối đa mỗi record (mặc định %(default)s)")
    parser.add_argument("--usage", type=Path,
                        help="Ghi tóm tắt ra tệp JSON cho pipeline đọc")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--in-place", action="store_true",
                       help="Ghi trực tiếp vào JSONL (atomic temp+replace)")
    group.add_argument("--out", type=Path,
                       help="Ghi bản sao, giữ nguyên file nguồn")
    args = parser.parse_args()
    if not 0.0 < args.min_similarity <= 1.0:
        parser.error("--min-similarity phải trong khoảng (0, 1]")
    if args.max_per_record < 1:
        parser.error("--max-per-record phải từ 1 trở lên")
    summary = find_similar_files(
        args.silver.resolve(strict=True),
        out=None if args.in_place else args.out.resolve(),
        min_similarity=args.min_similarity, max_per_record=args.max_per_record)
    if args.usage:
        args.usage.parent.mkdir(parents=True, exist_ok=True)
        args.usage.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))