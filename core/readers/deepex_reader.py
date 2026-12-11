"""Trích xuất mô hình và kết quả DeepEX dạng văn bản."""

import re

from core.processing.content_cleaner import MAX_CHUNK_CHARS

from . import text_reader
from .base_reader import chunk

RESULT_HEADER = re.compile(r"^\*\s*Results file for .*design sections", re.IGNORECASE)


def read(path, ext, ocr):
    result = text_reader.read_code(path, ext, ocr)
    if not result[0]:
        return result
    content = result[0][0]["content"]
    if ext == ".deep":
        return [chunk(1, content, "Mô hình .DEEP")], None, "Đã trích văn bản nguồn.", "PARTIAL", False
    if not RESULT_HEADER.match(content):
        return [], None, "Không thấy tiêu đề kết quả DeepEX trong tệp.", "UNSUPPORTED", False

    chunks = []
    section = "Thông tin kết quả DeepEX"
    lines = []
    table_header = ""
    size = 0
    for line in content.splitlines():
        heading = line[1:].strip() if line.startswith("*") else ""
        if heading or (lines and size + len(line) + 1 > MAX_CHUNK_CHARS):
            if lines:
                chunks.append(chunk(len(chunks) + 1, "\n".join(lines), section))
            if heading:
                section, table_header = heading[:200], ""
            lines = [table_header] if table_header else []
            size = len(table_header)
        if not table_header and "\t" in line.strip() and line[:1].isalpha():
            table_header = line
        lines.append(line)
        size += len(line) + 1
    if lines:
        chunks.append(chunk(len(chunks) + 1, "\n".join(lines), section))
    detail = "Đã đọc các mục và bảng kết quả DeepEX."
    for suffix in (".deep", ".DEEP"):
        model = path.with_suffix(suffix)
        if model.is_file() and model.resolve().parent == path.parent.resolve():
            detail += f" Mô hình cùng tên: {model.name}."
            break
    return chunks, None, detail, "SUCCESS", True
