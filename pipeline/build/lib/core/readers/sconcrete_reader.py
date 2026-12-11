"""Đọc mô hình tiết diện S-CONCRETE."""

import re

from . import text_reader
from .base_reader import chunk

OBJECT = re.compile(r"(?mi)^@Object@([^@\n]+)@[^\n]*$")


def read(path, ext, ocr):
    result = text_reader.read_code(path, ext, ocr)
    if not result[0]:
        return result
    content = result[0][0]["content"]
    objects = list(OBJECT.finditer(content))
    if not objects or objects[0][1].strip().casefold() != "s-concrete identifiers":
        return [], None, "Chưa nhận diện được khối đầu S-CONCRETE Identifiers.", "UNSUPPORTED", False
    chunks = []
    for index, entry in enumerate(objects):
        start = entry.start() if index else 0
        end = objects[index + 1].start() if index + 1 < len(objects) else len(content)
        chunks.append(chunk(index + 1, content[start:end], entry[1].strip()[:200]))
    return chunks, None, "Đã trích các khối văn bản của mô hình S-CONCRETE.", "SUCCESS", True
