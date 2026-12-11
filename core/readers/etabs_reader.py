"""Đọc bản xuất văn bản ETABS và đối chiếu với mô hình EDB."""

from . import technical_readers, text_reader


def read(path, ext, ocr):
    if ext == ".edb":
        return technical_readers.read(path, ext, ocr)
    chunks, pages, detail, status, complete = text_reader.read_code(path, ext, ocr)
    for item in chunks:
        item["section_title"] = "Dữ liệu mô hình ETABS"
    return chunks, pages, detail, status, complete
