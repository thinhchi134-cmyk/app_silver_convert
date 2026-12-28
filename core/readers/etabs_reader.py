"""Đọc bản xuất văn bản ETABS và đối chiếu với mô hình EDB."""

from . import technical_readers, structural_model_reader


def read(path, ext, ocr):
    if ext == ".edb":
        return technical_readers.read(path, ext, ocr)
    return structural_model_reader.read(path, ext, ocr)
