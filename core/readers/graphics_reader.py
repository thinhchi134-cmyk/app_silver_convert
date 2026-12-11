"""Đọc ảnh ICO, PSD, EMF và EPS bằng Pillow."""

import os
from pathlib import Path

from PIL import UnidentifiedImageError

from . import image_reader


EXTENSIONS = frozenset({".ico", ".psd", ".emf", ".eps"})


def find_ghostscript():
    from PIL import EpsImagePlugin

    configured = os.environ.get("SILVER_GHOSTSCRIPT")
    if configured and Path(configured).is_file():
        EpsImagePlugin.gs_binary = str(Path(configured).resolve())
        return True
    if EpsImagePlugin.has_ghostscript():
        return True
    if os.name == "nt":
        program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        for executable in sorted((program_files / "gs").glob("gs*/bin/gswin64c.exe"), reverse=True):
            if executable.is_file():
                EpsImagePlugin.gs_binary = str(executable)
                return True
    return False


def read(path, ext, ocr):
    has_ghostscript = find_ghostscript() if ext == ".eps" else False
    try:
        chunks, pages, detail, status, complete = image_reader.read(path, ext, ocr)
    except UnidentifiedImageError:
        return (
            [], None,
            f"Tệp có đuôi {ext} nhưng Pillow không nhận diện được dữ liệu ảnh. "
            "Có thể tệp hỏng, dùng sai đuôi hoặc là biến thể chưa hỗ trợ.",
            "UNSUPPORTED", False,
        )
    if ext == ".emf":
        detail = detail.replace("format=WMF;", "format=EMF;", 1)
    if ext == ".eps" and not has_ghostscript and status == "METADATA_ONLY":
        detail += " Cài Ghostscript để render EPS vector và chạy OCR khi cần."
    return chunks, pages, detail, status, complete
