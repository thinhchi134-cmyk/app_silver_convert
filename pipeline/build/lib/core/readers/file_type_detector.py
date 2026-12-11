"""Nhận diện định dạng tệp không đuôi hoặc có đuôi dạng số."""

from pathlib import Path
import re

from core.processing.filename_normalizer import clean_filename


DWG_HEADERS = {b'AC1009', b'AC1012', b'AC1014', b'AC1015', b'AC1018',
               b'AC1021', b'AC1024', b'AC1027', b'AC1032'}
NUMERIC_SUFFIX = re.compile(r"\.[0-9]+(?:,[0-9]+)*")
FILE_SIGNATURES = (
    (b"\xff\xd8\xff", ".jpg"),
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"%PDF-", ".pdf"),
    (b"SQLite format 3\x00", ".sqlite"),
    (b"Rar!\x1a\x07\x00", ".rar"),
    (b"Rar!\x1a\x07\x01\x00", ".rar"),
    (b"7z\xbc\xaf\x27\x1c", ".7z"),
    (b"PK\x03\x04", ".zip"),
    (b"PK\x05\x06", ".zip"),
)


def detect_extension(path):
    suffix = Path(clean_filename(path.name)).suffix.casefold()
    if suffix and not NUMERIC_SUFFIX.fullmatch(suffix):
        return suffix
    return detect_from_header(path) or suffix


def detect_from_header(path):
    with path.open("rb") as source:
        header = source.read(16)
    if header[:6] in DWG_HEADERS:
        return ".dwg"
    for signature, extension in FILE_SIGNATURES:
        if header.startswith(signature):
            return extension
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path, formats=["GIF"]) as image:
            image.verify()
    except (UnidentifiedImageError, SyntaxError):
        return None
    return ".gif"
