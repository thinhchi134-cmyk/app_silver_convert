"""Trích xuất thông tin tra cứu từ tệp phông chữ."""

from contextlib import closing

from .base_reader import chunk


EXTENSIONS = {".ttf", ".otf", ".ttc"}


def describe(font, ext):
    names = font.get("name")
    fields = [f"Phông chữ {ext[1:].upper()}"]
    if names is not None:
        for label, value in (
            ("Họ font", names.getBestFamilyName()),
            ("Kiểu chữ", names.getBestSubFamilyName()),
            ("Tên đầy đủ", names.getDebugName(4)),
            ("Phiên bản", names.getDebugName(5)),
            ("Nhà sản xuất", names.getDebugName(8)),
        ):
            if value and value.strip():
                fields.append(f"{label}: {' '.join(value.split())}")
    if "maxp" in font:
        fields.append(f"Số glyph: {font['maxp'].numGlyphs}")
    return ". ".join(fields)


def read(path, ext, ocr):
    from fontTools.ttLib import TTCollection, TTFont

    if ext == ".ttc":
        with closing(TTCollection(path, lazy=True)) as collection:
            descriptions = [describe(font, ext) for font in collection.fonts]
    else:
        with TTFont(path, lazy=True) as font:
            descriptions = [describe(font, ext)]
    if not descriptions:
        return [], None, "Tệp không có phông chữ.", "METADATA_ONLY", False
    chunks = [chunk(index, description, "Thông tin phông chữ")
              for index, description in enumerate(descriptions, 1)]
    return chunks, None, f"Đã đọc thông tin {len(chunks)} phông chữ từ tệp {ext}.", "SUCCESS", True
