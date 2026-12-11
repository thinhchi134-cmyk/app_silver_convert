"""Đọc mẫu bản vẽ CAD và dữ liệu bộ sheet đã xuất."""

from .base_reader import chunk
from .file_type_detector import DWG_HEADERS


def read_dwt(path, oda_path, temp_dir):
    from core.converters.cad.oda_converter import read_dwg_modelspace

    with path.open("rb") as stream:
        if stream.read(6) not in DWG_HEADERS:
            return [], None, "DWT không có header DWG được hỗ trợ.", "UNSUPPORTED", False
    chunks, pages, detail, status, complete = read_dwg_modelspace(path, oda_path, temp_dir=temp_dir)
    return chunks, pages, f"Mẫu bản vẽ DWT. {detail}", status, complete


def read_dst(path, ext, ocr):
    from defusedxml import ElementTree
    from xml.etree.ElementTree import ParseError

    exported = path.with_name(path.name + ".xml")
    source = exported if exported.is_file() and exported.resolve().parent == path.parent.resolve() else path
    try:
        root = ElementTree.parse(source).getroot()
    except ParseError:
        return [], None, f"Cần xuất bộ sheet sang XML cạnh nguồn với tên {exported.name}.", "METADATA_ONLY", False
    chunks = []
    for sheet in root.iter():
        if sheet.tag.rsplit("}", 1)[-1].casefold() != "acsmsheet":
            continue
        properties = [
            f"{item.get('propname')}: {item.text.strip()}"
            for item in sheet.iter()
            if item.get("propname") and item.text and item.text.strip()
        ]
        if properties:
            chunks.append(chunk(len(chunks) + 1, "\n".join(properties), "Sheet AutoCAD"))
    return chunks, None, f"Nguồn bộ sheet: {source.name}.", "PARTIAL" if chunks else "METADATA_ONLY", False
