"""Đọc bản IFC được xuất riêng cho một tệp RVT."""

from core.readers.ifc_reader import read as read_ifc


def read(path, ext, ocr):
    companion = path.with_name(f"{path.name}.ifc")
    if not companion.is_file() or not companion.resolve().is_relative_to(path.parent.resolve()):
        return [], None, f"Cần xuất bản IFC từ Revit và lưu cạnh nguồn với tên {companion.name}.", "UNSUPPORTED", False
    if companion.stat().st_mtime_ns < path.stat().st_mtime_ns:
        return [], None, f"Bản IFC {companion.name} cũ hơn RVT. Hãy xuất lại từ Revit.", "UNSUPPORTED", False
    chunks, pages, detail, status, complete = read_ifc(companion)
    return chunks, pages, f"Nguồn IFC dẫn xuất: {companion.name}. {detail}", status, complete
