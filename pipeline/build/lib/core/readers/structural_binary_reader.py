"""Nhận diện metadata từ đầu tệp mô hình kết cấu nhị phân."""

import re
from pathlib import PureWindowsPath

from . import technical_readers
from .base_reader import chunk

FLOOR_HEADER = "FloorR".encode("utf-16-le")
GUID = re.compile(rb"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
MDB_REFERENCE = re.compile(rb"(?:[a-z]:\\|\\\\)[^\x00-\x1f]{1,512}?\.mdb\b", re.I)


def read(path, ext, ocr):
    with path.open("rb") as stream:
        header = stream.read(4096)
    if ext == ".cpt":
        if not header.startswith(FLOOR_HEADER):
            return [], None, "CPT chưa khớp chữ ký FloorR của mẫu đã khảo sát.", "UNSUPPORTED", False
        exported, _ = technical_readers.read_export(path, ext, ocr)
        if exported is not None:
            return exported
        return [], None, f"Có dấu hiệu mô hình Bentley RAM Concept. Có thể đặt báo cáo {path.name}.pdf cạnh nguồn.", "METADATA_ONLY", False

    length = int.from_bytes(header[:2], "little")
    raw_name = header[2:2 + length]
    if not 1 <= length <= 255 or len(raw_name) != length or not raw_name.isascii() or not raw_name.decode().isprintable():
        return [], None, "MSHX chưa khớp bố cục đầu tệp của mẫu đã khảo sát.", "UNSUPPORTED", False
    guid = GUID.search(header, 2 + length)
    reference = MDB_REFERENCE.search(header, 2 + length)
    if not guid or not reference:
        return [], None, "MSHX chưa tìm thấy đủ dấu hiệu GUID và tham chiếu MDB trong đầu tệp.", "METADATA_ONLY", False
    database = PureWindowsPath(reference[0].decode("utf-8", errors="replace")).name
    content = f"Tên nội bộ: {raw_name.decode()}. GUID: {guid[0].decode()}. MDB tham chiếu: {database}."
    detail = "Đã lập chỉ mục metadata đầu tệp MSHX. Chưa xác nhận phần mềm tạo tệp hoặc tệp MDB đích."
    return [chunk(1, content, "Metadata MSHX")], None, detail, "METADATA_ONLY", False
