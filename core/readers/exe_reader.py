"""Trích metadata tìm kiếm từ tài nguyên phiên bản của Windows PE."""

import ctypes
from ctypes import wintypes
import os
import struct

from .base_reader import chunk


PE_ARCHITECTURES = {0x014C: "x86", 0x8664: "x64", 0xAA64: "ARM64", 0x01C4: "ARM"}
VERSION_FIELDS = {
    "ProductName": "Sản phẩm",
    "FileDescription": "Mô tả",
    "CompanyName": "Tên công ty khai báo trong tệp",
    "ProductVersion": "Phiên bản sản phẩm",
    "FileVersion": "Phiên bản tệp",
    "OriginalFilename": "Tên gốc",
}


def read_pe_machine(path):
    with path.open("rb") as stream:
        header = stream.read(64)
        if len(header) != 64 or header[:2] != b"MZ":
            return None
        stream.seek(struct.unpack_from("<I", header, 60)[0])
        pe = stream.read(6)
    return struct.unpack_from("<H", pe, 4)[0] if len(pe) == 6 and pe[:4] == b"PE\0\0" else None


def version_strings(path):
    if os.name != "nt":
        return {}
    api = ctypes.WinDLL("version")
    size_of = api.GetFileVersionInfoSizeW
    size_of.argtypes = (wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD))
    size_of.restype = wintypes.DWORD
    load = api.GetFileVersionInfoW
    load.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p)
    load.restype = wintypes.BOOL
    query = api.VerQueryValueW
    query.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_void_p),
                      ctypes.POINTER(wintypes.UINT))
    query.restype = wintypes.BOOL
    size = size_of(str(path), None)
    if not 0 < size <= 8 * 1024 * 1024:
        return {}
    buffer = ctypes.create_string_buffer(size)
    if not load(str(path), 0, size, buffer):
        return {}
    data, count = ctypes.c_void_p(), wintypes.UINT()
    translations = []
    if query(buffer, r"\VarFileInfo\Translation", ctypes.byref(data), ctypes.byref(count)):
        translations = [f"{lang:04x}{page:04x}" for lang, page in
                        struct.iter_unpack("<HH", ctypes.string_at(data, count.value - count.value % 4))]
    values = {}
    for field in VERSION_FIELDS:
        for translation in dict.fromkeys([*translations, "040904b0", "040904e4"]):
            key = f"\\StringFileInfo\\{translation}\\{field}"
            if query(buffer, key, ctypes.byref(data), ctypes.byref(count)) and count.value:
                value = " ".join(ctypes.wstring_at(data, min(count.value, 256)).rstrip("\0").split())
                if value:
                    values[field] = value
                    break
    return values


def read(path, ext, ocr):
    machine = read_pe_machine(path)
    if machine is None:
        return [], None, f"Tệp {ext} chưa xác nhận được chữ ký Windows PE.", "METADATA_ONLY", False
    architecture = PE_ARCHITECTURES.get(machine, f"0x{machine:04x}")
    values = version_strings(path)
    kind = "Thư viện Windows" if ext == ".dll" else "Tệp thực thi Windows"
    lines = [f"{kind} {architecture}: {path.name}."]
    lines.extend(f"{VERSION_FIELDS[key]}: {value}" for key, value in values.items())
    detail = "Đã đọc metadata PE ở chế độ chỉ đọc."
    if not values:
        detail += " Không tìm thấy trường mô tả phiên bản."
    return [chunk(1, "\n".join(lines), "Thông tin phần mềm")], None, detail, "PARTIAL", False
