"""Nhận diện tệp phụ ETABS theo mô hình hoặc nhật ký cùng tên."""

import re
import math
import struct
from pathlib import Path


def analyze_binary(path):
    size = path.stat().st_size

    with path.open("rb") as stream:
        data = stream.read(65536)

    if not data:
        return None

    result = {
        "file_size": size,
        "header_hex": data[:32].hex(" "),
        "null_ratio": data.count(b"\x00") / len(data),
        "float64_candidate": False,
        "offset_table_candidate": False,
    }

    # Kiểm tra khả năng chứa Float64
    if size % 8 == 0 and len(data) % 8 == 0:
        values = [
            v[0] for v in struct.iter_unpack("<d", data)
        ]

        plausible = sum(
            math.isfinite(v)
            and (v == 0 or 1e-100 <= abs(v) <= 1e100)
            for v in values
        )

        nonzero = sum(v != 0 for v in values)

        result["float64_candidate"] = (
            plausible / len(values) >= 0.99
            and nonzero >= 3
        )

    # Kiểm tra khả năng chứa bảng offset
    count = min(len(data) // 4, 64)

    if count >= 4:
        values = struct.unpack_from(f"<{count}I", data)

        offsets = []

        for value in values:
            if not 0 < value <= size:
                break

            if offsets and value < offsets[-1]:
                break

            offsets.append(value)

        result["offset_table_candidate"] = (
            len(offsets) >= 4
            and len(set(offsets)) >= 3
            and offsets[-1] == size
        )

    return result

EXTENSIONS = frozenset({
    ".$og", ".ev", ".f1", ".id", ".jcj", ".job", ".k", ".k1", ".l3",
    ".lbl", ".lbm", ".lin", ".m1", ".mod", ".mtl", ".p1m", ".p3", ".p4",
    ".par", ".ppd", ".rsi", ".sec", ".sev", ".shs", ".t3", ".t4",
    ".u", ".u1", ".v", ".v1", ".xmj", ".xyz", ".y1", ".y3", ".y4",
    ".z1", ".z3", ".z4",
})
ETABS_LOG = re.compile(rb"(?im)^\s*Program\s+ETABS\s+Version\s+([\d.]+)")


def sibling(path, extension):
    for suffix in (extension, extension.upper()):
        candidate = path.with_suffix(suffix)
        if candidate.is_file() and candidate.resolve().parent == path.parent.resolve():
            return candidate
    return None


def read(path, ext):
    path = Path(path)
    ext = ext.lower()

    if ext not in EXTENSIONS:
        return None

    model = sibling(path, ".edb")
    backup = sibling(path, ".$et") if model else None
    log = sibling(path, ".log")

    version = None

    if log:
        with log.open("rb") as stream:
            version = ETABS_LOG.search(stream.read(4096))

    # CASE 1: Có bằng chứng ngữ cảnh
    if version is not None or backup is not None:
        detail = (
            f"Tệp {ext.upper()} có khả năng là "
            "tệp phụ phân tích ETABS."
        )

        if model:
            detail += f" Mô hình cùng tên: {model.name}."

        if backup:
            detail += f" Bản sao: {backup.name}."

        if version:
            detail += (
                f" ETABS {version[1].decode('ascii')}."
            )

        detail += " Chưa xác nhận ý nghĩa dữ liệu."

        return [], None, detail, "METADATA_ONLY", False

    # CASE 2: File tồn tại độc lập
    features = analyze_binary(path)

    if not features:
        return None

    detail = f"Tệp {ext.upper()} chưa xác định nguồn gốc."

    if features["float64_candidate"]:
        detail += (
            " Nội dung phù hợp với cách diễn giải "
            "dữ liệu số thực Float64."
        )

    if features["offset_table_candidate"]:
        detail += (
            " Có dấu hiệu chứa bảng chỉ mục "
            "vị trí dữ liệu."
        )

    detail += (
        " Phần mở rộng nằm trong danh sách "
        "tệp phụ nghi vấn của ETABS, "
        "nhưng chưa đủ bằng chứng xác nhận."
    )

    return [], None, detail, "METADATA_ONLY", False