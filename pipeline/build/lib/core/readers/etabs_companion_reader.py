"""Nhận diện tệp phụ ETABS theo mô hình hoặc nhật ký cùng tên."""

import re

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
    model = sibling(path, ".edb")
    backup = sibling(path, ".$et") if model else None
    log = sibling(path, ".log")
    version = None
    if log:
        with log.open("rb") as stream:
            version = ETABS_LOG.search(stream.read(4096))

    if version is None and backup is None:
        return None

    detail = f"Tệp {ext.upper()} có khả năng là tệp phụ phân tích ETABS."
    if model:
        detail += f" Mô hình cùng tên: {model.name}."
    if backup:
        detail += f" Bản sao văn bản: {backup.name}."
    if version:
        detail += f" Nhật ký cùng tên: {log.name} (ETABS {version[1].decode('ascii')})."
    detail += " Chưa xác nhận phiên bản mô hình tương ứng hoặc ý nghĩa dữ liệu trong tệp."
    return [], None, detail, "METADATA_ONLY", False
