"""Đọc mã MATLAB và nhãn của biểu đồ FIG lưu ở định dạng MAT."""

from . import text_reader
from .base_reader import chunk


def read(path, ext, ocr):
    if ext != ".fig":
        return text_reader.read_code(path, ext, ocr)
    with path.open("rb") as stream:
        header = stream.read(128)
    if not header.startswith(b"MATLAB 5.0 MAT-file"):
        return [], None, "FIG chưa xác nhận được là MATLAB MAT v5.", "UNSUPPORTED", False
    try:
        from scipy.io import loadmat
    except ImportError:
        return [], None, "Cần scipy để đọc FIG MATLAB.", "UNSUPPORTED", False
    data = loadmat(path, simplify_cells=True)
    figures = [value for key, value in data.items() if key.startswith("hgS_")]
    if not figures:
        return [], None, "Tệp MAT thiếu cây đối tượng biểu đồ MATLAB.", "UNSUPPORTED", False

    labels = {}
    pending = list(figures)
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if key.casefold() in {"string", "displayname", "title", "xlabel", "ylabel", "zlabel", "name"}:
                    for label in value if isinstance(value, list) else [value]:
                        if isinstance(label, str) and label.strip():
                            labels.setdefault(label.strip(), None)
                if isinstance(value, (dict, list)):
                    pending.append(value)
        elif isinstance(node, list):
            pending.extend(node)
    chunks = [chunk(1, "\n".join(labels), "Nhãn biểu đồ MATLAB")] if labels else []
    return chunks, None, "Đã kiểm tra nhãn văn bản trong FIG MATLAB.", "PARTIAL" if chunks else "METADATA_ONLY", False
