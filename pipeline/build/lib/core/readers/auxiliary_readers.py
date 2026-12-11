"""Đọc nhật ký kỹ thuật, bản sao tạm và tài nguyên CAD."""

from . import text_reader
from .file_type_detector import detect_from_header


LOG_EXTENSIONS = frozenset({".err", ".wrn", ".slog", ".tlog", ".lst"})
TEMP_EXTENSIONS = frozenset({".tmp", ".ebk", ".fbk", ".sbk"})
CAD_RESOURCES = {
    ".pcp": "Tệp cấu hình in CAD dạng PCP.",
    ".pc3": "Tệp cấu hình máy in hoặc máy vẽ CAD dạng PC3.",
    ".ctb": "Tệp bảng kiểu in CAD dạng CTB.",
    ".stb": "Tệp bảng kiểu in CAD dạng STB.",
    ".lin": "Tệp định nghĩa kiểu đường nét CAD.",
    ".pat": "Tệp định nghĩa mẫu hatch CAD.",
    ".shx": "Tệp tài nguyên ký hiệu hoặc phông chữ CAD dạng SHX.",
}


def read_log(path, ext, ocr):
    chunks, pages, detail, status, complete = text_reader.read_code(path, ext, ocr)
    for chunk in chunks:
        chunk["section_title"] = "Nhật ký kỹ thuật"
    return chunks, pages, detail, status, complete


def read_temp(path, ext, ocr, extract, *, oda_path=None, archive_temp_dir=None):
    detected = detect_from_header(path)
    if detected is None:
        return [], None, f"Tệp {ext} chưa nhận diện được định dạng từ header.", "METADATA_ONLY", False
    chunks, pages, detail, status, complete = extract(
        path, ocr, oda_path=oda_path, archive_temp_dir=archive_temp_dir, detected_extension=detected,
    )
    return chunks, pages, f"Nhận diện {detected[1:].upper()} từ header của tệp {ext}. {detail}".strip(), status, complete


def read_cad_resource(path, ext, ocr):
    detail = f"{CAD_RESOURCES[ext]} Phân loại theo đuôi. Dung lượng: {path.stat().st_size:,} byte."
    if ext in {".lin", ".pat"}:
        chunks, pages, note, status, complete = text_reader.read_code(path, ext, ocr)
        if status == "SUCCESS":
            for chunk in chunks:
                chunk["section_title"] = "Định nghĩa tài nguyên CAD"
            return chunks, pages, detail, status, complete
        detail += f" {note}"
    return [], None, detail, "METADATA_ONLY", False
