"""Ước lượng chi phí xử lý từng tệp TRƯỚC khi extraction (Smart Priority Queue).

Không chạy OCR/VLM/render: PDF chỉ đọc metadata + sample tối đa 5 trang đều
nhau; archive chỉ liệt kê member (metadata); ảnh chỉ đọc kích thước pixel.
Kết quả phục vụ xếp hạng ưu tiên P0–P5 và trì hoãn file nặng — chi phí chỉ
dùng để THỨ TỰ XỬ LÝ, không ảnh hưởng nội dung hay chất lượng OCR.

Bảng ưu tiên (spec §3):
  P0  txt/csv/json/Word/Excel/PowerPoint/PDF có text
  P1  ảnh, PDF scan 1–10 trang
  P2  PDF scan 11–50 trang
  P3  PDF scan 51–100 trang
  P4  PDF scan >100 trang / không preflight được (mã hóa, corrupt)
  P5  cực nặng: vượt ngưỡng trang OCR hoặc ngưỡng dung lượng
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

TEXT_EXTS = frozenset({".txt", ".csv", ".tsv", ".json", ".jsonl", ".log", ".md",
                       ".xml", ".yaml", ".yml"})
OFFICE_EXTS = frozenset({".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
                         ".odt", ".ods", ".odp"})
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp",
                        ".gif", ".webp"})
PDF_EXTS = frozenset({".pdf", ".xps"})
ARCHIVE_EXTS = frozenset({".zip", ".rar", ".7z", ".tar", ".gz", ".tgz",
                          ".bz2", ".xz"})
CAD_EXTS = frozenset({".dwg", ".dxf", ".rvt", ".nwd", ".nwc", ".ifc", ".dgn",
                      ".step", ".stp", ".iges", ".igs", ".sat"})

DEFAULT_SCAN_BRACKETS = (10, 50, 100)
DEFAULT_MAX_SAMPLE_PAGES = 5
DEFAULT_P5_OCR_PAGES = 400
DEFAULT_P5_SIZE_BYTES = 1 << 30
PRIORITY_RANK = {"P0": 0, "P1": 1, "P2": 2, "P3": 3, "P4": 4, "P5": 5}
MAX_ARCHIVE_LISTING = 100_000


@dataclass
class PreflightConfig:
    max_sample_pages: int = DEFAULT_MAX_SAMPLE_PAGES
    scan_brackets: tuple = DEFAULT_SCAN_BRACKETS
    p5_ocr_pages: int = DEFAULT_P5_OCR_PAGES
    p5_size_bytes: int = DEFAULT_P5_SIZE_BYTES


@dataclass
class FileEstimate:
    priority: str = "P2"
    estimated_cost: float = 0.0
    page_count: int | None = None
    estimated_ocr_pages: int | None = None
    reasons: list = field(default_factory=list)


def scan_priority(ocr_pages, brackets=DEFAULT_SCAN_BRACKETS):
    """Phân loại PDF scan theo số trang: 1–10 P1, 11–50 P2, 51–100 P3, >100 P4."""
    first, second, third = brackets
    if ocr_pages <= first:
        return "P1"
    if ocr_pages <= second:
        return "P2"
    if ocr_pages <= third:
        return "P3"
    return "P4"


def _sample_indices(pages, limit):
    """Chỉ mục trang phân bố đều trong tài liệu (tối đa `limit` trang)."""
    count = min(limit, pages)
    if count <= 1:
        return list(range(count))
    step = (pages - 1) / (count - 1)
    return sorted({min(pages - 1, round(i * step)) for i in range(count)})


def _static_member_estimate(suffix, size_bytes):
    """Phân loại sơ bộ member archive CHƯA mở nội dung (metadata-only)."""
    size_mb = size_bytes / 1e6
    if suffix in TEXT_EXTS:
        return "P0", size_mb, 0
    if suffix in OFFICE_EXTS:
        return "P0", size_mb * 2, 0
    if suffix in IMAGE_EXTS:
        return "P1", size_mb + 1, 0
    if suffix in PDF_EXTS:
        # Không đọc được số trang khi chưa giải nén — PDF member mặc định P2,
        # nặng bất thường (>100MB) coi như scan lớn → P4.
        if size_bytes > 100e6:
            return "P4", size_mb * 4, None
        return "P2", size_mb * 4, None
    return "P2", size_mb * 2, 0


def estimate_path(path, config=None, size_bytes=None):
    """Ước lượng một tệp theo đuôii tên/metadata. Không bao giờ raise."""
    config = config or PreflightConfig()
    path = Path(path)
    if size_bytes is None:
        try:
            size_bytes = path.stat().st_size
        except OSError:
            size_bytes = 0
    suffix = path.suffix.lower()
    size_mb = size_bytes / 1e6
    est = FileEstimate()
    try:
        if suffix in PDF_EXTS:
            _fill_pdf(est, path, size_bytes, config)
        elif suffix in ARCHIVE_EXTS:
            _fill_archive(est, path, size_bytes, config)
        elif suffix in IMAGE_EXTS:
            _fill_image(est, path, size_bytes)
        elif suffix in TEXT_EXTS:
            est.priority, est.estimated_cost = "P0", size_mb
        elif suffix in OFFICE_EXTS:
            est.priority, est.estimated_cost = "P0", size_mb * 2
        elif suffix in CAD_EXTS:
            est.priority, est.estimated_cost = "P2", size_mb * 5
            est.reasons.append("CAD — chi phí chuyển đổi theo dung lượng")
        else:
            est.priority, est.estimated_cost = "P2", size_mb * 2
    except Exception as exc:  # preflight không bao giờ làm chết job
        est.priority = "P4"
        est.reasons.append(f"preflight lỗi: {type(exc).__name__}: {exc}"[:200])
    _escalate(est, size_bytes, config)
    return est


def _escalate(est, size_bytes, config):
    """P5 khi vượt ngưỡng tài nguyên; không bao giờ hạ ưu tiên đã phân loại."""
    heavy = (est.estimated_ocr_pages or 0) > config.p5_ocr_pages \
        or size_bytes > config.p5_size_bytes
    if heavy and est.priority != "P5":
        est.priority = "P5"
        est.reasons.append(
            f"vượt ngưỡng tài nguyên (OCR≈{est.estimated_ocr_pages or 0} trang, "
            f"{size_bytes / 1e6:.0f}MB)")


def _fill_pdf(est, path, size_bytes, config):
    import pymupdf

    filetype = "xps" if path.suffix.lower() == ".xps" else None
    with pymupdf.open(str(path), filetype=filetype) as doc:
        if getattr(doc, "needs_pass", False):
            est.priority = "P4"
            est.estimated_cost = size_bytes / 1e6 * 10
            est.reasons.append("PDF mã hóa — chưa preflight được số trang")
            return
        pages = doc.page_count
        est.page_count = pages
        indices = _sample_indices(pages, config.max_sample_pages)
        text_pages = 0
        for index in indices:
            try:
                if doc[index].get_text("text").strip():
                    text_pages += 1
            except Exception:
                pass
        ratio = text_pages / max(1, len(indices))
        est.estimated_cost = pages * 0.1 + size_bytes / 1e6
        if ratio >= 0.5:
            est.priority = "P0"
            est.estimated_ocr_pages = round(pages * (1 - ratio))
            est.reasons.append(f"{text_pages}/{len(indices)} trang sample có text")
        else:
            est.estimated_ocr_pages = pages
            est.priority = scan_priority(pages, config.scan_brackets)
            est.reasons.append(f"scan {pages} trang, không có text trong {len(indices)} trang sample")


def _fill_image(est, path, size_bytes):
    from PIL import Image

    with Image.open(path) as image:
        width, height = image.size
    megapixels = width * height / 1e6
    est.priority = "P1"
    est.estimated_ocr_pages = 1
    est.estimated_cost = megapixels * 10 + size_bytes / 1e6
    est.reasons.append(f"ảnh {width}x{height}px")


def _list_archive_members(path):
    """Liệt kê member CHƯA giải nén; trả None nếu không đọc được metadata."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".zip":
            import zipfile
            with zipfile.ZipFile(path) as archive:
                return [(info.filename, info.file_size)
                        for info in archive.infolist()[:MAX_ARCHIVE_LISTING]]
        if suffix == ".rar":
            import rarfile
            with rarfile.RarFile(path) as archive:
                return [(info.filename, info.file_size)
                        for info in archive.infolist()[:MAX_ARCHIVE_LISTING]]
        if suffix == ".7z":
            import py7zr
            with py7zr.SevenZipFile(path) as archive:
                return [(info.filename, info.uncompressed)
                        for info in archive.list()[:MAX_ARCHIVE_LISTING]]
        if suffix in {".tar", ".gz", ".tgz", ".bz2", ".xz"}:
            import tarfile
            mode = "r:*"
            with tarfile.open(path, mode) as archive:
                return [(member.name, member.size)
                        for member in archive
                        if member.isfile()][:MAX_ARCHIVE_LISTING]
    except Exception:
        return None
    return None


def _fill_archive(est, path, size_bytes, config):
    members = _list_archive_members(path)
    if members is None:
        est.priority = "P4"
        est.estimated_cost = size_bytes / 1e6 * 4
        est.reasons.append("không liệt kê được member archive (metadata)")
        return
    worst = "P0"
    total_cost = 0.0
    total_members = 0
    nested = 0
    for name, member_size in members:
        member_size = member_size or 0
        total_members += 1
        suffix = Path(name).suffix.lower()
        if suffix in ARCHIVE_EXTS:
            nested += 1  # đếm, không đệ quy — bảo vệ nested do engine giữ
        priority, cost, ocr_pages = _static_member_estimate(suffix, member_size)
        if PRIORITY_RANK[priority] > PRIORITY_RANK[worst]:
            worst = priority
        total_cost += cost
    est.priority = worst
    est.estimated_cost = total_cost + size_bytes / 1e6
    est.page_count = total_members
    reasons = [f"{total_members} member"]
    if nested:
        reasons.append(f"{nested} nested archive")
    est.reasons = reasons


def aggregate(estimates):
    """Gộp danh sách FileEstimate → (priority nặng nhất, tổng chi phí, tổng trang OCR)."""
    worst = "P0"
    total_cost = 0.0
    total_ocr = 0
    for est in estimates:
        if PRIORITY_RANK.get(est.priority, 2) > PRIORITY_RANK.get(worst, 0):
            worst = est.priority
        total_cost += est.estimated_cost
        total_ocr += est.estimated_ocr_pages or 0
    return worst, total_cost, total_ocr