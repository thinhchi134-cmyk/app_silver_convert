"""Benchmark harness cho OCR hiện hữu (Phase 00B).

Chạy OCR legacy qua đúng seam công khai (open_ocr / ocr.image / ocr.pdf_page /
ocr.pdf_image_retry) và ghi artifact đánh giá được lặp lại. Không sửa thuật toán
OCR; công cụ này chỉ quan sát, đo và chấm điểm.

Lệnh:
    python tools/bench_ocr.py run <nguồn> [tùy chọn]        # chạy OCR, ghi artifact
    python tools/bench_ocr.py evaluate --run <thư-mục> --gt <gt.jsonl>
    python tools/bench_ocr.py validate --gt <gt.jsonl> [--images-root <thư-mục>]
    python tools/bench_ocr.py select <nguồn> --count 20 --out manifest.json  # mẫu tất định
    python tools/bench_ocr.py scaffold --run <thư-mục>   # bản nháp GT cho người gán nhãn
    python tools/bench_ocr.py investigate --run <thư-mục>  # điều tra empty-output (chỉ quan sát)

Preset cấu hình (giá trị đối chiếu core/processing/pipeline.py, fill_silver.py,
app/workers/processing_worker.py — xem docs/ocr/LEGACY_OCR_AUDIT.md §7):
    gui-default   A: paddle + regions + ensemble + no_marks + hybrid (mặc định GUI)
    tiles-only    B: đường tile cũ, không regions/ensemble/no_marks/hybrid
    paddle-only   C: chỉ PaddleOCR lượt một, không Tesseract, không pass sửa
    llm-diacritic D: A + LLM gán dấu/tìm khuyết (cần Ollama local)

Artifact mỗi lần chạy (mặc định data/benchmarks/<tên>-<thời điểm>/, ngoài Git):
    run_config.json  environment.json  per_image.jsonl  raw_ocr.jsonl
    errors.jsonl     metrics.json      summary.md       [llm_audit.jsonl]
    [empty_output_analysis.json]

raw_ocr.jsonl là **output của Legacy OCR API** (ocr.image/pdf_page — đã qua các
review pass), KHÔNG phải output detection/recognition thô. Xem
docs/ocr/OUTPUT_PROVENANCE.md về các tầng output.

Ground truth: xem docs/ocr/ANNOTATION_FORMAT.md; mẫu ở benchmarks/gt_template.jsonl.
Không có ground truth thì metric chính xác là null kèm lý do — không coi là 0 lỗi.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HARNESS_VERSION = "00b-3"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".emf"}
PDF_EXTS = {".pdf"}

# Preset đối chiếu từ nguồn (không tự chế tham số):
#  - open_ocr(mode, minimum, device, tesseract_path, tesseract_languages, ensemble, regions, no_marks)
#  - GUI đặt env SILVER_OCR_REGIONS/ENSEMBLE/NO_MARKS/HYBRID=1 (processing_worker.py:24-27)
#  - min confidence 0.85 cứng tại pipeline.py:799 và fill_silver qua CLI mặc định (ocr_router.py:29)
PRESETS = {
    "gui-default":   dict(regions=True,  ensemble=True,  no_marks=True,  hybrid=True,  llm=False, tesseract="auto"),
    "tiles-only":    dict(regions=False, ensemble=False, no_marks=False, hybrid=False, llm=False, tesseract="auto"),
    "paddle-only":   dict(regions=False, ensemble=False, no_marks=False, hybrid=False, llm=False, tesseract="none"),
    "llm-diacritic": dict(regions=True,  ensemble=True,  no_marks=True,  hybrid=True,  llm=True,  tesseract="auto"),
}
ENV_FLAGS = ("SILVER_OCR_REGIONS", "SILVER_OCR_ENSEMBLE", "SILVER_OCR_NO_MARKS", "SILVER_HYBRID_OCR")


# ---------------------------------------------------------------- text metrics

def normalize_text(text: str) -> str:
    """NFC + gộp khoảng trắng; nền so sánh chung cho mọi metric."""
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def fold_diacritics(text: str) -> str:
    """Bỏ dấu tiếng Việt: NFD, bỏ dấu kết hợp, đ→d, thường, gộp khoảng trắng.

    Cùng ý tưởng với các skeleton normalizer trong OCR cũ nhưng là bản duy nhất
    của harness (audit D1) — chỉ dùng cho đánh giá, không dùng trong OCR.
    """
    value = unicodedata.normalize("NFD", (text or "").replace("đ", "d").replace("Đ", "D"))
    value = "".join(c for c in value if not unicodedata.combining(c))
    return " ".join(value.casefold().split())


def edit_distance(a: str, b: str) -> int:
    """Levenshtein DP một dòng, chi phí 1 cho thay/xóa/thêm."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def cer(ref: str, hyp: str) -> float | None:
    """CER trên văn bản NFC. Ref rỗng -> None (không định nghĩa, không phải 0)."""
    r, h = normalize_text(ref), normalize_text(hyp)
    if not r:
        return None
    return edit_distance(r, h) / len(r)


def wer(ref: str, hyp: str) -> float | None:
    """WER theo token cách nhau bằng khoảng trắng (giữ nguyên hoa/thường, dấu)."""
    r, h = normalize_text(ref).split(), normalize_text(hyp).split()
    if not r:
        return None
    return _wer_dp(r, h) / len(r)


def _wer_dp(ref: list[str], hyp: list[str]) -> float:
    previous = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        row = [i]
        for j, y in enumerate(hyp, 1):
            row.append(min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def exact_match(ref: str, hyp: str) -> bool:
    """So nguyên văn sau NFC + gộp khoảng trắng (khác hoa/thường, khác dấu => sai)."""
    return normalize_text(ref) == normalize_text(hyp)


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def polygon_bounds(points) -> list[float] | None:
    """Polygon -> bbox [x1,y1,x2,y2]; cần >=3 điểm [x,y] hợp lệ."""
    try:
        pts = [(float(p[0]), float(p[1])) for p in points]
    except (TypeError, ValueError, IndexError):
        return None
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def match_boxes(pred_boxes, gt_boxes, threshold=0.5):
    """Ghép tham lam theo IoU giảm dần. Trả về (tp,fp,fn)."""
    pairs = sorted(((box_iou(p, g), pi, gi)
                    for pi, p in enumerate(pred_boxes) for gi, g in enumerate(gt_boxes)),
                   key=lambda item: -item[0])
    used_p, used_g, tp = set(), set(), 0
    for score, pi, gi in pairs:
        if score < threshold:
            break
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        tp += 1
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def latency_stats(seconds: list[float]) -> dict:
    """min/max/mean/median/p90/p95 (nearest-rank: chỉ số ceil(q*n)-1 trên mảng sort).

    Với n nhỏ, p95/p90 hội tụ về các giá trị lớn nhất của mẫu — nearest-rank là
    quy ước cố định của harness, KHÔNG đổi chỉ vì p95 của mẫu con (warm) lớn hơn
    p95 của mẫu cha (overall). Danh sách rỗng -> mọi giá trị None.
    """
    if not seconds:
        return {"n": 0, "min": None, "max": None, "mean": None, "median": None,
                "p90": None, "p95": None}
    ordered = sorted(seconds)
    def nearest_rank(q: float) -> float:
        index = max(0, math.ceil(q * len(ordered)) - 1)
        return ordered[index]
    return {"n": len(ordered), "min": round(ordered[0], 3), "max": round(ordered[-1], 3),
            "mean": round(statistics.fmean(ordered), 3),
            "median": round(statistics.median(ordered), 3),
            "p90": round(nearest_rank(0.90), 3), "p95": round(nearest_rank(0.95), 3)}


# ------------------------------------------------------------- memory / GPU

def _windows_process_memory(field: str):
    """GetProcessMemoryInfo qua ctypes psapi; trả MB cho trường chỉ định hoặc None.

    Một số môi trường (sandbox/app-compat) trả ERROR_INVALID_PARAMETER cho cả
    pseudo-handle lẫn OpenProcess handle — khi đó trả None và gọi dùng psutil.
    """
    import ctypes
    from ctypes import wintypes

    class _PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    counters = _PMC()
    counters.cb = ctypes.sizeof(counters)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    fn = psapi.GetProcessMemoryInfo
    fn.restype = wintypes.BOOL
    fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    if fn(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return round(getattr(counters, field) / 2**20, 1)
    return None


def _psutil_rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:
        return None


def current_rss_mb():
    """RSS tiến trình hiện tại (MB); None nếu mọi nguồn đều không đọc được."""
    try:
        if platform.system() == "Windows":
            return _windows_process_memory("WorkingSetSize") or _psutil_rss_mb()
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)  # KB trên POSIX
    except Exception:
        return None


def peak_rss_mb():
    """RSS đỉnh của tiến trình (MB); POSIX: ru_maxrss là đỉnh.

    Windows: chỉ psapi cho đỉnh; nếu môi trường chặn psapi thì None —
    evaluate() bổ sung 'observed_max_rss_mb' từ mẫu per-item để không bịa số.
    """
    try:
        if platform.system() == "Windows":
            return _windows_process_memory("PeakWorkingSetSize")
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


def nvidia_smi_process_mb():
    """VRAM tiến trình này theo nvidia-smi (MB); None nếu không chạy được nvidia-smi
    hoặc tiến trình không nằm trong danh sách compute-apps (sampling, không phải đỉnh)."""
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                 "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return None
        pid = os.getpid()
        for line in result.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                return round(float(parts[1]), 1)
        return None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def gpu_memory_stats():
    """VRAM Paddle đang dùng/đỉnh + reserved + nvidia-smi (MB); None nếu không có paddle/CUDA.

    Đây là mẫu tại thời điểm gọi, không phải đỉnh tiến trình; trường 'source' ghi rõ nguồn.
    """
    out = None
    try:
        import paddle
        if paddle.device.cuda.device_count():
            out = {"allocated_mb": round(paddle.device.cuda.memory_allocated(0) / 2**20, 1),
                   "max_allocated_mb": round(paddle.device.cuda.max_memory_allocated(0) / 2**20, 1),
                   "reserved_mb": round(paddle.device.cuda.memory_reserved(0) / 2**20, 1),
                   "max_reserved_mb": round(paddle.device.cuda.max_memory_reserved(0) / 2**20, 1),
                   "source": "paddle.device.cuda (max_* là đỉnh do paddle ghi nhận)"}
    except Exception:
        out = None
    smi = nvidia_smi_process_mb()
    if smi is not None:
        out = out or {}
        out["process_nvidia_smi_mb"] = smi
    return out


# ------------------------------------------------------------- ground truth

GT_REQUIRED = ("id",)


def gt_key(record: dict) -> str:
    """Khóa(gt) = đường dẫn tương đối posix (+ '#số-trang' với PDF), bỏ qua hoa/thường.

    Phải trùng key mục trong per_image.jsonl: ảnh = rel-path so với thư mục nguồn;
    trang PDF scan = '<rel-path.pdf>#<page>' (khai báo qua trường 'page').
    """
    path = str(record.get("path") or "").replace("\\", "/")
    key = path.casefold()
    page = record.get("page")
    if isinstance(page, int) and page >= 1:
        key = f"{key}#{page}"
    return key


def load_gt(path: Path) -> tuple[dict[str, dict], list[str]]:
    """Đọc GT JSONL -> (index theo key, danh sách lỗi cấu trúc). Không ném exception."""
    index, issues = {}, []
    seen = {}
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as error:
                issues.append(f"dòng {number}: JSON không hợp lệ ({error})")
                continue
            record_issues = validate_record(record, number)
            if record_issues:
                issues.extend(f"dòng {number}: {issue}" for issue in record_issues)
                continue
            key = gt_key(record)
            if key in seen:
                issues.append(f"dòng {number}: trùng key '{key}' với dòng {seen[key]}")
                continue
            seen[key] = number
            index[key] = record
    return index, issues


def validate_record(record, number: int) -> list[str]:
    """Rà một record GT theo docs/ocr/ANNOTATION_FORMAT.md."""
    issues = []
    if not isinstance(record, dict):
        return ["record không phải object"]
    for field_name in GT_REQUIRED:
        if not str(record.get(field_name) or "").strip():
            issues.append(f"thiếu trường bắt buộc '{field_name}'")
    if not str(record.get("path") or "").strip():
        issues.append("thiếu 'path'")
    has_text = isinstance(record.get("transcription"), str)
    lines = record.get("lines")
    if not has_text and lines is None:
        issues.append("cần 'transcription' (string) hoặc 'lines' (array)")
    presence = record.get("text_presence")
    if presence is not None and presence not in ("has_text", "no_text"):
        issues.append("'text_presence' phải là 'has_text' hoặc 'no_text' (do người xác minh) hoặc bỏ trống")
    if has_text and not record["transcription"].strip():
        if presence != "no_text":
            issues.append("'transcription' rỗng: khai báo text_presence='no_text' (đã xác minh ảnh "
                          "không chữ) hoặc dùng lines hoặc ghi chú notes")
    if presence == "no_text" and has_text and record["transcription"].strip():
        issues.append("mâu thuẫn: text_presence='no_text' nhưng transcription khác rỗng")
    if lines is not None:
        if not isinstance(lines, list):
            issues.append("'lines' phải là array")
        else:
            orders = []
            for i, line in enumerate(lines):
                if not isinstance(line, dict) or not str(line.get("text") or "").strip():
                    issues.append(f"lines[{i}]: cần 'text' khác rỗng")
                    continue
                if "order" in line:
                    if not isinstance(line["order"], int) or line["order"] < 1:
                        issues.append(f"lines[{i}].order: cần số nguyên >= 1")
                    else:
                        orders.append(line["order"])
                for polygon_field in ("polygon",):
                    if polygon_field in line and polygon_bounds(line[polygon_field]) is None:
                        issues.append(f"lines[{i}].{polygon_field}: cần >= 3 điểm [x,y]")
                if "box" in line:
                    box = line["box"]
                    if (not isinstance(box, list) or len(box) != 4
                            or not all(isinstance(v, (int, float)) for v in box)
                            or box[0] >= box[2] or box[1] >= box[3]):
                        issues.append(f"lines[{i}].box: cần [x1,y1,x2,y2] với x1<x2, y1<y2")
            if orders and len(set(orders)) != len(orders):
                issues.append("lines[].order trùng nhau")
    sha = record.get("sha256")
    if sha and not (isinstance(sha, str) and len(sha) == 64
                    and all(c in "0123456789abcdef" for c in sha)):
        issues.append("'sha256' phải là hex 64 ký tự thường hoặc bỏ trống")
    if "page" in record and (not isinstance(record["page"], int) or isinstance(record["page"], bool)
                             or record["page"] < 1):
        issues.append("'page' phải là số nguyên >= 1 (dành cho trang PDF)")
    for field_name in ("difficulty", "protected_terms"):
        value = record.get(field_name)
        if value is not None and (not isinstance(value, list) or not all(isinstance(v, str) for v in value)):
            issues.append(f"'{field_name}' phải là array string hoặc bỏ trống")
    occluded = record.get("occluded")
    if occluded is not None:
        if not isinstance(occluded, list):
            issues.append("'occluded' phải là array")
        else:
            for i, entry in enumerate(occluded):
                if not isinstance(entry, dict) or polygon_bounds(entry.get("polygon")) is None:
                    issues.append(f"occluded[{i}]: cần 'polygon' >= 3 điểm [x,y]")
    return issues


def validate_gt_file(path: Path, images_root: Path | None = None) -> list[str]:
    """Rà toàn bộ file GT + (tuỳ chọn) hash/kích thước so với ảnh thật."""
    issues = []
    index, structural = load_gt(path)
    issues.extend(structural)
    if images_root is None:
        return issues
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            target = Path(str(record.get("path") or ""))
            if not target.is_absolute():
                target = images_root / target
            if not target.is_file():
                issues.append(f"dòng {number}: không thấy tệp ảnh '{target}'")
                continue
            sha = record.get("sha256")
            if sha:
                actual = hashlib.sha256(target.read_bytes()).hexdigest()
                if actual != sha:
                    issues.append(f"dòng {number}: sha256 lệch (kỳ vọng {sha}, thực {actual}) — ảnh đã đổi")
            issues.extend(_bounds_issues(record, target, number))
    return issues


def _bounds_issues(record: dict, target: Path, number: int) -> list[str]:
    """Polygon ngoài khung ảnh (cần PIL; bỏ qua nếu không đọc được ảnh)."""
    try:
        from PIL import Image
        with Image.open(target) as image:
            width, height = image.size
    except Exception:
        return []
    out = []
    for i, line in enumerate(record.get("lines") or []):
        for polygon_field in ("polygon",):
            bounds = polygon_bounds(line.get(polygon_field)) if isinstance(line, dict) else None
            if bounds and (bounds[0] < 0 or bounds[1] < 0 or bounds[2] > width or bounds[3] > height):
                out.append(f"dòng {number}: lines[{i}].{polygon_field} vượt khung ảnh {width}x{height}")
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------- runner

@dataclass
class Item:
    key: str
    path: Path
    kind: str          # "image" | "pdf_page"
    page: int | None = None
    sha256: str | None = None


def collect_items(source: Path, include_pdf: bool, exts: set[str], limit: int) -> list[Item]:
    """Danh sách mục xác định, sắp xếp tất định theo key (resume/determinism).

    Key mục = đường dẫn tương đối posix (so với thư mục nguồn; bằng tên tệp nếu
    nguồn là một tệp) viết thường — trùng quy ước khóa GT trong ANNOTATION_FORMAT.
    """
    if source.is_file():
        files = [(source, source.name)]
    else:
        files = sorted(((p, p.relative_to(source).as_posix()) for p in source.rglob("*")
                         if p.is_file() and p.suffix.lower() in (exts | (PDF_EXTS if include_pdf else set()))),
                       key=lambda entry: entry[1].casefold())
    items = []
    for path, rel in files:
        if limit and len(items) >= limit:
            break
        if path.suffix.lower() in PDF_EXTS and include_pdf:
            for page in pdf_pages(path):
                if limit and len(items) >= limit:
                    break
                items.append(Item(key=f"{rel.casefold()}#{page}", path=path, kind="pdf_page", page=page))
        elif path.suffix.lower() in exts:
            items.append(Item(key=rel.casefold(), path=path, kind="image"))
    items.sort(key=lambda item: (item.kind, item.key, item.page or 0))
    return items[:limit] if limit else items


def pdf_pages(path: Path) -> list[int]:
    """Số các trang scan (không chữ nhúng) — trang chữ nhúng không qua OCR trong production."""
    import pymupdf
    pages = []
    with pymupdf.open(path) as doc:
        for index, page in enumerate(doc):
            if not page.get_text("text").strip():
                pages.append(index + 1)
    return pages


def resolve_tesseract(choice: str, override) -> Path | None:
    """'auto'/'none'/đường dẫn -> Path hoặc None; theo logic find_tesseract của OCR cũ."""
    if override:
        override = Path(override)
        return override if override.is_file() else None
    if choice == "none":
        return None
    from core.ocr.tesseract_engine import find_tesseract
    return find_tesseract()


def build_engine(cfg: dict, log=print):
    """Dựng OCR + (tuỳ chọn) LLM fixer theo cfg đã giải quyết; đặt env tất định."""
    for flag, enabled in zip(ENV_FLAGS, (cfg["regions"], cfg["ensemble"], cfg["no_marks"], cfg["hybrid"])):
        os.environ[flag] = "1" if enabled else "0"
    from core.ocr.ocr_router import open_ocr
    tesseract = resolve_tesseract(cfg["tesseract"], cfg.get("tesseract_override"))
    ocr = open_ocr("paddle", cfg["min_confidence"], cfg["device"],
                   tesseract_path=tesseract, tesseract_languages=cfg["tesseract_languages"],
                   ensemble=cfg["ensemble"], regions=cfg["regions"], no_marks=cfg["no_marks"])
    effective = {"ensemble_attached": ocr.ensemble_readers is not None,
                 "hybrid_attached": ocr.hybrid is not None,
                 "tesseract_attached": ocr.pdf_reader is not None,
                 "regions_enabled": bool(ocr.regions), "no_marks": bool(ocr.no_marks)}
    fixer = None
    if cfg["llm"]:
        from core.ai.ocr_diacritic import DiacriticFixer
        audit = cfg.get("llm_audit_path")
        fixer = DiacriticFixer(cfg["llm_model"], audit_path=Path(audit) if audit else None,
                               limit=cfg.get("llm_limit", 0))
        effective["llm_model"] = cfg["llm_model"]
    return ocr, fixer, effective


def ocr_rows(ocr, item: Item, methods: list[str]):
    """Gọi đúng seam công khai; trả (rows, method). PDF: chọn kết quả dài nhất như pdf_reader."""
    if item.kind == "image":
        return ocr.image(item.path), "image"
    import pymupdf
    best, best_method = [], None
    with pymupdf.open(item.path) as doc:
        page = doc[item.page - 1]
        for method in methods:
            reader = getattr(ocr, method, None)
            if reader is None:
                continue
            found = list(reader(page))
            if sum(len(z.get("content") or "") for z in found) > sum(len(z.get("content") or "") for z in best):
                best, best_method = found, method
    return best, best_method or "none"


def load_completed(per_image: Path, retry_errors: bool) -> set[str]:
    """Key đã xong trong per_image.jsonl (resume). mặc định tính cả lỗi; --retry-errors bỏ qua."""
    done = set()
    if not per_image.is_file():
        return done
    with per_image.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("status") == "error" and retry_errors:
                continue
            if record.get("key"):
                done.add(record["key"])
    return done


def load_per_image(path: Path) -> list[dict]:
    """per_image.jsonl -> danh sách record; trùng key (chạy lại với --retry-errors) thì bản ghi sau thắng."""
    order: list[str] = []
    records: dict[str, dict] = {}
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            key = str(record.get("key") or f"<dòng-{len(order)}>")
            if key not in records:
                order.append(key)
            records[key] = record
    return [records[key] for key in order]


def run_benchmark(items: list[Item], ocr, fixer, out_dir: Path, methods: list[str],
                  retry_errors: bool = False, log=print) -> list[dict]:
    """Xử lý từng mục, cách ly lỗi, ghi per_image/raw_ocr/errors theo kiểu append (crash-safe)."""
    per_image_path = out_dir / "per_image.jsonl"
    raw_path = out_dir / "raw_ocr.jsonl"
    errors_path = out_dir / "errors.jsonl"
    done = load_completed(per_image_path, retry_errors=retry_errors)
    stats = []
    first_processed = True
    with per_image_path.open("a", encoding="utf-8") as stats_f, \
            raw_path.open("a", encoding="utf-8") as raw_f, \
            errors_path.open("a", encoding="utf-8") as errors_f:
        for number, item in enumerate(items, 1):
            if item.key in done:
                continue
            record = {"key": item.key, "kind": item.kind, "path": str(item.path),
                      "page": item.page, "status": "ok", "rows": 0, "seconds": 0.0,
                      "cold": first_processed, "degradations": [],
                      "warnings": [], "rss_mb": current_rss_mb()}
            first_processed = False
            rows, method = [], None
            try:
                started = time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    rows, method = ocr_rows(ocr, item, methods)
                    if method == "none":
                        record["degradations"].append("pdf_method_none:no_reader")
                    if fixer is not None and item.kind == "image" and rows:
                        native_emf = bool(rows) and (rows[0].get("provenance") or {}).get("stage") == "emf_text"
                        if native_emf:
                            # Chữ EMF native là vector có sẵn — bỏ lượt LLM (giống image_reader).
                            record["degradations"].append("llm_skipped:native_emf")
                        else:
                            try:
                                from core.ai.ocr_diacritic import fix_image
                                rows, _llm_stats = fix_image(fixer, item.path, rows)
                                record["llm"] = _llm_stats
                            except Exception as error:
                                # LLM lỗi không được giết kết quả OCR (fidelity với image_reader).
                                record["llm_error"] = f"{type(error).__name__}: {error}"
                                record["degradations"].append("llm_error")
                record["seconds"] = round(time.perf_counter() - started, 3)
                record["method"] = method
                record["rows"] = len(rows)
                if not rows:
                    record["degradations"].append("empty_output")
                record["warnings"] = [f"{w.category.__name__}: {w.message}" for w in caught][:50]
                for row in rows:
                    raw_f.write(json.dumps({"key": item.key, "file": str(item.path),
                                            "page": item.page, "row": row}, ensure_ascii=False) + "\n")
            except Exception as error:
                record.update(status="error", error=f"{type(error).__name__}: {error}")
                errors_f.write(json.dumps({"key": item.key, "path": str(item.path), "page": item.page,
                                           "error": f"{type(error).__name__}: {error}",
                                           "traceback": traceback.format_exc(limit=5)},
                                          ensure_ascii=False) + "\n")
                log(f"[{number}/{len(items)}] LỖI | {item.key} | {record['error']}")
            record["rss_mb"] = current_rss_mb()
            stats_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            stats_f.flush()
            raw_f.flush()
            errors_f.flush()
            stats.append(record)
            log(f"[{number}/{len(items)}] {record['status']} | {item.key} | {record['rows']} dòng | "
                f"{record['seconds']}s" + (f" | cảnh báo {len(record['warnings'])}" if record["warnings"] else ""))
    return stats


# ---------------------------------------------------------------- evaluate

def rows_text(rows: list[dict]) -> str:
    return "\n".join(str(row.get("content") or "") for row in rows if isinstance(row.get("content"), str))


def item_category(record: dict, rows: list[dict] | None) -> str:
    """Phân loại mục cho báo cáo latency: 'pdf_ocr' | 'native_text' | 'raster_ocr'.

    Mục có dòng: kết luận từ provenance.stage (chỉ emf_text => native). Mục rỗng:
    seam công khai không cho biết vì sao rỗng, nên suy luận theo đuôi tệp (.emf
    thường là native text) — đây là GÁN NHÃN SUY LUẬN, ghi rõ trong metrics.
    """
    if record.get("kind") == "pdf_page":
        return "pdf_ocr"
    stages = {(row.get("provenance") or {}).get("stage") for row in rows or []}
    if stages and stages <= {"emf_text"}:
        return "native_text"
    if not stages and str(record.get("path") or "").lower().endswith(".emf"):
        return "native_text"
    return "raster_ocr"


def predicted_boxes(rows: list[dict]) -> list[list[float]]:
    boxes = []
    for row in rows:
        meta = row.get("provenance") or {}
        if meta.get("stage") != "ocr":
            continue
        box = meta.get("bbox")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            boxes.append([float(v) for v in box])
    return boxes


def gt_boxes(record: dict) -> list[list[float]]:
    boxes = []
    for line in record.get("lines") or []:
        if not isinstance(line, dict):
            continue
        box = line.get("box")
        bounds = ([float(v) for v in box] if isinstance(box, list) and len(box) == 4
                  else polygon_bounds(line.get("polygon")))
        if bounds:
            boxes.append(bounds)
    return boxes


def gt_reference(record: dict) -> str:
    if isinstance(record.get("transcription"), str) and record["transcription"].strip():
        return record["transcription"]
    return "\n".join(str(line.get("text") or "") for line in record.get("lines") or [])


def evaluate(per_image: list[dict], raw_by_key: dict[str, list[dict]],
             gt_index: dict[str, dict] | None, iou_threshold=0.5) -> dict:
    """Tổng hợp metrics. Không có GT => accuracy null + lý do; không bao giờ là 0."""
    total = len(per_image)
    failed = sum(1 for r in per_image if r.get("status") == "error")
    succeeded = [r for r in per_image if r.get("status") != "error"]
    empty = sum(1 for r in succeeded if not r.get("rows"))
    def timed(records):
        return latency_stats([r["seconds"] for r in records
                              if isinstance(r.get("seconds"), (int, float))])

    latencies = timed(succeeded)
    warm = timed([r for r in succeeded if not r.get("cold")])
    gpu = gpu_memory_stats()
    rss_samples = [r["rss_mb"] for r in per_image if isinstance(r.get("rss_mb"), (int, float))]
    metrics = {
        "harness": HARNESS_VERSION,
        "counts": {"items": total, "succeeded": len(succeeded), "failed": failed,
                   "empty_output": empty, "gt_annotated": 0, "gt_without_result": 0},
        "rates": {"failure_rate": round(failed / total, 4) if total else None,
                  "empty_output_rate": round(empty / len(succeeded), 4) if succeeded else None},
        "latency_seconds": latencies,
        "latency_warm_seconds": warm,
        "latency_note": ("chỉ mục thành công; 'latency_warm_seconds' loại mục đầu tiên của mỗi lần "
                         "khởi động tiến trình (cold=True trong per_image.jsonl); thời gian nạp model "
                         "nằm riêng ở run_config.json:engine_init"),
        "memory": {"peak_rss_mb": peak_rss_mb(),
                   "observed_max_rss_mb": round(max(rss_samples), 1) if rss_samples else None,
                   "rss_samples": len(rss_samples),
                   "memory_note": ("peak_rss_mb là đỉnh tiến trình do OS ghi nhận (None nếu không đọc "
                                   "được); observed_max_rss_mb là CỰC ĐẠI CÁC MẪU per-item, không phải "
                                   "đỉnh tiến trình; max_*_mb GPU là đỉnh do paddle ghi nhận, "
                                   "process_nvidia_smi_mb là mẫu tại thời điểm gọi"),
                   "gpu": gpu,
                   "gpu_note": None if gpu else "paddle/CUDA không khả dụng trong tiến trình chấm"},
        "accuracy": {"available": False},
    }
    cat_counts = {"raster_ocr": 0, "native_text": 0, "pdf_ocr": 0}
    cat_seconds: dict[str, list[float]] = {"raster_ocr": [], "native_text": [], "pdf_ocr": []}
    for r in per_image:
        cat_counts[item_category(r, raw_by_key.get(r.get("key")))] += 1
    for r in succeeded:
        if isinstance(r.get("seconds"), (int, float)):
            cat_seconds[item_category(r, raw_by_key.get(r.get("key")))].append(r["seconds"])
    metrics["counts"]["by_category"] = cat_counts
    metrics["latency_by_category"] = {
        "overall": latency_stats([r["seconds"] for r in succeeded
                                  if isinstance(r.get("seconds"), (int, float))]),
        "raster_ocr": latency_stats(cat_seconds["raster_ocr"]),
        "native_text": latency_stats(cat_seconds["native_text"]),
        "pdf_ocr": latency_stats(cat_seconds["pdf_ocr"]),
    }
    metrics["category_note"] = ("overall = toàn bộ mục chuyển đổi; raster_ocr/native_text/pdf_ocr "
                                "là các loại rời nhau (không cộng với overall). Mục empty-output "
                                "được phân loại theo đuôi tệp (xem item_category) — nhãn suy luận, "
                                "không phải bằng chứng provenance. Percentile theo nearest-rank: "
                                "chỉ số ceil(q*n)-1; với n nhỏ p90/p95 hội tụ về giá trị lớn nhất.")
    if not gt_index:
        metrics["accuracy"] = {"available": False,
                               "reason": "không có ground truth — metric chính xác là null, không phải 0 lỗi"}
        return metrics

    cer_s, cer_i, wer_s = [], [], []
    cer_dist_s = cer_len_s = cer_dist_i = cer_len_i = 0
    wer_dist = wer_len = 0
    matches, protected_hit, protected_total = [], 0, 0
    det_tp = det_fp = det_fn = 0
    det_images = 0
    for key, record in sorted(gt_index.items()):
        rows = raw_by_key.get(key)
        if rows is None:
            metrics["counts"]["gt_without_result"] += 1
            continue
        metrics["counts"]["gt_annotated"] += 1
        ref = normalize_text(gt_reference(record))
        hyp = rows_text(rows)
        if ref:
            matches.append(exact_match(ref, hyp))
            c = cer(ref, hyp)
            if c is not None:
                cer_s.append(c)
                cer_dist_s += edit_distance(normalize_text(ref), normalize_text(hyp))
                cer_len_s += len(normalize_text(ref))
            fold_ref, fold_hyp = fold_diacritics(ref), fold_diacritics(hyp)
            if fold_ref:
                cer_i.append(edit_distance(fold_ref, fold_hyp) / len(fold_ref))
                cer_dist_i += edit_distance(fold_ref, fold_hyp)
                cer_len_i += len(fold_ref)
            ref_words, hyp_words = ref.split(), normalize_text(hyp).split()
            if ref_words:
                wer_s.append(_wer_dp(ref_words, hyp_words) / len(ref_words))
                wer_dist += _wer_dp(ref_words, hyp_words)
                wer_len += len(ref_words)
        for term in record.get("protected_terms") or []:
            protected_total += 1
            if fold_diacritics(term) and fold_diacritics(term) in fold_diacritics(hyp):
                protected_hit += 1
        boxes = gt_boxes(record)
        if boxes:
            occluded = [polygon_bounds(entry.get("polygon")) for entry in record.get("occluded") or []
                        if isinstance(entry, dict)]
            keep = []
            for box in boxes:
                center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                if any(b and b[0] <= center[0] <= b[2] and b[1] <= center[1] <= b[3] for b in occluded):
                    continue
                keep.append(box)
            tp, fp, fn = match_boxes(predicted_boxes(rows), keep, iou_threshold)
            det_tp += tp
            det_fp += fp
            det_fn += fn
            det_images += 1

    annotated = metrics["counts"]["gt_annotated"]
    accuracy = {
        "available": annotated > 0,
        "reason": None if annotated else "có file GT nhưng không mục nào khớp kết quả chạy",
        "items_scored": annotated,
        "cer_diacritic_sensitive": round(cer_dist_s / cer_len_s, 4) if cer_len_s else None,
        "cer_diacritic_sensitive_per_image_mean": round(statistics.fmean(cer_s), 4) if cer_s else None,
        "cer_diacritic_insensitive": round(cer_dist_i / cer_len_i, 4) if cer_len_i else None,
        "cer_diacritic_insensitive_per_image_mean": round(statistics.fmean(cer_i), 4) if cer_i else None,
        "wer": round(wer_dist / wer_len, 4) if wer_len else None,
        "wer_per_image_mean": round(statistics.fmean(wer_s), 4) if wer_s else None,
        "exact_match_rate": round(sum(matches) / len(matches), 4) if matches else None,
        "protected_term_recall": round(protected_hit / protected_total, 4) if protected_total else None,
        "detection": None,
    }
    if det_images:
        accuracy["detection"] = {
            "iou_threshold": iou_threshold,
            "images_with_boxes": det_images,
            "precision": round(det_tp / (det_tp + det_fp), 4) if det_tp + det_fp else None,
            "recall": round(det_tp / (det_tp + det_fn), 4) if det_tp + det_fn else None,
            "true_positives": det_tp, "false_positives": det_fp, "false_negatives": det_fn,
        }
    else:
        accuracy["detection"] = None
        accuracy["detection_reason"] = "không có GT polygon/box nào để chấm detection"

    # Text-presence: chỉ tính mục có text_presence do NGƯỜI xác minh trong GT.
    # 'unverified' = thiếu/chưa gán nhãn — tách bạch với 'no_text' đã xác minh.
    key_to_record = {r.get("key"): r for r in per_image}
    tp = fp = fn = tn = 0
    presence_unverified = presence_no_result = 0
    for key, record in sorted(gt_index.items()):
        label = record.get("text_presence")
        if label not in ("has_text", "no_text"):
            presence_unverified += 1
            continue
        rec = key_to_record.get(key)
        if rec is None or rec.get("status") == "error":
            presence_no_result += 1
            continue
        predicted = bool(rec.get("rows"))
        if label == "has_text":
            if predicted:
                tp += 1
            else:
                fn += 1
        else:
            if predicted:
                fp += 1
            else:
                tn += 1
    accuracy["text_presence"] = {
        "verified_items": tp + fp + fn + tn,
        "unverified_items": presence_unverified,
        "no_result_items": presence_no_result,
        "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "true_negatives": tn,
        "precision": round(tp / (tp + fp), 4) if tp + fp else None,
        "recall": round(tp / (tp + fn), 4) if tp + fn else None,
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else None,
        "false_positive_rate_on_no_text": round(fp / (fp + tn), 4) if fp + tn else None,
        "empty_output_rate_on_has_text": round(fn / (tp + fn), 4) if tp + fn else None,
        "note": ("prediction = OCR trả >= 1 dòng cho mục đó; chỉ mục có text_presence được người "
                 "xác minh mới tính; mục chưa gán nhãn nằm ở unverified_items, không suy đoán"),
    }
    metrics["accuracy"] = accuracy
    return metrics


# --------------------------------------------------------------- artifacts

def collect_environment(cfg: dict, tesseract: Path | None) -> dict:
    import importlib.metadata as md
    packages = {}
    for name in ("paddleocr", "paddlepaddle", "paddlepaddle-gpu", "paddlex", "Pillow", "numpy",
                 "opencv-python", "opencv-python-headless", "opencv-contrib-python", "PyMuPDF",
                 "pyvips", "torch", "vietocr"):
        try:
            packages[name] = md.version(name)
        except md.PackageNotFoundError:
            packages[name] = None
    tesseract_version = None
    if tesseract:
        try:
            result = subprocess.run([str(tesseract), "--version"], capture_output=True,
                                    text=True, timeout=15, encoding="utf-8", errors="replace")
            tesseract_version = (result.stdout or result.stderr or "").splitlines()[:2]
        except (OSError, subprocess.SubprocessError):
            tesseract_version = None
    git_head = None
    git_status = None
    try:
        git_head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, timeout=10).stdout.strip() or None
        branch = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip() or None
        porcelain = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                                   capture_output=True, text=True, timeout=15).stdout.splitlines()
        git_status = {"branch": branch, "dirty_files": len(porcelain), "sample": porcelain[:20]}
    except (OSError, subprocess.SubprocessError):
        pass
    gpu_name = None
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                                 "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            gpu_name = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    checkpoints = {"tesseract_languages": cfg.get("tesseract_languages"),
                   "llm_model": cfg.get("llm_model") if cfg.get("llm") else None,
                   "vietocr_weights_env": os.environ.get("SILVER_VIETOCR_WEIGHTS") or "default"}
    try:
        from core.ocr.paddle_engine import PADDLE_DETECTOR, PADDLE_RECOGNIZER, PADDLE_SERVER_REC
        checkpoints["paddle"] = {"detector": PADDLE_DETECTOR, "recognizer": PADDLE_RECOGNIZER,
                                 "ensemble_recognizer": PADDLE_SERVER_REC}
    except Exception:
        checkpoints["paddle"] = None
    return {"python": sys.version, "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "packages": packages, "tesseract": str(tesseract) if tesseract else None,
            "tesseract_version": tesseract_version, "git_head": git_head,
            "git_status": git_status, "gpu": gpu_name, "device_requested": cfg.get("device"),
            "model_checkpoints": checkpoints,
            "env_flags": {flag: os.environ.get(flag) for flag in ENV_FLAGS},
            "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_summary(out_dir: Path, cfg: dict, metrics: dict, extra: dict | None = None) -> None:
    acc = metrics["accuracy"]
    lat = metrics["latency_seconds"]
    counts = metrics["counts"]
    lines = [
        f"# Benchmark OCR — {out_dir.name}",
        "",
        f"- Harness: {HARNESS_VERSION} · ngày {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Preset: `{cfg.get('preset', '?')}` · device `{cfg.get('device', '?')}` · min-confidence `{cfg.get('min_confidence', '?')}`",
        f"- Nguồn: `{cfg.get('source', '?')}` · mục: {counts['items']}",
        "",
        "## Kết quả chạy",
        "",
        "| Chỉ số | Giá trị |",
        "|---|---|",
        f"| Thành công / lỗi | {counts['succeeded']} / {counts['failed']} |",
        f"| Failure rate | {metrics['rates']['failure_rate']} |",
        f"| Empty-output rate | {metrics['rates']['empty_output_rate']} |",
        f"| Cold-start engine init (s) | {(metrics.get('engine_init') or {}).get('seconds', 'n/a (chấm lại)')} |",
        f"| Latency mean/median/p90/p95 (s, mục thành công) | "
        f"{lat['mean']} / {lat['median']} / {lat['p90']} / {lat['p95']} (n={lat['n']}) |",
        f"| Latency warm mean/median/p95 (s, bỏ mục cold đầu tiến trình) | "
        f"{metrics['latency_warm_seconds']['mean']} / {metrics['latency_warm_seconds']['median']} / "
        f"{metrics['latency_warm_seconds']['p95']} (n={metrics['latency_warm_seconds']['n']}) |",
        f"| RAM: đỉnh OS / cực đại mẫu RSS (MB) | "
        f"{metrics['memory'].get('peak_rss_mb')} / {metrics['memory'].get('observed_max_rss_mb')} "
        f"(n mẫu={metrics['memory'].get('rss_samples')}) |",
        f"| GPU | {metrics['memory']['gpu'] or metrics['memory']['gpu_note']} |",
        "",
        "## Latency theo loại mục",
        "",
        "| Loại | n | mean | median | p95 (s) |",
        "|---|---|---|---|---|",
    ]
    by_cat = metrics.get("latency_by_category") or {}
    for cat, label in (("raster_ocr", "Raster (OCR ảnh)"), ("native_text", "Native text (EMF)"),
                       ("pdf_ocr", "Trang PDF")):
        stat = by_cat.get(cat) or {}
        if stat.get("n"):
            lines.append(f"| {label} | {stat['n']} | {stat['mean']} | {stat['median']} | {stat['p95']} |")
    if by_cat:
        lines += ["", f"> {metrics.get('category_note', '')}", ""]
    lines += ["## Độ chính xác", ""]
    if not acc.get("available"):
        lines += [f"**Không chấm được**: {acc.get('reason')}", "",
                  "CER/WER/exact-match là null — thiếu ground truth, không phải 0 lỗi.", ""]
    else:
        lines += [
            "| Metric | Giá trị |",
            "|---|---|",
            f"| CER (có dấu) | {acc['cer_diacritic_sensitive']} |",
            f"| CER (bỏ dấu) | {acc['cer_diacritic_insensitive']} |",
            f"| WER | {acc['wer']} |",
            f"| Exact match | {acc['exact_match_rate']} ({acc['items_scored']} mục) |",
            f"| Protected-term recall | {acc['protected_term_recall']} |",
            f"| Detection P/R (IoU≥{acc['detection']['iou_threshold'] if acc['detection'] else 0.5}) | "
            f"{acc['detection']['precision'] if acc['detection'] else 'null'} / "
            f"{acc['detection']['recall'] if acc['detection'] else 'null'} |",
            "",
        ]
        presence = acc.get("text_presence")
        if presence:
            lines += [
                "## Có chữ / không chữ (chỉ mục đã người xác minh)",
                "",
                "| Chỉ số | Giá trị |",
                "|---|---|",
                f"| Đã xác minh / chưa gán nhãn / không có kết quả | "
                f"{presence['verified_items']} / {presence['unverified_items']} / {presence['no_result_items']} |",
                f"| TP / FP / FN / TN | "
                f"{presence['true_positives']} / {presence['false_positives']} / "
                f"{presence['false_negatives']} / {presence['true_negatives']} |",
                f"| Precision / Recall / F1 | {presence['precision']} / {presence['recall']} / {presence['f1']} |",
                f"| FPR trên ảnh không chữ | {presence['false_positive_rate_on_no_text']} |",
                f"| Empty-output rate trên ảnh có chữ | {presence['empty_output_rate_on_has_text']} |",
                "",
                f"> {presence['note']}", "",
            ]
    if extra:
        lines += ["## Ghi chú thêm", ""] + [f"- {note}" for note in extra] + [""]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------- CLI

def resolve_config(args) -> dict:
    preset = dict(PRESETS[args.preset])
    cfg = {"preset": args.preset,
           "device": args.device or ("cpu"),
           "min_confidence": args.min_confidence,
           "tesseract": preset["tesseract"],
           "tesseract_override": str(args.tesseract) if args.tesseract else None,
           "tesseract_languages": args.tesseract_languages,
           "regions": preset["regions"] if args.regions is None else args.regions,
           "ensemble": preset["ensemble"] if args.ensemble is None else args.ensemble,
           "no_marks": preset["no_marks"] if args.marks is None else (not args.marks),
           "hybrid": preset["hybrid"],
           "llm": preset["llm"] if not args.no_llm else False,
           "llm_model": args.llm_model,
           "llm_limit": args.llm_limit,
           "pdf_methods": args.pdf_methods,
           "include_pdf": args.include_pdf,
           "iou_threshold": args.iou_threshold,
            "source": str(args.source),
            "exts": sorted(args.exts)}
    # device: GUI mặc định CPU (combo đầu tiên) — không truyền --device thì ghi rõ cpu để tái lập.
    return cfg


def cmd_run(args) -> int:
    cfg = resolve_config(args)
    source = Path(args.source)
    if not source.exists():
        print(f"Không thấy nguồn: {source}")
        return 2
    out_dir = Path(args.out) if args.out else REPO_ROOT / "data" / "benchmarks" / \
        f"{args.name or 'bench'}-{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    items = collect_items(source, cfg["include_pdf"], set(cfg["exts"]), args.limit)
    selection = None
    if args.keys_file:
        keys_file = Path(args.keys_file)
        data = json.loads(keys_file.read_text(encoding="utf-8"))
        wanted = {str(k).casefold() for k in (data.get("keys") if isinstance(data, dict) else data)}
        before = len(items)
        items = [item for item in items if item.key in wanted]
        missing = wanted - {item.key for item in items}
        selection = {"keys_file": str(keys_file),
                     "keys_file_sha256": sha256_file(keys_file),
                     "matched": len(items), "of": before,
                     "missing_keys": sorted(missing)}
        if not items:
            print(f"Không mục nào khớp {keys_file} trong {source}")
            return 2
    if not items:
        print(f"Không có mục nào trong {source}")
        return 2

    gt_index, gt_issues = ({}, [])
    if args.gt:
        gt_path = Path(args.gt)
        gt_index, gt_issues = load_gt(gt_path)
        for issue in gt_issues:
            print(f"GT: {issue}")

    tesseract = resolve_tesseract(cfg["tesseract"], cfg["tesseract_override"])
    cfg["tesseract_resolved"] = str(tesseract) if tesseract else None
    if cfg["llm"]:
        cfg["llm_audit_path"] = str(out_dir / "llm_audit.jsonl")

    # Chặn resume trộn kết quả: cấu hình hoặc dataset (manifest) khác artifact cũ
    # thì phải dừng, trừ khi người chạy chủ đích --resume-force.
    prev_config_file = out_dir / "run_config.json"
    if prev_config_file.is_file() and not args.resume_force:
        try:
            prev = json.loads(prev_config_file.read_text(encoding="utf-8"))
        except ValueError:
            prev = None
        if isinstance(prev, dict) and isinstance(prev.get("config"), dict):
            compare = ("preset", "device", "min_confidence", "regions", "ensemble", "no_marks",
                       "hybrid", "llm", "llm_model", "tesseract_resolved", "tesseract_languages",
                       "include_pdf", "pdf_methods", "exts", "source")
            diffs = [key for key in compare if prev["config"].get(key) != cfg.get(key)]
            prev_sha = (prev.get("selection") or {}).get("keys_file_sha256")
            new_sha = sha256_file(Path(args.keys_file)) if args.keys_file else None
            if prev_sha != new_sha:
                diffs.append("dataset(keys_file sha256)")
            if diffs:
                print(f"Cấu hình/dataset KHÁC artifact có sẵn trong {out_dir}: {', '.join(diffs)}")
                print("Resume sẽ trộn kết quả không tương thích. Chọn --out mới, hoặc --resume-force nếu chủ đích.")
                return 3

    run_config = {"harness": HARNESS_VERSION, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "config": cfg, "items": len(items),
                  "selection": selection,
                  "gt": {"path": str(args.gt), "sha256": sha256_file(Path(args.gt)),
                         "records": len(gt_index), "issues": gt_issues} if args.gt else None,
                  "resume": {"skipped_already_done": len(load_completed(out_dir / "per_image.jsonl",
                                                                        args.retry_errors))}}
    write_json(out_dir / "run_config.json", run_config)

    print(f"Benchmark {HARNESS_VERSION} | preset {cfg['preset']} | {len(items)} mục | {out_dir}", flush=True)
    t_init = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ocr, fixer, effective = build_engine(cfg, log=print)
    engine_init = {"seconds": round(time.perf_counter() - t_init, 2),
                   "note": ("cold-start: nạp model + ráp engine trong tiến trình này; "
                            "KHÔNG tính vào latency từng mục")}
    engine_warnings = [f"{w.category.__name__}: {w.message}" for w in caught]
    # environment.json ghi sau build_engine để env_flags phản ánh giá trị thực của run
    write_json(out_dir / "environment.json", collect_environment(cfg, tesseract))
    run_config.update(effective_features=effective, engine_init=engine_init,
                      engine_warnings=engine_warnings)
    write_json(out_dir / "run_config.json", run_config)

    per_image_before = load_completed(out_dir / "per_image.jsonl", args.retry_errors)
    todo = [item for item in items if item.key not in per_image_before]
    print(f"Bỏ qua {len(items) - len(todo)} mục đã có kết quả; chạy {len(todo)} mục", flush=True)
    run_benchmark(todo, ocr, fixer, out_dir, cfg["pdf_methods"], retry_errors=args.retry_errors)

    per_image = load_per_image(out_dir / "per_image.jsonl")
    raw_by_key: dict[str, list[dict]] = {}
    raw_file = out_dir / "raw_ocr.jsonl"
    if raw_file.is_file():
        for line in raw_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            raw_by_key.setdefault(entry["key"], []).append(entry["row"])
    metrics = evaluate(per_image, raw_by_key, gt_index or None, cfg["iou_threshold"])
    metrics["engine_init"] = engine_init
    # Resume không chạy mục mới: memory/GPU là số cấp tiến trình, không đo lại được
    # — giữ khối memory của metrics.json trước nếu có (cùng nguyên tắc cmd_evaluate).
    if not todo and (out_dir / "metrics.json").is_file():
        try:
            prev_metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
            if isinstance(prev_metrics.get("memory"), dict):
                metrics["memory"] = prev_metrics["memory"]
        except ValueError:
            pass
    metrics["config"] = {k: cfg[k] for k in ("preset", "device", "min_confidence", "regions", "ensemble",
                                             "no_marks", "hybrid", "llm", "llm_model", "tesseract_resolved")}
    write_json(out_dir / "metrics.json", metrics)
    extra = []
    if engine_warnings:
        extra.append(f"Engine build có {len(engine_warnings)} cảnh báo/skip — xem run_config.json:engine_warnings")
    if args.gt and gt_issues:
        extra.append(f"GT có {len(gt_issues)} vấn đề cấu trúc — xem run_config.json")
    if args.gt:
        missing = [k for k in gt_index if k not in raw_by_key]
        if missing:
            extra.append(f"{len(missing)} mục GT không có kết quả trong run này (limit/chưa chạy)")
    write_summary(out_dir, cfg, metrics, extra)
    run_config["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    run_config["metrics_path"] = str(out_dir / "metrics.json")
    write_json(out_dir / "run_config.json", run_config)
    print(f"Xong: {out_dir.resolve()}")
    return 0


def cmd_evaluate(args) -> int:
    run_dir = Path(args.run)
    if not (run_dir / "per_image.jsonl").is_file():
        print(f"Không thấy kết quả chạy trong {run_dir} (cần per_image.jsonl)")
        return 2
    per_image = load_per_image(run_dir / "per_image.jsonl")
    raw_by_key: dict[str, list[dict]] = {}
    raw_file = run_dir / "raw_ocr.jsonl"
    if raw_file.is_file():
        for line in raw_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            raw_by_key.setdefault(entry["key"], []).append(entry["row"])
    gt_index, issues = ({}, [])
    if args.gt:
        gt_index, issues = load_gt(Path(args.gt))
        for issue in issues:
            print(f"GT: {issue}")
    run_config_path = run_dir / "run_config.json"
    cfg = json.loads(run_config_path.read_text(encoding="utf-8"))["config"] if run_config_path.is_file() else {"preset": "?"}
    metrics = evaluate(per_image, raw_by_key, gt_index or None, args.iou_threshold)
    # Memory/GPU phải đo trong tiến trình chạy OCR; chấm lại ở tiến trình khác
    # sẽ đọc được 0 — giữ nguyên khối memory của metrics.json cũ nếu có.
    prev_metrics = run_dir / "metrics.json"
    if prev_metrics.is_file():
        try:
            prev = json.loads(prev_metrics.read_text(encoding="utf-8"))
            if isinstance(prev.get("memory"), dict):
                metrics["memory"] = prev["memory"]
        except ValueError:
            pass
    metrics["config"] = cfg
    target = Path(args.out) if args.out else run_dir / "metrics.json"
    write_json(target, metrics)
    write_summary(run_dir, cfg, metrics)
    print(f"Metrics: {target.resolve()}")
    return 0


def cmd_select(args) -> int:
    """Chọn mẫu tất định: N mục trải đều theo key đã sắp xếp (không ngẫu nhiên).

    Ghi manifest (key, đường dẫn, byte, sha256) để dùng lại với `run --keys-file`
    và để đối chiếu corpus không đổi giữa các lần benchmark.
    """
    source = Path(args.source)
    if not source.is_dir():
        print(f"Không thấy thư mục nguồn: {source}")
        return 2
    items = collect_items(source, False, set(IMAGE_EXTS), 0)
    n = args.count
    if len(items) <= n:
        chosen = items
    else:
        indices = sorted({round(i * (len(items) - 1) / (n - 1)) for i in range(n)} if n > 1 else {0})
        chosen = [items[i] for i in indices]
    manifest = {"source": str(source.resolve()), "method": "linspace indices over casefolded-sorted keys",
                "corpus_size": len(items), "requested": n, "selected": len(chosen),
                "selected_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "entries": [{"key": item.key, "path": str(item.path), "bytes": item.path.stat().st_size,
                             "sha256": sha256_file(item.path)} for item in chosen]}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, manifest)
    keys_out = out.with_suffix(".keys.json")
    write_json(keys_out, {"keys": [item.key for item in chosen]})
    print(f"Đã chọn {len(chosen)}/{len(items)} mục -> {out} (+ {keys_out.name})")
    return 0


def cmd_scaffold(args) -> int:
    """Sinh bản nháp GT từ kết quả một run để NGƯỜI thực sự đối chiếu ảnh gốc.

    transcription để trống (validator sẽ báo — đúng design: chưa gán nhãn xong).
    ocr_draft là bản nháp OCR, CHỈ để đối chiếu nhanh; bắt buộc sửa/xác minh lại
    từ ảnh gốc trước khi đưa vào transcription (xem ANNOTATION_FORMAT.md §5).
    Mục OCR trả 0 dòng được đưa lên ĐẦU file với priority="empty_output" — cần
    người xác minh ảnh có chữ thật hay không (không được suy đoán từ kết quả OCR).
    """
    run_dir = Path(args.run)
    per_image = [r for r in load_per_image(run_dir / "per_image.jsonl") if r.get("status") == "ok"]
    # ưu tiên mục empty-output, rồi theo key tất định
    per_image.sort(key=lambda r: (0 if not r.get("rows") else 1, str(r.get("key"))))
    if args.limit:
        per_image = per_image[:args.limit]
    if not per_image:
        print(f"Không có mục thành công nào trong {run_dir}")
        return 2
    raw_by_key: dict[str, list[dict]] = {}
    raw_file = run_dir / "raw_ocr.jsonl"
    if raw_file.is_file():
        for line in raw_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                raw_by_key.setdefault(entry["key"], []).append(entry["row"])
    out = Path(args.out) if args.out else run_dir / "gt_draft.jsonl"
    with out.open("w", encoding="utf-8") as stream:
        for number, record in enumerate(per_image, 1):
            draft = [row.get("content") for row in raw_by_key.get(record["key"], [])
                     if isinstance(row.get("content"), str)]
            empty = not record.get("rows")
            stream.write(json.dumps({
                "id": f"SCAFF-{number:03d}", "path": record["key"], "transcription": "",
                "priority": "empty_output" if empty else None,
                "ocr_draft": draft,
                "notes": ("UU TIEN — OCR TRA 0 DONG: xac minh anh co chu that khong. Neu khong chu: "
                          "giu transcription='' va them text_presence='no_text'. Neu co chu: dien "
                          "transcription + text_presence='has_text'. Xoa ocr_draft/priority khi xong."
                          if empty else
                          "TEMPLATE CHUA GOI Y — doi chieu anh goc, dung/sua noi dung vao "
                          "transcription + text_presence, xoa ocr_draft/priority, roi chay validate"),
            }, ensure_ascii=False) + "\n")
    print(f"{len(per_image)} bản nháp GT -> {out}")
    return 0


def cmd_investigate(args) -> int:
    """Điều tra các mục empty-output của một run (chỉ quan sát, không chạy lại OCR).

    Ghi empty_output_analysis.json: key/sha256/kích thước/định dạng/latency/warnings,
    cấu hình engine hiệu dụng, bằng chứng khả dụng và ghi rõ seam công khai không
    phân biệt được 'không phát hiện' với 'bị lọc dưới ngưỡng'.
    """
    run_dir = Path(args.run)
    per_image = load_per_image(run_dir / "per_image.jsonl")
    if not per_image:
        print(f"Không có kết quả trong {run_dir}")
        return 2
    empties = [r for r in per_image if r.get("status") == "ok" and not r.get("rows")]
    run_config = {}
    if (run_dir / "run_config.json").is_file():
        run_config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    manifest_index = {}
    keys_file = (run_config.get("selection") or {}).get("keys_file")
    if keys_file and Path(keys_file).is_file():
        manifest_path = Path(keys_file).with_name("manifest.json")
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_index = {e["key"]: e for e in manifest.get("entries", [])}
    entries = []
    for record in empties:
        path = Path(record.get("path") or "")
        info = {"key": record.get("key"), "path": str(path),
                "latency_seconds": record.get("seconds"),
                "warnings": record.get("warnings") or [],
                "degradations": record.get("degradations") or [],
                "file_exists": path.is_file(),
                "manifest_entry": manifest_index.get(record.get("key")),
                "human_annotation_required": True,
                "evidence_note": ("seam công khai (ocr.image) chỉ trả dòng đạt bộ lọc "
                                  "(confidence >= minimum + có ký tự alnum); empty output KHÔNG "
                                  "phân biệt được 'không phát hiện gì' với 'có phát hiện nhưng bị lọc' "
                                  "— cần người xác minh ảnh gốc")}
        if path.is_file():
            info["bytes"] = path.stat().st_size
            info["sha256"] = sha256_file(path)
            try:
                from PIL import Image
                with Image.open(path) as image:
                    info["format"] = image.format
                    info["width"], info["height"] = image.size
                    info["mode"] = image.mode
                    info["n_frames"] = getattr(image, "n_frames", 1)
            except Exception as error:
                info["image_probe_error"] = f"{type(error).__name__}: {error}"
        entries.append(info)
    out = Path(args.out) if args.out else run_dir / "empty_output_analysis.json"
    write_json(out, {
        "run": str(run_dir.resolve()),
        "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "empty_output_items": len(entries),
        "total_items": len(per_image),
        "engine_config": {"config": run_config.get("config"),
                          "effective_features": run_config.get("effective_features"),
                          "engine_init": run_config.get("engine_init"),
                          "engine_warnings": run_config.get("engine_warnings")},
        "items": entries,
    })
    print(f"{len(entries)} mục empty-output -> {out}")
    return 0


def cmd_validate(args) -> int:
    issues = validate_gt_file(Path(args.gt), Path(args.images_root) if args.images_root else None)
    if not issues:
        print("GT hợp lệ.")
        return 0
    for issue in issues:
        print(f"GT: {issue}")
    print(f"{len(issues)} vấn đề.")
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Chạy OCR legacy trên ảnh/PDF và ghi artifact")
    run.add_argument("source", help="Thư mục ảnh hoặc một tệp ảnh")
    run.add_argument("--preset", choices=sorted(PRESETS), default="gui-default",
                     help="A=gui-default, B=tiles-only, C=paddle-only, D=llm-diacritic (mặc định A)")
    run.add_argument("--device", choices=("cpu", "gpu"), help="mặc định cpu (khớp GUI)")
    run.add_argument("--min-confidence", type=float, default=0.85)
    run.add_argument("--tesseract", type=Path, help="đường dẫn tesseract.exe (bỏ trống: theo preset)")
    run.add_argument("--tesseract-languages", default="vie+eng")
    run.add_argument("--regions", action=argparse.BooleanOptionalAction, default=None)
    run.add_argument("--ensemble", action=argparse.BooleanOptionalAction, default=None)
    run.add_argument("--marks", action=argparse.BooleanOptionalAction, default=None,
                     help="bật/tắt content_no_marks (mặc định theo preset)")
    run.add_argument("--no-llm", action="store_true", help="tắt LLM kể cả khi preset bật")
    run.add_argument("--llm-model", default="qwen3.5:4b")
    run.add_argument("--llm-limit", type=int, default=0)
    run.add_argument("--include-pdf", action="store_true", help="chấm trang scan trong PDF")
    run.add_argument("--pdf-methods", nargs="+", choices=("pdf_page", "pdf_image_retry"),
                     default=["pdf_page", "pdf_image_retry"],
                     help="cách đọc trang PDF; chọn kết quả dài nhất như pdf_reader")
    run.add_argument("--iou-threshold", type=float, default=0.5)
    run.add_argument("--limit", type=int, default=0, help="chỉ N mục đầu theo thứ tự sắp xếp (0 = tất cả)")
    run.add_argument("--retry-errors", action="store_true",
                     help="chạy lại các mục đã ghi status=error ở lần resume trước")
    run.add_argument("--resume-force", action="store_true",
                     help="cho phép resume dù cấu hình/dataset khác artifact có sẵn (có chủ đích)")
    run.add_argument("--keys-file", type=Path,
                     help="chỉ chạy các key trong manifest/JSON list (tất định, xem lệnh select)")
    run.add_argument("--gt", type=Path, help="file ground truth JSONL (xem docs/ocr/ANNOTATION_FORMAT.md)")
    run.add_argument("--name", help="t tên run (mặc định 'bench')")
    run.add_argument("--out", type=Path, help="thư mục artifact (mặc định data/benchmarks/<name>-<ts>)")
    run.add_argument("--exts", nargs="+", type=str,
                     default=sorted(IMAGE_EXTS), help="đuôi ảnh coi là mục OCR")

    evaluate_cmd = sub.add_parser("evaluate", help="Chấm lại metrics từ artifact của một run")
    evaluate_cmd.add_argument("--run", required=True, type=Path)
    evaluate_cmd.add_argument("--gt", type=Path)
    evaluate_cmd.add_argument("--iou-threshold", type=float, default=0.5)
    evaluate_cmd.add_argument("--out", type=Path, help="ghi metrics vào file khác (mặc định metrics.json của run)")

    select_cmd = sub.add_parser("select", help="chọn mẫu ảnh tất định (linspace theo key đã sort)")
    select_cmd.add_argument("source", help="thư mục nguồn")
    select_cmd.add_argument("--count", type=int, default=20)
    select_cmd.add_argument("--out", required=True, type=Path, help="file manifest JSON")

    scaffold_cmd = sub.add_parser("scaffold", help="sinh bản nháp GT từ run để người gán nhãn")
    scaffold_cmd.add_argument("--run", required=True, type=Path)
    scaffold_cmd.add_argument("--out", type=Path, help="mặc định <run>/gt_draft.jsonl")
    scaffold_cmd.add_argument("--limit", type=int, default=0)

    investigate_cmd = sub.add_parser("investigate", help="điều tra mục empty-output của một run (chỉ quan sát)")
    investigate_cmd.add_argument("--run", required=True, type=Path)
    investigate_cmd.add_argument("--out", type=Path, help="mặc định <run>/empty_output_analysis.json")

    validate_cmd = sub.add_parser("validate", help="Rà file ground truth")
    validate_cmd.add_argument("--gt", required=True, type=Path)
    validate_cmd.add_argument("--images-root", type=Path,
                              help="thư mục gốc để đối chiếu path/sha256/kích thước polygon")
    return parser


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "select":
        return cmd_select(args)
    if args.command == "scaffold":
        return cmd_scaffold(args)
    if args.command == "investigate":
        return cmd_investigate(args)
    if args.command == "evaluate":
        return cmd_evaluate(args)
    return cmd_validate(args)


if __name__ == "__main__":
    raise SystemExit(main())