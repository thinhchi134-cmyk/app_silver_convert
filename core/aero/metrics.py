"""Metric ảnh cơ bản — chỉ numpy, không dependency mới; định nghĩa + hạn chế ghi rõ.

Mọi hàm trả `None` khi measurement không khả dụng (ảnh quá nhỏ, dữ liệu lỗi) —
không bịa số (DEVELOPMENT_RULES). Blur variance PHỤ THUỘC độ phân giải: không
so sánh trực tiếp giữa các resolution khác nhau khi chưa validate (Task 4).

Method versions (ghi vào profile để tái lập):
- blur:      "discrete_laplacian_variance_v1" — var của Laplacian 4-láng trên
             lưới grayscale float; áp dụng trên toàn grid khả dụng (border bỏ qua).
- noise:     "mad_highpass_v1" — residual = L - box3(L); noise = 1.4826*median(|res|)
             (MAD quy về độ lệch chuẩn tương đương Gaussian).
- contrast:  "histogram_spread_v1" — std + inter-percentile ranges (p95-p5, p90-p10).
- gradient:  "abs_diff_v1" — |dL/dx|, |dL/dy|; strong-edge fraction dùng ngưỡng
             GRAD_STRONG = 32/255 là QUY ƯỚC ĐO (measurement convention), KHÔNG
             phải threshold phân loại chữ (Task 6 cấm threshold chưa hiệu chuẩn).
"""
from __future__ import annotations

import numpy as np

METHOD_VERSIONS = {
    "blur": "discrete_laplacian_variance_v1",
    "noise": "mad_highpass_v1",
    "contrast": "histogram_spread_v1",
    "brightness": "luma_percentiles_v1",
    "exposure": "clip_fractions_v1",
    "gradient": "abs_diff_v1",
}

GRAD_STRONG = 32.0  # quy ước đo, không phải ngưỡng phân loại (xem module docstring)
LUMA_WEIGHTS = (0.299, 0.587, 0.114)   # ITU-R BT.601 float trên [0,255]


def to_luminance(array: np.ndarray) -> np.ndarray:
    """(H,W) hoặc (H,W,3) uint8 -> (H,W) float64 luminance."""
    if array.ndim == 2:
        return array.astype(np.float64)
    if array.ndim == 3 and array.shape[2] >= 3:
        r, g, b = (array[..., i].astype(np.float64) for i in range(3))
        wr, wg, wb = LUMA_WEIGHTS
        return wr * r + wg * g + wb * b
    if array.ndim == 3 and array.shape[2] == 1:
        return array[..., 0].astype(np.float64)
    raise ValueError(f"array không đo được luminance: shape={array.shape}")


def laplacian_variance(gray: np.ndarray) -> float | None:
    """Var của discrete Laplacian (4-láng). None nếu ảnh < 3x3."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return None
    interior = gray[1:-1, 1:-1]
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
           + gray[1:-1, 2:] - 4.0 * interior)
    return float(np.var(lap))


def _box3_mean(gray: np.ndarray) -> np.ndarray:
    """Trung bình 3x3 qua integral-image (border reflect); cùng shape với gray."""
    padded = np.pad(gray, 1, mode="reflect")
    h, w = gray.shape
    prefix = np.zeros((h + 3, w + 3), dtype=np.float64)
    prefix[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    total = (prefix[3:, 3:] - prefix[:-3, 3:] - prefix[3:, :-3] + prefix[:-3, :-3])
    return total / 9.0


def noise_estimate(gray: np.ndarray) -> float | None:
    """MAD của high-pass residual (method: mad_highpass_v1). None nếu ảnh < 5x5."""
    if gray.shape[0] < 5 or gray.shape[1] < 5:
        return None
    residual = gray - _box3_mean(gray)
    mad = float(np.median(np.abs(residual)))
    return 1.4826 * mad


def brightness_stats(gray: np.ndarray) -> dict:
    return {
        "mean": round(float(np.mean(gray)), 3),
        "min": round(float(np.min(gray)), 3),
        "max": round(float(np.max(gray)), 3),
        "p5": round(float(np.percentile(gray, 5)), 3),
        "p50": round(float(np.percentile(gray, 50)), 3),
        "p95": round(float(np.percentile(gray, 95)), 3),
    }


def contrast_stats(gray: np.ndarray) -> dict:
    p5, p10, p50, p90, p95 = (float(np.percentile(gray, q))
                              for q in (5, 10, 50, 90, 95))
    return {
        "std": round(float(np.std(gray)), 3),
        "range_p95_p5": round(p95 - p5, 3),
        "range_p90_p10": round(p90 - p10, 3),
        "p50": round(p50, 3),
    }


def exposure_indicators(gray: np.ndarray) -> dict:
    return {
        "clipped_dark_fraction": round(float(np.mean(gray <= 5.0)), 5),
        "clipped_bright_fraction": round(float(np.mean(gray >= 250.0)), 5),
        "mean_luma": round(float(np.mean(gray)), 3),
    }


def gradient_stats(gray: np.ndarray) -> dict | None:
    """Biên độ gradient tuyệt đối theo 2 chiều + fraction 'strong edges'
    (quy ước GRAD_STRONG — measurement convention, không phải ngưỡng phân loại).
    None nếu ảnh < 3x3 (chưa đủ để có context gradient)."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return None
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    mean_gx = float(np.mean(gx))
    mean_gy = float(np.mean(gy))
    strong = float(np.mean(gx >= GRAD_STRONG)) + float(np.mean(gy >= GRAD_STRONG))
    return {
        "mean_abs_dx": round(mean_gx, 4),
        "mean_abs_dy": round(mean_gy, 4),
        "strong_edge_fraction": round(strong / 2.0, 5),
        "grad_strong_convention": GRAD_STRONG,
    }


def global_quality(gray_full: np.ndarray, analysis_size: tuple[int, int]) -> dict:
    """Bộ metric toàn cục trên bản đã thu nhỏ; ghi rõ resolution tính toán."""
    blur = laplacian_variance(gray_full)
    noise = noise_estimate(gray_full)
    gradients = gradient_stats(gray_full)
    return {
        "analysis_resolution": {"width": int(analysis_size[0]),
                                "height": int(analysis_size[1])},
        "blur": {"value": round(blur, 4) if blur is not None else None,
                 "method": METHOD_VERSIONS["blur"],
                 "unit": "variance of discrete Laplacian on [0,255] luma",
                 "limitations": ("PHỤ THUỘC độ phân giải — không so sánh trực tiếp giữa "
                                 "các resolution khác nhau khi chưa validate; None = "
                                 "không đo được (ảnh quá nhỏ)")},
        "noise": {"value": round(noise, 4) if noise is not None else None,
                  "method": METHOD_VERSIONS["noise"],
                  "unit": "sigma-equivalent (MAD*1.4826) of high-pass residual",
                  "limitations": "bị ảnh hưởng bởi Texture/chi tiết chữ thật — là ước lượng, không ground truth"},
        "brightness": {"method": METHOD_VERSIONS["brightness"], **brightness_stats(gray_full)},
        "contrast": {"method": METHOD_VERSIONS["contrast"], **contrast_stats(gray_full),
                     "note": "contrast thấp khác blur — đọc cùng blur_value, không suy luận thay thế"},
        "exposure": {"method": METHOD_VERSIONS["exposure"], **exposure_indicators(gray_full)},
        "gradient": gradients if gradients else {"unavailable": "ảnh < 3x3"},
    }


def region_grid(width: int, height: int, rows: int, cols: int, max_regions: int):
    """Lướichia đều, không chồng; cắt theo max_regions (bounded sampling)."""
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    cells = []
    cell_w = width / cols
    cell_h = height / rows
    count = 0
    for r in range(rows):
        for c in range(cols):
            if count >= max_regions:
                break
            x1 = int(round(c * cell_w))
            y1 = int(round(r * cell_h))
            x2 = int(round((c + 1) * cell_w))
            y2 = int(round((r + 1) * cell_h))
            if x2 <= x1 or y2 <= y1:
                continue
            cells.append((x1, y1, x2, y2))
            count += 1
    return cells


def summarize_region_values(values: list[float | None]) -> dict:
    """Thống kê biến thiên không gian (Task 5 summary). Bỏ qua None."""
    present = [v for v in values if v is not None]
    if not present:
        return {"n_measured": 0, "n_unavailable": len(values), "summary": None}
    arr = np.asarray(present, dtype=np.float64)
    q1, q3 = (float(np.percentile(arr, q)) for q in (25, 75))
    return {
        "n_measured": len(present),
        "n_unavailable": len(values) - len(present),
        "min": round(float(arr.min()), 4),
        "p25": round(q1, 4),
        "median": round(float(np.median(arr)), 4),
        "p75": round(q3, 4),
        "max": round(float(arr.max()), 4),
        "iqr": round(q3 - q1, 4),
        "range": round(float(arr.max() - arr.min()), 4),
    }