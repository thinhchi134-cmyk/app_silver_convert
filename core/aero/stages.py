"""Các stage phân tích tối thiểu của Phase 01 (Task 3–6).

Mọi stage thuần hàm: ảnh chuẩn hóa trong bộ nhớ -> dict kết quả + metadata
(method version, resolution, limitations). Stage tùy chọn lỗi -> controller
hạ state xuống PARTIAL, không xóa kết quả các stage khác.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from core.aero.imaging.geometry import CoordinateMapper, aspect_preserving_resize
from core.aero.imaging.metrics import (
    global_quality,
    gradient_stats,
    laplacian_variance,
    noise_estimate,
    region_grid,
    summarize_region_values,
    to_luminance,
)
from core.aero.types import AeroConfig

# Ngưỡng tối cho heuristic text-presence (ink mask) — CHỈ là hint, không phải
# threshold phân loại chữ (Task 6: không có threshold đã hiệu chuẩn thì không
# được kết luận "có/không chữ").
INK_MASK_LUMA = 100.0


def compute_geometry(evidence) -> dict:
    """Evidence hình học + mapper khai báo (không đo pixel)."""
    mapper = CoordinateMapper(evidence.source_size[0], evidence.source_size[1],
                              evidence.exif_orientation)
    aspect = (evidence.normalized_size[0] / evidence.normalized_size[1]
              if evidence.normalized_size[1] else None)
    return {
        "source_size": list(evidence.source_size),
        "normalized_size": list(evidence.normalized_size),
        "exif_orientation": evidence.exif_orientation,
        "aspect_ratio_normalized": round(aspect, 6) if aspect else None,
        "mapper": mapper.to_dict(),
        "note": "source = pixel tệp gốc trước EXIF; normalized = sau EXIF-orientation. "
                "Mọi bbox/polygon V2 phải quy về một trong hai không gian này.",
    }


def _analysis_copy(img: Image.Image, max_side: int) -> tuple[Image.Image, dict | None]:
    w, h = img.size
    tw, th = aspect_preserving_resize(w, h, max_side)
    if (tw, th) == (w, h):
        return img, None
    resized = img.resize((tw, th), Image.LANCZOS)
    return resized, {"method": "lanczos", "original": [w, h], "target": [tw, th]}


def compute_global_quality(img: Image.Image, config: AeroConfig) -> dict:
    """Metric toàn cục trên bản thu bảo toàn aspect (ghi rõ resolution + method)."""
    analysis, downscale = _analysis_copy(img, config.analysis_max_side)
    gray = to_luminance(np.asarray(analysis.convert("RGB")))
    result = global_quality(gray, analysis.size)
    result["downscale"] = downscale or {
        "applied": False,
        "note": f"ảnh đã <= analysis_max_side={config.analysis_max_side}; đo trên resolution gốc.",
    }
    return result


def compute_local_quality(img: Image.Image, mapper: CoordinateMapper,
                          config: AeroConfig) -> dict:
    """Lưới vùng không chồng trên ảnh normalized; bounded sampling <= max_regions."""
    w, h = img.size
    cells = region_grid(w, h, config.local_grid_rows, config.local_grid_cols,
                        config.max_regions)
    regions = []
    blur_values: list = []
    noise_values: list = []
    strong_values: list = []
    for (x1, y1, x2, y2) in cells:
        crop = img.crop((x1, y1, x2, y2))
        cw, ch = crop.size
        tw, th = aspect_preserving_resize(cw, ch, config.local_max_side)
        if (tw, th) != (cw, ch):
            crop = crop.resize((tw, th), Image.LANCZOS)
        gray = to_luminance(np.asarray(crop.convert("RGB")))
        blur = laplacian_variance(gray)
        noise = noise_estimate(gray)
        grad = gradient_stats(gray)
        blur_values.append(blur)
        noise_values.append(noise)
        strong_values.append(grad["strong_edge_fraction"] if grad else None)
        regions.append({
            "normalized_box": [x1, y1, x2, y2],
            "source_box": list(mapper.box_to_source((x1, y1, x2, y2))),
            "measured_resolution": [tw, th],
            "crop_resolution": [cw, ch],
            "blur_variance": round(blur, 4) if blur is not None else None,
            "noise_estimate": round(noise, 4) if noise is not None else None,
            "strong_edge_fraction": grad["strong_edge_fraction"] if grad else None,
            "brightness_mean": round(float(gray.mean()), 3),
        })
    return {
        "grid": {"rows": config.local_grid_rows, "cols": config.local_grid_cols,
                 "max_regions": config.max_regions,
                 "cells_returned": len(regions),
                 "sampling": "đều, không chồng; cắt theo max_regions (bounded)"},
        "local_max_side": config.local_max_side,
        "downscale_method": "lanczos",
        "regions": regions,
        "spatial_variation": {
            "blur_variance": summarize_region_values(blur_values),
            "noise_estimate": summarize_region_values(noise_values),
            "strong_edge_fraction": summarize_region_values(strong_values),
        },
        "limitations": (
            "blur_variance phụ thuộc resolution từng crop (crop_resolution/measured_resolution "
            "ghi kèm) — không so sánh trực tiếp giữa các vùng khác resolution khi chưa validate; "
            "None = measurement không khả dụng, không phải 0."),
    }


def _skimage_measure():
    """Indirection để test có thể mô phỏng thiếu dependency."""
    from skimage import measure
    return measure


def compute_text_presence_hints(img: Image.Image, config: AeroConfig) -> dict:
    """Heuristic dark-connected-components — CHỈ là hint, không kết luận có/không chữ.

    Không được dùng để từ chối input (Task 6). Thiếu skimage -> status
    "unavailable" kèm lý do, không fabricate.
    """
    analysis, downscale = _analysis_copy(img, config.analysis_max_side)
    gray = to_luminance(np.asarray(analysis.convert("RGB")))
    mask = gray < INK_MASK_LUMA
    ink_fraction = round(float(np.mean(mask)), 5)
    base = {
        "status": "heuristic",
        "method": "dark_connected_components_v1",
        "ink_mask_luma": INK_MASK_LUMA,
        "analysis_resolution": list(analysis.size),
        "downscale": downscale,
        "ink_fraction": ink_fraction,
        "limitations": (
            "heuristic pixel tối + connected components; KHÔNG phải text detector đã hiệu chuẩn; "
            "không được dùng để loại chối input; threshold INK_MASK_LUMA là quy ước đo."),
    }
    try:
        measure = _skimage_measure()
    except ImportError as exc:
        base["status"] = "unavailable"
        base["reason"] = f"thiếu dependency tùy chọn: {exc}"
        return base
    labeled = measure.label(mask, connectivity=2)
    n_components = int(labeled.max())
    if n_components == 0:
        base.update({"n_components": 0, "component_sizes": None})
        return base
    sizes = np.bincount(labeled.ravel())[1:]
    base.update({
        "n_components": n_components,
        "component_sizes": {
            "min": int(sizes.min()),
            "p50": int(np.percentile(sizes, 50)),
            "p90": int(np.percentile(sizes, 90)),
            "p99": int(np.percentile(sizes, 99)),
            "max": int(sizes.max()),
        },
    })
    return base