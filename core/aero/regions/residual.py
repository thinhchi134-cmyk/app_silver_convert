"""Residual search — NỀN MÓNG (Phase 03, Task 9).

Phạm vi Foundation (không phải escalation thực thi):
- Secondary detector (CRAFT/DBNet++) CHƯA được duyệt (xem DECISION_LOG —
  feasibility report Task 8) ⇒ mọi `escalation_requests` trong report là
  ĐỀ XUẤT bị DEFER, không thực thi, không có ngưỡng tự quyết (chưa calibration).
- Tín hiệu residual ở đây là hình học THUẦN TÚY trên metadata (polygon/bbox),
  không yêu cầu pixel, không fabricate threshold chất lượng:
  * boundary_candidates: candidate có polygon áp sát biên tile (≤ 1px input
    space — phép đo hình học, không phải quality threshold) ⇒ dấu hiệu chữ có
    thể bị cắt tại biên, vùng overlap với hàng xóm là nơi residual search sau
    này nên nhắm (chưa thực thi).
  * unprocessed_regions: tile chưa cho kết quả (budget/engine error) ⇒ vùng
    THIẾU BẰNG CHỨNG detection. Không kết luận "không có chữ" ở đây.
  * ctx-vs-native diff: đối chiếu bbox (proxy — đã ghi rõ) candidate giữa scale
    context và detail trong normalized space; region có candidate ctx mà không
    giao nhau candidate native nào = điểm đáng xem xét thêm (flag hình học
    IoU=0, không phải kết luận thiếu chữ).
  * local quality proxy: phân bố score theo scale — CHỈ là proxy phân bố score
    engine-filtered, không thay measurement chất lượng Phase 01 (blur/noise).
- Không NMS/merge/arbitration giữa các candidate (Phase 04).
"""
from __future__ import annotations

from dataclasses import dataclass

from core.aero.regions.detection import DetectionResult, polygon_bbox
from core.aero.imaging.resolution import ResolutionPlan

_EDGE_EPS_PX = 1.0     # polygon áp sát biên tile ≤ 1px (hình học, không quality)


@dataclass(frozen=True)
class ResidualReport:
    boundary_candidates: tuple       # tuple of {"candidate_id", "tile_id", "scale_id", "edges"}
    unprocessed_regions: tuple       # tuple of {"tile_id","scale_id","role","normalized_box","reason"}
    ctx_native_diff: dict            # {"ctx_candidates","native_candidates","ctx_only_regions","note"}
    score_quality_proxy: dict        # per-scale {"n","min","max","mean"} — proxy, không phải measurement
    escalation_requests: tuple       # luôn rỗng ở Phase 03 — defer tới khi secondary được duyệt
    notes: tuple

    def to_dict(self) -> dict:
        return {
            "boundary_candidates": list(self.boundary_candidates),
            "unprocessed_regions": list(self.unprocessed_regions),
            "ctx_native_diff": self.ctx_native_diff,
            "score_quality_proxy": self.score_quality_proxy,
            "escalation_requests": list(self.escalation_requests),
            "notes": list(self.notes),
        }


def _bbox_iou(a: tuple, b: tuple) -> float:
    """IoU của hai bbox (x0,y0,x1,y1) — proxy hình học cho polygon overlap."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def boundary_candidates(result: DetectionResult, input_sizes: dict | None = None
                        ) -> tuple:
    """Candidate có polygon chạm/băng qua biên tile (≤ _EDGE_EPS_PX).

    `input_sizes`: {tile_id: (w, h)} không bắt buộc — nếu thiếu, dùng
    engine_input_size từ chính candidate. Edges: trái/phải/trên/dưới áp sát.
    """
    out = []
    for c in result.candidates + result.rejected:
        w, h = (input_sizes or {}).get(c.tile_id) or c.engine_input_size
        if not w or not h:
            continue
        edges = []
        xs = [p[0] for p in c.engine_polygon]
        ys = [p[1] for p in c.engine_polygon]
        if xs and min(xs) <= _EDGE_EPS_PX:
            edges.append("left")
        if ys and min(ys) <= _EDGE_EPS_PX:
            edges.append("top")
        if xs and max(xs) >= w - _EDGE_EPS_PX:
            edges.append("right")
        if ys and max(ys) >= h - _EDGE_EPS_PX:
            edges.append("bottom")
        if edges:
            out.append({"candidate_id": c.candidate_id, "tile_id": c.tile_id,
                        "scale_id": c.scale_id, "edges": edges,
                        "status": c.status})
    return tuple(out)


def unprocessed_regions(plan: ResolutionPlan, result: DetectionResult) -> tuple:
    """Vùng thiếu bằng chứng detection: tile trong report.unprocessed_tiles.

    normalized_box = source_box của tile (hệ normalized — resolution.py).
    reason: 'engine_failed' nếu tile nằm trong partial_reasons inference_failed,
    ngược lại 'budget_or_stopped'.
    """
    by_id = {t.tile_id: t for t in plan.tiles}
    failed_ids = {r.split(":", 1)[1] for r in result.report.partial_reasons
                  if r.startswith("inference_failed:")}
    out = []
    for tid in result.report.unprocessed_tiles:
        tile = by_id.get(tid)
        if tile is None:
            continue
        out.append({
            "tile_id": tid, "scale_id": tile.scale_id, "role": tile.role,
            "normalized_box": [round(v, 6) for v in tile.source_box],
            "reason": "engine_failed" if tid in failed_ids else "budget_or_stopped",
        })
    return tuple(out)


def ctx_native_diff(result: DetectionResult) -> dict:
    """Đối chiếu ctx vs native bằng bbox IoU (proxy). ctx_only = region có
    candidate ctx mà KHÔNG giao bbox nào với candidate native — tín hiệu thô,
    không kết luận thiếu chữ, không ngưỡng tự quyết."""
    ctx = [c for c in result.candidates if c.scale_id == "ctx"]
    native = [c for c in result.candidates if c.scale_id != "ctx"]
    native_boxes = [b for b in (polygon_bbox(c.normalized_polygon) for c in native)
                    if b is not None]
    ctx_only = []
    for c in ctx:
        bb = polygon_bbox(c.normalized_polygon)
        if bb is None:
            continue
        if not any(_bbox_iou(bb, nb) > 0.0 for nb in native_boxes):
            ctx_only.append({"candidate_id": c.candidate_id,
                             "normalized_bbox": [round(v, 6) for v in bb]})
    return {
        "ctx_candidates": len(ctx), "native_candidates": len(native),
        "ctx_only_regions": ctx_only,
        "method": "bbox_iou_proxy_v1 (không phải polygon exact; IoU>0 = giao bbox)",
        "note": "ctx_only KHÔNG kết luận thiếu chữ ở native — chỉ là vùng hai "
                "scale không có bằng chứng chồng lấn, đáng xem xét khi có "
                "secondary detector / residual search thực thi (deferred).",
    }


def score_quality_proxy(result: DetectionResult) -> dict:
    """Phân bố score engine-filtered theo scale — proxy, không phải measurement
    chất lượng ảnh (blur/noise thuộc Phase 01)."""
    per_scale: dict[str, list] = {}
    for c in result.candidates:
        if c.score is not None:
            per_scale.setdefault(c.scale_id, []).append(c.score)
    out = {}
    for scale_id, vals in sorted(per_scale.items()):
        out[scale_id] = {"n": len(vals), "min": round(min(vals), 6),
                         "max": round(max(vals), 6),
                         "mean": round(sum(vals) / len(vals), 6)}
    return out


def build_residual_report(result: DetectionResult, plan: ResolutionPlan,
                          input_sizes: dict | None = None) -> ResidualReport:
    """Ghép các tín hiệu residual thành report metadata-only, tất định."""
    return ResidualReport(
        boundary_candidates=boundary_candidates(result, input_sizes),
        unprocessed_regions=unprocessed_regions(plan, result),
        ctx_native_diff=ctx_native_diff(result),
        score_quality_proxy=score_quality_proxy(result),
        escalation_requests=(),      # defer — secondary chưa được duyệt (Task 8)
        notes=(
            "Phase 03 foundation: escalation bị DEFER tới khi secondary detector "
            "được phê duyệt (DECISION_LOG); không có threshold tự quyết.",
            "Boundary/ctx-only là tín hiệu hình học — không kết luận 'có/chưa có chữ'.",
        ),
    )