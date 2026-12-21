"""Adaptive Resolution & Tiling — contracts + planner (Phase 02, Task 1/3/4/5/7).

ResolutionPlan là **metadata thuần**: không chứa mảng ảnh, không chứa pixel.
Materialization pixel là việc riêng của TileProvider (Task 6) và không được
nhúng vào contract JSON.

Geometry reference: TILE=2400 / STRIDE=2160 (overlap 240) của legacy
(`ocr_router.py:19-21`, [verified] AUDIT) được dùng làm **điểm neo tham chiếu
tài liệu hóa** — KHÔNG tuyên bố là cấu hình tối ưu; mọi tile size/scale khác
là cấu hình thực nghiệm explcit (cờ `experimental`, mặc định tắt).

Quality-based routing CHƯA calibration (P11/P16) → planner dùng chính sách
xác định theo hình học; quality measurements chỉ được GHI LẠI vào plan như
context, không quyết định gì cả. Không bao giờ reject ảnh vì hint yếu.

Fallback (spec Phase 02 §10): plan lỗi → PlanResult FAILED + event
`plan_failed` (Phase 02 chưa có detection để fallback; consumer sau này quyết
định). Cờ `legacy_geometry` trên plan đánh dấu plan dùng geometry neo legacy.

Ngân sách tài nguyên chia HARD vs ADVISORY (C26, review Phase 02): hard budget
không được vượt âm thầm — planner có hành động tuân thủ xác định (ghi trong
plan.degradation.actions, kèm `enforcement`); không thỏa được → FAILED tường
minh. Advisory budget khi vượt chỉ ghi tường minh, không cắt plan. Xem
`BUDGET_ENFORCEMENT`. Mọi kiểm tra ngân sách là thuần số học, chạy TRƯỚC mọi
cấp phát pixel (planner không cấp phát pixel; TileProvider validate trước khi
resize/crop).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from core.aero.imaging.geometry import aspect_preserving_resize
from core.aero.imaging.transforms import TransformChain

PLAN_VERSION = "aero-resolution-02"

# Legacy reference geometry (ocr_router.py:19-21): TILE=2400, STRIDE=2160.
LEGACY_TILE_SIZE = 2400
LEGACY_TILE_STRIDE = 2160
LEGACY_TILE_OVERLAP = LEGACY_TILE_SIZE - LEGACY_TILE_STRIDE  # 240

RESAMPLE = "lanczos"  # resample duy nhất được dùng cho resize scale (ghi rõ trong ScaleSpec)

# --------------------------------------------------------------------------
# Phân loại ngân sách (C26, review Phase 02 — 18/12/2026)
#
# - "hard": KHÔNG được vượt. Planner có hành động tuân thủ xác định (degradation
#   tường minh trong plan.degradation.actions); nếu các hard budget không đồng
#   thời thỏa được → plan FAILED với lý do tường minh (plan_infeasible). Không
#   bao giờ vượt hard budget một cách âm thầm.
# - "advisory": ngân sách hợp tác (cooperative). Vượt được ghi tường minh
#   (event + action trong degradation) nhưng plan KHÔNG bị cắt — cắt tile để
#   "đúng số" = mất coverage âm thầm, còn advisory thì không được phép.
#
# Ngưỡng không được fabricate: các giá trị mặc định đến từ AeroConfig (neo
# geometry legacy / cấu hình thực nghiệm tường minh), xem DECISION_LOG.
# --------------------------------------------------------------------------
BUDGET_ENFORCEMENT = {
    "max_scales": "hard",
    "max_tiles_per_scale": "hard",
    "max_pixels_per_tile": "hard",
    "max_materialized_batch": "hard",     # TileProvider tôn trọng chunk boundary
    "max_total_planned_pixels": "advisory",
    "planning_time_budget_seconds": "advisory",
    "materialization_time_budget_seconds": "advisory",
}


# --------------------------------------------------------------------------
# Contracts (Task 1)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class ScaleSpec:
    """Một processing resolution trong plan. Kích thước là THỰC (sau resize)."""

    scale_id: str
    role: str                              # "context" | "detail"
    requested_max_side: int | None
    source_size: tuple                     # (w, h) không gian normalized
    target_size: tuple                     # (w, h) thực tế sau resize (đã làm tròn 1 lần)
    effective_scale_x: float
    effective_scale_y: float
    resample: str = RESAMPLE
    experimental: bool = False             # True = cấu hình thực nghiệm chưa validate

    def to_dict(self) -> dict:
        return {
            "scale_id": self.scale_id, "role": self.role,
            "requested_max_side": self.requested_max_side,
            "source_size": list(self.source_size), "target_size": list(self.target_size),
            "effective_scale_x": round(self.effective_scale_x, 9),
            "effective_scale_y": round(self.effective_scale_y, 9),
            "resample": self.resample, "experimental": self.experimental,
        }


@dataclass(frozen=True)
class TileReference:
    """Reference nhẹ tới tile — KHÔNG mang pixel (Task 1/6)."""

    tile_id: str
    scale_id: str
    image_sha256: str
    frame_id: int
    role: str

    def to_dict(self) -> dict:
        return {"tile_id": self.tile_id, "scale_id": self.scale_id,
                "image_sha256": self.image_sha256, "frame_id": self.frame_id,
                "role": self.role}

    @staticmethod
    def from_spec(spec: "TileSpec") -> "TileReference":
        return TileReference(spec.tile_id, spec.scale_id, spec.image_sha256,
                             spec.frame_id, spec.role)


@dataclass(frozen=True)
class TileSpec:
    """Metadata một tile. Toạ độ half-open, float (pixel-edge convention).

    - source_box:    hệ normalized (sau EXIF), float, half-open.
    - processing_box: hệ resized của scale, TILE-LOCAL (gốc = origin tile), float.
    - raster_box:    cửa sổ crop NGUYÊN (int), TUYỆT ĐỐI trong không gian resized
                     — lần làm tròn DUY NHẤT (export_box_raster của box absolute);
                     TileProvider crop đúng ô này, kích thước = processing_size.
    - content_key:   khóa danh tính NỘI DUNG pixel (không chứa scale_id/tile_id):
                     hai tile cùng ảnh có cùng content_key ⇒ cùng mảng pixel sau
                     materialize — consumer (Phase 03 detection) reuse kết quả
                     inference an toàn. TileProvider tính lại khóa từ trường
                     thực tế (không tin khóa serialize) xem tile_content_key.
    - output_size:   (w, h) sau padding — kích thước buffer materialized.
    - overlap:       overlap THỰC tế với hàng xóm (px normalized); tile đầu
                     hàng/col có left/top = 0.
    - transform_chain: chuỗi normalized → resized → tile-local → padded-processing
      (TransformChain.to_dict); inverse trả processing → normalized, rồi
      CoordinateMapper Phase 01 trả normalized → source.
    """

    tile_id: str
    image_sha256: str
    frame_id: int
    scale_id: str
    role: str
    source_box: tuple
    processing_box: tuple
    raster_box: tuple
    content_key: str
    processing_size: tuple
    output_size: tuple
    overlap: dict
    padding: dict
    transform_chain: dict
    row: int
    col: int

    def to_dict(self) -> dict:
        return {
            "tile_id": self.tile_id, "image_sha256": self.image_sha256,
            "frame_id": self.frame_id, "scale_id": self.scale_id, "role": self.role,
            "source_box": [round(v, 6) for v in self.source_box],
            "processing_box": [round(v, 6) for v in self.processing_box],
            "raster_box": [int(v) for v in self.raster_box],
            "content_key": self.content_key,
            "processing_size": list(self.processing_size),
            "output_size": list(self.output_size),
            "overlap": self.overlap, "padding": self.padding,
            "transform_chain": self.transform_chain,
            "row": self.row, "col": self.col,
        }


def tile_content_key(target_size, resample: str, raster_box, padding_px: int,
                     output_size) -> str:
    """Khóa danh tính nội dung pixel của một tile (C26).

    Cùng image_sha + cùng content_key ⇒ cùng mảng uint8 sau materialize
    (cùng target_size resize, cùng resample, cùng cửa sổ raster nguyên, cùng
    padding). KHÔNG chứa scale_id/tile_id/role — hai tile ở hai scale khác
    nhau nhưng trùng nội dung (vd: ảnh nhỏ, ctx == native) sẽ có cùng khóa để
    consumer reuse inference input một cách an toàn.
    """
    rx0, ry0, rx1, ry1 = (int(v) for v in raster_box)
    ow, oh = (int(v) for v in output_size)
    return (f"{int(target_size[0])}x{int(target_size[1])}|{resample}|"
            f"{rx0},{ry0},{rx1},{ry1}|{int(padding_px)}|{ow}x{oh}")


@dataclass(frozen=True)
class CoverageReport:
    """Kết quả validate coverage MỘT scale (Task 8). Geometric coverage khác
    effective-resolution coverage: context pass phủ hình học toàn ảnh ở độ
    phân giải thấp KHÔNG chứng minh chữ nhỏ còn phân biệt được."""

    scale_id: str
    image_size: tuple
    tiles: int
    fully_covered: bool
    coverage_fraction: float
    uncovered: tuple                 # các khe (x0,y0,x1,y1) normalized; rỗng nếu phủ đủ
    overlap_stats: dict | None
    edge_tiles: int
    padded_tiles: int
    zero_area_tiles: int
    invalid_bounds_tiles: int
    method: str = "slab_interval_v1"
    effective_resolution_note: str = ""
    incomplete_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "scale_id": self.scale_id, "image_size": list(self.image_size),
            "tiles": self.tiles, "fully_covered": self.fully_covered,
            "coverage_fraction": round(self.coverage_fraction, 6),
            "uncovered": [list(u) for u in self.uncovered],
            "overlap_stats": self.overlap_stats,
            "edge_tiles": self.edge_tiles, "padded_tiles": self.padded_tiles,
            "zero_area_tiles": self.zero_area_tiles,
            "invalid_bounds_tiles": self.invalid_bounds_tiles,
            "method": self.method,
            "effective_resolution_note": self.effective_resolution_note,
            "incomplete_reason": self.incomplete_reason,
        }


@dataclass(frozen=True)
class ResolutionBudget:
    """Ngân sách tài nguyên cho planning + materialization (Task 7).

    `estimated_*` là ƯỚC TÍNH từ contract; RSS quan sát được của tiến trình là
    số đo riêng (benchmark ghi bằng psutil) — hai đại lượng này không được
    thay thế nhau. Time budgets là kiểm tra hợp tác (cooperative), KHÔNG phải
    hard timeout.

    Phân loại hard/advisory xem `BUDGET_ENFORCEMENT` (C26): hard budget không
    được vượt âm thầm — planner có hành động tuân thủ xác định hoặc plan
    FAILED tường minh; advisory budget khi vượt chỉ được GHI tường minh.
    """

    max_scales: int | None = 2
    max_tiles_per_scale: int | None = 64
    max_pixels_per_tile: int | None = None
    max_total_planned_pixels: int | None = None
    max_materialized_batch: int = 4
    planning_time_budget_seconds: float | None = None
    materialization_time_budget_seconds: float | None = None
    dtype_bytes: int = 3                      # uint8 RGB

    def estimated_tile_bytes(self, w: int, h: int) -> int:
        return int(w) * int(h) * self.dtype_bytes

    def to_dict(self) -> dict:
        return {
            "max_scales": self.max_scales,
            "max_tiles_per_scale": self.max_tiles_per_scale,
            "max_pixels_per_tile": self.max_pixels_per_tile,
            "max_total_planned_pixels": self.max_total_planned_pixels,
            "max_materialized_batch": self.max_materialized_batch,
            "planning_time_budget_seconds": self.planning_time_budget_seconds,
            "materialization_time_budget_seconds": self.materialization_time_budget_seconds,
            "dtype_bytes": self.dtype_bytes,
            "enforcement": dict(BUDGET_ENFORCEMENT),
        }


@dataclass(frozen=True)
class ResolutionPlan:
    """Kế hoạch xử lý xác định, serializable, metadata-only (Task 1)."""

    plan_version: str
    image_sha256: str
    normalized_size: tuple
    megapixels: float
    aspect_ratio: float | None
    frame_id: int
    scales: tuple
    tiles: tuple
    context_pass: dict | None
    budgets: dict
    degradation: dict | None
    legacy_geometry: bool
    geometry_reference: dict
    planner: dict
    quality_context: dict | None
    warnings: tuple

    def to_dict(self) -> dict:
        return {
            "plan_version": self.plan_version,
            "image_sha256": self.image_sha256,
            "normalized_size": list(self.normalized_size),
            "megapixels": round(self.megapixels, 4),
            "aspect_ratio": round(self.aspect_ratio, 6) if self.aspect_ratio else None,
            "frame_id": self.frame_id,
            "scales": [s.to_dict() for s in self.scales],
            "tiles": [t.to_dict() for t in self.tiles],
            "context_pass": self.context_pass,
            "budgets": self.budgets,
            "degradation": self.degradation,
            "legacy_geometry": self.legacy_geometry,
            "geometry_reference": self.geometry_reference,
            "planner": self.planner,
            "quality_context": self.quality_context,
            "warnings": list(self.warnings),
        }

    def to_json(self, **kwargs) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


@dataclass(frozen=True)
class PlanResult:
    """Trả về của planner/controller: state + plan + coverage + events."""

    state: str                               # ProcessingState value
    plan: ResolutionPlan | None
    coverage_reports: tuple
    events: tuple
    planning_seconds: float | None = None

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "plan": self.plan.to_dict() if self.plan else None,
            "coverage_reports": [c.to_dict() for c in self.coverage_reports],
            "events": [e.to_dict() for e in self.events],
            "planning_seconds": round(self.planning_seconds, 6)
            if self.planning_seconds is not None else None,
        }

    def to_json(self, **kwargs) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


# --------------------------------------------------------------------------
# Tile geometry (Task 4)
# --------------------------------------------------------------------------

def _origins(length: int, tile: int, stride: int) -> list:
    """ origins xác định, phủ hết [0, length), không tile âm, không tile trùng.

    - length <= tile: 1 origin tại 0 (tile covers toàn bộ, có thể nhỏ hơn tile).
    - ngược lại: origins bước stride; nếu cạnh xa nhất chưa chạm edge thì thêm
      origin clamped (length - tile) để phủ biên — chỉ thêm khi thực sự cần
      (tránh duplicate edge tile).
    """
    if length <= tile:
        return [0]
    origins = list(range(0, length - tile + 1, stride))
    if origins[-1] + tile < length:
        origins.append(length - tile)
    return origins


def _n_origins(length: int, tile: int, stride: int) -> int:
    """Số origin của `_origins(length, tile, stride)` — công thức đóng, không
    dựng danh sách (dùng cho kiểm tra ngân sách TRƯỚC khi cấp phát pixel)."""
    if length <= tile:
        return 1
    n = (length - tile) // stride + 1
    if (n - 1) * stride + tile < length:
        n += 1
    return n


def _tile_count(width: int, height: int, tile_size: int, overlap: int) -> int:
    stride = tile_size - overlap
    return (_n_origins(width, tile_size, stride)
            * _n_origins(height, tile_size, stride))


def _grow_tile_to_fit(width: int, height: int, tile_size: int, overlap: int,
                      max_tiles: int) -> int:
    """tile_size TỐI THIỂU (bước 1px, tất định) ≥ tile_size để số tile ≤ max_tiles.

    Tuân thủ hard budget `max_tiles_per_scale` bằng cách tăng tile_size thay vì
    cắt tile (cắt = mất coverage) hay bỏ scale detail (mất native). luôn tồn
    tại: t = max(w,h) cho đúng 1 tile mỗi chiều. Scan thuần số học, không cấp
    phát pixel; giới hạn trên = max(width, height).
    """
    limit = max(width, height)
    for t in range(int(tile_size), int(limit) + 1):
        if _tile_count(width, height, t, overlap) <= max_tiles:
            return t
    # t = limit luôn cho 1 tile/chiều; không tới được nhánh này khi max_tiles >= 1
    return limit


@dataclass(frozen=True)
class TileGeometry:
    row: int
    col: int
    x0: float
    y0: float
    x1: float
    y1: float
    overlap_left: float
    overlap_top: float


def generate_tile_grid(width: int, height: int, tile_size: int, overlap: int,
                       padding: int = 0) -> list:
    """Lưới tile tất định (row-major) phủ hết [0,width)×[0,height).

    Validate: tile_size >= 1, 0 <= overlap < tile_size (stride >= 1 — không
    vòng lặp vô hạn), padding >= 0. Trả list TileGeometry với overlap thực tế
    với hàng xóm trái/trên (px, cùng không gian đầu vào).
    """
    if tile_size < 1:
        raise ValueError(f"tile_size phải >= 1, nhận {tile_size}")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap phải trong [0, tile_size={tile_size}), nhận {overlap}")
    if padding < 0:
        raise ValueError(f"padding phải >= 0, nhận {padding}")
    stride = tile_size - overlap
    xs = _origins(width, tile_size, stride)
    ys = _origins(height, tile_size, stride)
    tiles = []
    for r, y0 in enumerate(ys):
        prev_x1 = None
        for c, x0 in enumerate(xs):
            x1 = min(x0 + tile_size, width)
            y1 = min(y0 + tile_size, height)
            overlap_left = 0.0 if prev_x1 is None else max(0.0, prev_x1 - x0)
            overlap_top = 0.0 if r == 0 else max(0.0, (ys[r - 1] + tile_size) - y0)
            tiles.append(TileGeometry(row=r, col=c, x0=float(x0), y0=float(y0),
                                      x1=float(x1), y1=float(y1),
                                      overlap_left=overlap_left,
                                      overlap_top=overlap_top))
            prev_x1 = float(x1)
    return tiles


# --------------------------------------------------------------------------
# Planner (Task 3/5/7)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PlannerInput:
    """Đầu vào planning — hình học + quality context (chỉ ghi lại, không routing)."""

    image_sha256: str
    normalized_size: tuple
    frame_id: int = 0
    quality_summary: dict | None = None


def _build_scales(w: int, h: int, config) -> list:
    scales = []
    if getattr(config, "context_enabled", True):
        cw, ch = aspect_preserving_resize(w, h, config.context_max_side)
        scales.append(ScaleSpec(
            scale_id="ctx", role="context", requested_max_side=config.context_max_side,
            source_size=(w, h), target_size=(cw, ch),
            effective_scale_x=cw / w, effective_scale_y=ch / h,
            experimental=False))
    scales.append(ScaleSpec(
        scale_id="native", role="detail", requested_max_side=None,
        source_size=(w, h), target_size=(w, h),
        effective_scale_x=1.0, effective_scale_y=1.0, experimental=False))
    if getattr(config, "multiscale", False):
        for i, requested in enumerate(tuple(getattr(config, "experimental_scales", ()) or ())):
            factor = float(requested)
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError(f"experimental scale phải hữu hạn và > 0, nhận {requested}")
            max_side = max(1, int(round(max(w, h) * factor)))
            tw, th = aspect_preserving_resize(w, h, max_side)
            scales.append(ScaleSpec(
                scale_id=f"exp_{i}_{factor:g}", role="detail",
                requested_max_side=max_side,
                source_size=(w, h), target_size=(tw, th),
                effective_scale_x=tw / w, effective_scale_y=th / h,
                experimental=True))
    return scales


def plan_resolution(inp: PlannerInput, config, budgets: ResolutionBudget | None = None
                    ) -> PlanResult:
    """Planner xác định: cùng input + config ⇒ cùng plan (không RNG, không thời gian)."""
    from core.aero.types import AeroConfig, AeroEvent, EventLevel, ProcessingState

    config = config or AeroConfig()
    budgets = budgets or ResolutionBudget(
        max_scales=config.max_scales,
        max_tiles_per_scale=config.max_tiles_per_scale,
        max_pixels_per_tile=config.max_pixels_per_tile,
        max_total_planned_pixels=config.max_total_planned_pixels,
        max_materialized_batch=config.materialization_batch_size,
    )
    t0 = time.perf_counter()
    events: list = []
    warnings: list = []

    def ev(level, code, message, detail=None):
        e = AeroEvent("resolution_plan", level, code, message, detail)
        events.append(e)
        if level is EventLevel.WARNING:
            warnings.append(message)

    w, h = int(inp.normalized_size[0]), int(inp.normalized_size[1])
    if w <= 0 or h <= 0:
        ev(EventLevel.ERROR, "plan_invalid_size", f"kích thước không hợp lệ: ({w},{h})")
        return PlanResult(ProcessingState.FAILED.value, None, (), tuple(events),
                          time.perf_counter() - t0)

    tile_size = int(getattr(config, "tile_size", LEGACY_TILE_SIZE))
    overlap = int(getattr(config, "tile_overlap", LEGACY_TILE_OVERLAP))
    padding = int(getattr(config, "tile_padding", 0))
    actions: list = []           # mọi hành động degradation theo budget (xác định, có thứ tự)
    coverage_impact: str | None = None

    try:
        # --- budget HARD: max_pixels_per_tile → giảm tile_size (giữ coverage) --
        # Kiểm tra ngân sách THUẦN SỐ HỌC, trước mọi cấp phát pixel.
        if budgets.max_pixels_per_tile and tile_size * tile_size > budgets.max_pixels_per_tile:
            new_tile = math.isqrt(budgets.max_pixels_per_tile)
            if new_tile < 1:
                raise ValueError("max_pixels_per_tile quá nhỏ")
            actions.append({"budget": "max_pixels_per_tile",
                            "action": f"tile_size {tile_size} -> {new_tile} "
                                      f"({tile_size**2} > {budgets.max_pixels_per_tile} px)",
                            "enforcement": "hard"})
            tile_size = new_tile

        # --- budget HARD: max_tiles_per_scale (C26 — hết mâu thuẫn context-only)
        # KHÔNG cắt tile (cắt = mất coverage) và KHÔNG downgrade context-only
        # (loại scale detail = mâu thuẫn với nguyên tắc bảo toàn native đã áp
        # cho max_scales). tuân thủ bằng cách TĂNG tile_size xác định (bước 1px)
        # đến khi số tile <= ngân sách: giữ coverage, giữ native detail.
        # Hai hard budget không đồng thời thỏa được → FAILED tường minh.
        if budgets.max_tiles_per_scale is not None:
            if budgets.max_tiles_per_scale < 1:
                raise ValueError(
                    f"max_tiles_per_scale phải >= 1, nhận {budgets.max_tiles_per_scale}")
            n_required = _tile_count(w, h, tile_size, overlap)
            if n_required > budgets.max_tiles_per_scale:
                grown = _grow_tile_to_fit(w, h, tile_size, overlap,
                                          budgets.max_tiles_per_scale)
                if (budgets.max_pixels_per_tile is not None
                        and grown * grown > budgets.max_pixels_per_tile):
                    ev(EventLevel.ERROR, "plan_infeasible",
                       f"max_tiles_per_scale={budgets.max_tiles_per_scale} cần tile_size "
                       f">={grown} nhưng max_pixels_per_tile={budgets.max_pixels_per_tile} "
                       f"chặn tile_size<={math.isqrt(budgets.max_pixels_per_tile)} — "
                       "hai hard budget không đồng thời thỏa được, plan FAILED tường minh.")
                    return PlanResult(ProcessingState.FAILED.value, None, (), tuple(events),
                                      time.perf_counter() - t0)
                actions.append({
                    "budget": "max_tiles_per_scale",
                    "action": f"cần {n_required} tile > max_tiles_per_scale="
                              f"{budgets.max_tiles_per_scale} — tăng tile_size "
                              f"{tile_size} -> {grown} (bước 1px, tất định) để tuân thủ "
                              "hard budget; giữ coverage + native detail, không cắt tile.",
                    "tiles_required": n_required, "tile_size_grown": grown,
                    "enforcement": "hard"})
                ev(EventLevel.WARNING, "budget_max_tiles_complied",
                   actions[-1]["action"],
                   {"tiles_required": n_required, "max_tiles_per_scale": budgets.max_tiles_per_scale,
                    "tile_size": grown})
                tile_size = grown
        try:
            grid = generate_tile_grid(w, h, tile_size, overlap, padding)
        except ValueError as exc:
            ev(EventLevel.ERROR, "plan_invalid_tile_geometry", str(exc))
            return PlanResult(ProcessingState.FAILED.value, None, (), tuple(events),
                              time.perf_counter() - t0)

        scales = _build_scales(w, h, config)

        # --- budget: max_scales — thứ tự GIỮ xác định: native > context >
        # experimental (experimental bị bỏ sau cùng, giữ theo thứ tự yêu cầu).
        # native không bao giờ bị bỏ: là scale phủ coverage hình học đầy đủ.
        if budgets.max_scales is not None:
            if budgets.max_scales < 1:
                raise ValueError(f"max_scales phải >= 1, nhận {budgets.max_scales}")
            if len(scales) > budgets.max_scales:
                priority = {"native": 0, "ctx": 1}
                order = sorted(range(len(scales)),
                               key=lambda i: (priority.get(scales[i].scale_id, 2), i))
                keep = order[:budgets.max_scales]
                kept = [scales[i] for i in keep]
                dropped = [scales[i].scale_id for i in range(len(scales)) if i not in set(keep)]
                actions.append({
                    "budget": "max_scales",
                    "action": f"max_scales={budgets.max_scales} — giữ "
                              f"{[scales[i].scale_id for i in keep]} "
                              "(ưu tiên native > context > experimental), bỏ "
                              f"{dropped}",
                    "dropped": dropped,
                    "kept": [scales[i].scale_id for i in keep],
                    "enforcement": "hard"})
                scales = kept

        # --- build tiles per scale (xác định, row-major) -----------------------------
        all_tiles = []
        total_planned_pixels = 0
        for scale in scales:
            chain_base = TransformChain.resize(w, h, *scale.target_size)
            if scale.role == "context":
                # context = ĐÚNG 1 tile phủ toàn ảnh resized (bỏ qua lưới tile)
                boxes = [(0.0, 0.0, float(w), float(h))]
                cells = [(0, 0, 0.0, 0.0)]
            else:
                boxes = [(tg.x0, tg.y0, tg.x1, tg.y1) for tg in grid]
                cells = [(tg.row, tg.col, tg.overlap_left, tg.overlap_top) for tg in grid]
            for box_norm, (row, col, ov_left, ov_top) in zip(boxes, cells):
                proc = chain_base.box(box_norm)  # box tuyệt đối trong không gian resized
                # origin tile trong resized space — exact từ cùng phép affine
                ox, oy = proc[0], proc[1]
                proc_local = (proc[0] - ox, proc[1] - oy, proc[2] - ox, proc[3] - oy)
                # LẦN làm tròn duy nhất: rasterize box TUYỆT ĐỐI → provider crop
                # đúng cửa sổ này; proc_size khớp output_size theo construction.
                raster = TransformChain.export_box_raster(proc)
                # C26 (fix): clamp về biên target. Composition float64 có thể đẩy
                # ceil() vượt 1px biên ảnh (brotex 10503→5252 @0.5: tile cuối có
                # x1=5253 > 5252). Box liên tục về toán học luôn ⊂ [0,target] nên
                # clamp không mất nội dung; proc_size/output_size tính lại từ
                # raster đã clamp (provider vẫn validate bounds độc lập).
                tw, th = int(scale.target_size[0]), int(scale.target_size[1])
                rx0 = max(0, min(int(raster[0]), tw))
                ry0 = max(0, min(int(raster[1]), th))
                rx1 = max(rx0, min(int(raster[2]), tw))
                ry1 = max(ry0, min(int(raster[3]), th))
                raster = (rx0, ry0, rx1, ry1)
                proc_local = (proc[0] - rx0, proc[1] - ry0, proc[2] - rx0, proc[3] - ry0)
                proc_size = (rx1 - rx0, ry1 - ry0)
                chain = TransformChain((
                    ("resize_to_scale", _matrix_of(chain_base)),
                    ("tile_origin", _translate_of(-float(rx0), -float(ry0))),
                    ("padding", _translate_of(float(padding), float(padding))),
                ))
                out_w = proc_size[0] + 2 * padding
                out_h = proc_size[1] + 2 * padding
                tile = TileSpec(
                    tile_id=(f"{inp.image_sha256[:12]}-{scale.scale_id}"
                             f"-r{row:03d}c{col:03d}"),
                    image_sha256=inp.image_sha256,
                    frame_id=inp.frame_id, scale_id=scale.scale_id, role=scale.role,
                    source_box=tuple(round(v, 6) for v in box_norm),
                    processing_box=tuple(round(v, 6) for v in proc_local),
                    raster_box=raster,
                    content_key=tile_content_key(scale.target_size, scale.resample,
                                                 raster, padding, (out_w, out_h)),
                    processing_size=proc_size, output_size=(out_w, out_h),
                    overlap={"left": ov_left, "top": ov_top, "right": None, "bottom": None},
                    padding={"px": padding, "applied": padding > 0,
                             "fill": 0 if padding > 0 else None},
                    transform_chain=chain.to_dict(), row=row, col=col,
                )
                all_tiles.append(tile)
                total_planned_pixels += out_w * out_h

        # --- budget ADVISORY: max_total_planned_pixels — GIỮ coverage, ghi
        # tường minh vi phạm (không cắt tile: cắt tile = mất coverage âm
        # thầm; advisory budget không được exceeded một cách silent) --------
        if (budgets.max_total_planned_pixels is not None
                and total_planned_pixels > budgets.max_total_planned_pixels):
            actions.append({"budget": "max_total_planned_pixels",
                            "action": f"plan cần {total_planned_pixels} px > "
                                      f"{budgets.max_total_planned_pixels} — GIỮ coverage, "
                                      "ghi tường minh vi phạm ngân sách advisory (không cắt tile).",
                            "planned_pixels": total_planned_pixels,
                            "exceeded": True,
                            "enforcement": "advisory"})
            ev(EventLevel.WARNING, "budget_total_pixels_exceeded",
               actions[-1]["action"],
               {"planned_pixels": total_planned_pixels,
                "budget": budgets.max_total_planned_pixels})

        # --- coverage validation per scale (Task 8) ----------------------------------
        from core.aero.regions.coverage import validate_coverage

        coverage_reports = []
        for scale in scales:
            scale_tiles = [t for t in all_tiles if t.scale_id == scale.scale_id]
            rep = validate_coverage((w, h), scale_tiles,
                                    effective_resolution=scale.target_size,
                                    role=scale.role)
            coverage_reports.append(rep)
            if not rep.fully_covered:
                ev(EventLevel.WARNING, "coverage_incomplete",
                   f"scale '{scale.scale_id}' không phủ đủ hình học: {rep.coverage_fraction}",
                   {"uncovered": [list(u) for u in rep.uncovered]})

        # --- planning time budget (cooperative, không phải hard timeout) -------------
        planning_seconds = time.perf_counter() - t0
        if (budgets.planning_time_budget_seconds is not None
                and planning_seconds > budgets.planning_time_budget_seconds):
            ev(EventLevel.WARNING, "planning_time_budget_exceeded",
               f"planning {planning_seconds:.3f}s > ngân sách "
               f"{budgets.planning_time_budget_seconds}s (ghi nhận, không cắt plan).")

        legacy_geometry = (tile_size == LEGACY_TILE_SIZE
                           and overlap == LEGACY_TILE_OVERLAP
                           and not getattr(config, "multiscale", False))

        # --- tổng hợp degradation report (từ actions, xác định) ---------------------
        degradation = None
        if actions:
            degradation = {
                "requested": {
                    "tile_size": int(getattr(config, "tile_size", LEGACY_TILE_SIZE)),
                    "tile_overlap": int(getattr(config, "tile_overlap", LEGACY_TILE_OVERLAP)),
                    "multiscale": bool(getattr(config, "multiscale", False)),
                    "scales_requested": len(_build_scales(w, h, config)),
                },
                "limiting_budgets": sorted({a["budget"] for a in actions}),
                "actions": actions,
            }
            if coverage_impact:
                degradation["coverage_impact"] = coverage_impact

        context_pass = None
        ctx_scale = next((s for s in scales if s.role == "context"), None)
        if ctx_scale:
            context_pass = {
                "enabled": True, "scale_id": ctx_scale.scale_id,
                "target_size": list(ctx_scale.target_size),
                "effective_scale": [round(ctx_scale.effective_scale_x, 6),
                                    round(ctx_scale.effective_scale_y, 6)],
                "note": "Context pass thu toàn ảnh — KHÔNG phải bằng chứng chữ nhỏ "
                        "được bảo toàn; không thay thế detail coverage (Task 5).",
            }
        else:
            context_pass = {"enabled": False}

        plan = ResolutionPlan(
            plan_version=PLAN_VERSION,
            image_sha256=inp.image_sha256,
            normalized_size=(w, h),
            megapixels=(w * h) / 1e6,
            aspect_ratio=(w / h) if h else None,
            frame_id=inp.frame_id,
            scales=tuple(scales),
            tiles=tuple(all_tiles),
            context_pass=context_pass,
            budgets=budgets.to_dict(),
            degradation=degradation,
            legacy_geometry=legacy_geometry,
            geometry_reference={
                "tile_size": tile_size, "tile_overlap": overlap,
                "tile_padding": padding,
                "legacy_anchor": {"tile_size": LEGACY_TILE_SIZE,
                                  "stride": LEGACY_TILE_STRIDE,
                                  "source": "ocr_router.py:19-21 [verified AUDIT]"},
                "validated_optimal": False,
                "note": "Geometry legacy là điểm neo tham chiếu tài liệu hóa, "
                        "không phải cấu hình đã validate tối ưu; multiscale là "
                        "cấu hình thực nghiệm (experimental), mặc định tắt.",
            },
            planner={
                "name": "geometry-deterministic",
                "version": PLAN_VERSION,
                "policy": "hình học xác định; quality routing chưa calibration "
                          "(P11/P16) nên quality chỉ ghi context, không quyết định",
                "config": {"tile_size": tile_size, "tile_overlap": overlap,
                           "tile_padding": padding,
                           "context_enabled": bool(getattr(config, "context_enabled", True)),
                           "context_max_side": getattr(config, "context_max_side", None),
                           "multiscale": bool(getattr(config, "multiscale", False)),
                           "experimental_scales": list(getattr(config, "experimental_scales", ()) or ())},
            },
            quality_context=inp.quality_summary,
            warnings=tuple(dict.fromkeys(warnings)),
        )
        ev(EventLevel.INFO, "plan_built",
           f"plan {len(scales)} scales / {len(all_tiles)} tiles, "
           f"{total_planned_pixels} planned pixels",
           {"planning_seconds": round(planning_seconds, 4)})
        return PlanResult(ProcessingState.SUCCESS.value, plan, tuple(coverage_reports),
                          tuple(events), planning_seconds)
    except (ValueError, OverflowError) as exc:
        ev(EventLevel.ERROR, "plan_failed", f"lỗi planning: {type(exc).__name__}: {exc}")
        return PlanResult(ProcessingState.FAILED.value, None, (), tuple(events),
                          time.perf_counter() - t0)


def execution_order(plan: ResolutionPlan, grouped: bool = True) -> tuple:
    """Thứ tự đề xuất cho materialization/detection (C26).

    grouped=True (mặc định cho planned execution): gom tile theo scale (theo
    thứ tự plan.scales), trong mỗi scale giữ row-major — giảm eviction không
    cần thiết ở TileProvider single-slot cache. grouped=False: nguyên thứ tự
    plan. Đây chỉ là ĐỀ XUẤT tất định — controller vẫn tự do lập lịch theo
    thứ tự bất kỳ (provider không giả định thứ tự).
    """
    tiles = list(plan.tiles)
    if not grouped:
        return tuple(tiles)
    rank = {s.scale_id: i for i, s in enumerate(plan.scales)}
    # sorted ổn định: trong mỗi scale giữ nguyên thứ tự row-major của plan
    return tuple(sorted(tiles, key=lambda t: rank.get(t.scale_id, len(rank))))


def _matrix_of(chain: TransformChain) -> tuple:
    return chain.to_dict()["forward_matrix"]


def _translate_of(tx: float, ty: float) -> tuple:
    from core.aero.imaging.transforms import translate_transform
    return translate_transform(tx, ty)
