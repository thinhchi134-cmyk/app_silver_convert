"""Detection contracts — Phase 03 (Task 2). Metadata thuần, JSON-serializable.

NGUYÊN TẮC (MASTER_SPEC Phase 03 §3/§5, DEVELOPMENT_RULES):
- Detection candidate = ỨNG VIENCE TRƯỚC khi arbitration (Phase 04 mới arbitrate).
  Không NMS, không merge polygon, không chọn "best" giữa các detector ở đây.
- `raw_access`: PaddleTextDetection (paddlex 3.7) CHỈ public `dt_polys`/`dt_scores`
  đã qua DBPostProcess (thresh/box_thresh/unclip_ratio) — KHÔNG có raw probability
  map ⇒ mọi adapter hiện tại là "engine-filtered". Candidate không bao giờ được
  tuyên bố là raw detector output khi engine đã lọc.
- Score không lấy được từ engine ⇒ None. KHÔNG fabricate confidence.
- Toạ độ: engine polygon theo không gian ẢNH ĐẦU VÀO của tile (đã probe:
  limit_side_len khác nhau vẫn trả polygon về input space — engine tự rescale);
  transform về normalized qua inverse transform_chain của tile (MỘT lần), rồi về
  source (tệp gốc) qua inverse EXIF liên tục — không hệ tọa độ thứ ba, không
  làm tròn lần hai (pixel-edge liên tục, float64; xem transforms.py).
- Candidate rejected (polygon malformed/singular) VẪN được giữ lại kèm
  rejection_reason tường minh — bằng chứng không bị xáo bỏ âm thầm.
- Không chứa pixel; EngineDetections chỉ sống in-process (cache inference, Task 6).

Neo mặc định (đã xác minh, không fabricate):
- thresh=0.3, box_thresh=0.6, unclip_ratio=1.5: default của DBPostProcess trong
  config checkpoint PP-OCRv5_server_det (~/.paddlex/official_models/.../inference.yml).
- limit_side_len=2400, limit_type="max": neo geometry legacy (ocr_router.py:19-21,
  text_det_limit_side_len=TILE, limit_type="max"). BẮT BUỘC truyền tường minh vì
  default của model là DetResizeForTest resize_long=960 — không truyền sẽ bị
  engine downscale tile một cách âm thầm.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from core.aero.imaging.transforms import TransformChain

DETECTION_VERSION = "aero-detection-03.1"

# Phân loại ngân sách detection (cùng quy ước hard/advisory với resolution.py, C26):
# hard = kiểm tra TRƯỚC khi launch inference, không vượt âm thầm; advisory = ghi
# tường minh khi vượt, không cắt coverage.
DETECTION_BUDGET_ENFORCEMENT = {
    "max_tiles_per_image": "hard",
    "max_inference_calls": "hard",
    "inference_time_budget_seconds": "advisory",
}

STATUS_ACCEPTED = "accepted"
STATUS_REJECTED = "rejected"

RAW_ACCESS_ENGINE_FILTERED = "engine-filtered"
RAW_ACCESS_RAW_PROBABILITY = "raw-probability"
RAW_ACCESS_VLM_GROUND = "vlm-grounded"  # grounding VLM: box suy ra từ mô tả ảnh, không có score

PASS_ROLE_PRIMARY = "primary"
PASS_ROLE_SECONDARY = "secondary"

_SCORE_EPS_AREA = 1e-9      # polygon diện tích ~0 ⇒ rejected (degenerate)
_MIN_PTS = 3                # polygon < 3 điểm không phải vùng chữ


def sha256_json(payload: dict) -> str:
    """Hash xác định của dict JSON-safe (dùng cho cache key / identity)."""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Danh tính + config + capabilities của detector (Task 2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectorIdentity:
    """Danh tính detector đã INIT thực tế — dùng cho cache key + benchmark record.

    checkpoint_sha256: None nếu chưa tính (hash toàn bộ thư mục checkpoint nặng;
    adapter chỉ tính khi caller yêu cầu — không fabricate giá trị).
    """

    detector: str                              # vd "paddle_ppocr_det"
    model_name: str                            # vd "PP-OCRv5_server_det"
    framework: str                             # vd "paddleocr"
    framework_version: str | None = None       # vd "3.7.0" (probe thực tế)
    checkpoint_sha256: str | None = None
    raw_access: str = RAW_ACCESS_ENGINE_FILTERED
    score_available: bool = True               # engine có trả score không

    def identity_key(self) -> str:
        return sha256_json(self.to_dict())[:32]

    def to_dict(self) -> dict:
        return {
            "detector": self.detector, "model_name": self.model_name,
            "framework": self.framework, "framework_version": self.framework_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "raw_access": self.raw_access, "score_available": self.score_available,
        }


@dataclass(frozen=True)
class DetectorConfig:
    """Cấu hình inference tường minh — đầy đủ trường ảnh hưởng tới kết quả.

    Mọi trường ở đây đều phải nằm trong cache key (Task 6): khác config ⇒ khác
    kết quả ⇒ không reuse.
    """

    model_name: str = "PP-OCRv5_server_det"    # checkpoint duy nhất đã cache (probe 1)
    model_dir: str | None = None               # None = cache chuẩn paddlex (~/.paddlex)
    limit_side_len: int = 2400                 # neo legacy TILE (BẮT BUỘC truyền)
    limit_type: str = "max"                    # neo legacy
    thresh: float = 0.3                        # default DBPostProcess (verified)
    box_thresh: float = 0.6                    # default DBPostProcess (verified)
    unclip_ratio: float = 1.5                  # default DBPostProcess (verified)
    device: str = "auto"                       # "auto" | "gpu:N" | "cpu"

    def config_hash(self) -> str:
        return sha256_json(self.to_dict())[:32]

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name, "model_dir": self.model_dir,
            "limit_side_len": self.limit_side_len, "limit_type": self.limit_type,
            "thresh": self.thresh, "box_thresh": self.box_thresh,
            "unclip_ratio": self.unclip_ratio, "device": self.device,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DetectorConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class DetectorCapabilities:
    """Năng lực thực tế đã probe của adapter — KHÔNG tuyên bố quá những gì chưa kiểm."""

    inputs: tuple                    # loại input hỗ trợ, vd ("ndarray",) — probe: PIL bị ignore
    batch_support: bool
    max_batch_size: int | None       # None = chưa xác định trần
    devices: tuple                   # vd ("gpu:0", "cpu")
    raw_access: str
    engine_filtering: bool           # True = output đã qua thresh/box_thresh của engine
    coordinate_space: str = "input-image"   # polygon trả về theo không gian ảnh đầu vào
    score_available: bool = True
    notes: tuple = ()

    def to_dict(self) -> dict:
        return {
            "inputs": list(self.inputs), "batch_support": self.batch_support,
            "max_batch_size": self.max_batch_size, "devices": list(self.devices),
            "raw_access": self.raw_access, "engine_filtering": self.engine_filtering,
            "coordinate_space": self.coordinate_space, "score_available": self.score_available,
            "notes": list(self.notes),
        }


# ---------------------------------------------------------------------------
# EngineDetections — output thô của engine cho MỘT tile (Task 6 cache value)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EngineDetections:
    """Kết quả engine thô cho một tile — CHỈ in-process, KHÔNG serialize/persist.

    Polygon/score theo không gian ảnh đầu vào của tile (input-image space).
    """

    image_sha256: str
    frame_id: int
    scale_id: str
    tile_id: str
    content_key: str
    detector_key: str                # DetectorIdentity.identity_key()
    config_hash: str                 # DetectorConfig.config_hash()
    device: str
    polygons: tuple                  # tuple các polygon; mỗi polygon = tuple ((x, y), ...) float — input space
    scores: tuple                    # tuple of float | None — cùng thứ tự với polygons
    input_size: tuple                # (w, h) ảnh đầu vào tile
    seconds: float
    from_cache: bool = False
    warnings: tuple = ()

    def to_dict(self) -> dict:
        """Metadata-only (không mang polygon/pixel) — đủ cho log/benchmark."""
        return {
            "image_sha256": self.image_sha256, "frame_id": self.frame_id,
            "scale_id": self.scale_id, "tile_id": self.tile_id,
            "content_key": self.content_key,
            "detector_key": self.detector_key, "config_hash": self.config_hash,
            "device": self.device, "n_polygons": len(self.polygons),
            "input_size": list(self.input_size), "seconds": round(self.seconds, 6),
            "from_cache": self.from_cache, "warnings": list(self.warnings),
        }


def detection_cache_key(image_sha256: str, frame_id: int, content_key: str,
                        detector_key: str, config_hash: str, device: str) -> str:
    """Khóa cache inference HOÀN CHỈNH (Task 6): nội dung ảnh (content_key đã gồm
    image + raster window + size) × frame × detector × checkpoint × config × device.
    Cùng hình học nhưng khác ảnh/config ⇒ khóa khác — không reuse nhầm."""
    return sha256_json({
        "image_sha256": image_sha256, "frame_id": int(frame_id),
        "content_key": content_key, "detector_key": detector_key,
        "config_hash": config_hash, "device": device,
    })


# ---------------------------------------------------------------------------
# DetectionCandidate (Task 2) + factory có transform một lần
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectionCandidate:
    """Ứng viên detection MỘT vùng chữ trên MỘT tile của MỘT scale.

    - engine_polygon/engine_bbox: không gian ảnh đầu vào của tile (input-image).
    - normalized_polygon: hệ normalized (sau EXIF) — inverse transform_chain tile.
    - source_polygon/source_bbox: hệ SOURCE (tệp gốc, trước EXIF orientation) —
      inverse EXIF liên tục (TransformChain.exif_normalize), float64 exact.
    - boundary: cờ chạm cạnh tile + overlap thực tế (đầu vào residual search Task 9).
    - status/rejection_reason: polygon malformed ⇒ rejected, vẫn giữ bằng chứng.
    """

    candidate_id: str                # xác định: sha256(image|frame|scale|tile|detector|index)[:24]
    kind: str                        # luôn "det" (Phase 03 chỉ detection)
    status: str                      # accepted | rejected
    rejection_reason: str | None
    image_sha256: str
    frame_id: int
    detector: dict                   # DetectorIdentity.to_dict()
    scale_id: str
    tile_id: str
    pass_role: str                   # primary | secondary
    engine_polygon: tuple            # ((x, y), ...) float — input-image space
    engine_input_size: tuple         # (w, h)
    engine_bbox: tuple | None        # (x0, y0, x1, y1) float — input space
    score: float | None              # None khi engine không public score
    score_semantics: str | None      # mô tả nghĩa score (engine-filtered DB score...)
    raw_access: str
    normalized_polygon: tuple        # ((x, y), ...) float — normalized space
    source_polygon: tuple            # ((x, y), ...) float — source space (tệp gốc)
    source_bbox: tuple | None
    transform_ref: dict              # transform_chain của tile (đã dùng để inverse)
    tile_output_size: tuple          # (w, h) buffer materialized
    boundary: dict                   # touches_left/top/right/bottom + overlap_left/top
    padded: bool
    evidence_refs: tuple = ()
    warnings: tuple = ()

    def to_dict(self) -> dict:
        return {
            "candidate_id": self.candidate_id, "kind": self.kind,
            "status": self.status, "rejection_reason": self.rejection_reason,
            "image_sha256": self.image_sha256, "frame_id": self.frame_id,
            "detector": self.detector, "scale_id": self.scale_id, "tile_id": self.tile_id,
            "pass_role": self.pass_role,
            "engine_polygon": _poly(self.engine_polygon),
            "engine_input_size": list(self.engine_input_size),
            "engine_bbox": [round(v, 6) for v in self.engine_bbox] if self.engine_bbox else None,
            "score": self.score, "score_semantics": self.score_semantics,
            "raw_access": self.raw_access,
            "normalized_polygon": _poly(self.normalized_polygon),
            "source_polygon": _poly(self.source_polygon),
            "source_bbox": [round(v, 6) for v in self.source_bbox] if self.source_bbox else None,
            "transform_ref": self.transform_ref,
            "tile_output_size": list(self.tile_output_size),
            "boundary": self.boundary, "padded": self.padded,
            "evidence_refs": list(self.evidence_refs), "warnings": list(self.warnings),
        }


def _poly(points) -> list:
    return [[round(float(x), 6), round(float(y), 6)] for x, y in points]


def polygon_bbox(points) -> tuple | None:
    pts = list(points)
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _polygon_area(poly) -> float:
    """Diện tích đa giác (shoelace) — dùng phát hiện polygon degenerate."""
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return abs(s) / 2.0


def validate_engine_polygon(poly) -> tuple[bool, str | None]:
    """Polygon engine dùng được: >= 3 điểm, mọi tọa độ hữu hạn, diện tích > eps."""
    pts = [tuple(p) for p in poly]
    if len(pts) < _MIN_PTS:
        return False, f"polygon có {len(pts)} điểm < {_MIN_PTS}"
    for x, y in pts:
        if not (math.isfinite(float(x)) and math.isfinite(float(y))):
            return False, f"tọa độ không hữu hạn: ({x}, {y})"
    if _polygon_area(pts) <= _SCORE_EPS_AREA:
        return False, "diện tích polygon ~0 (degenerate)"
    return True, None


def normalized_to_source_chain(source_w: int, source_h: int, orientation: int) -> TransformChain:
    """Chain normalized → source: inverse của EXIF-orientation chain (liên tục,
    float64 exact). Khác CoordinateMapper (int-only) — polygon detection là số
    thực, dùng affine liên tục tránh làm tròn lần hai; điểm nguyên vẫn round-trip
    qua mapper Phase 01 như cũ."""
    return TransformChain.exif_normalize(int(source_w), int(source_h), int(orientation))


def candidate_boundary(polygon, input_size, padding=None, tile_edges=None):
    """Geometric hypotheses, not evidence of missing text. 1px contact tolerance.

    Tile edges describe the source-image perimeter after EXIF normalization.
    Padding intersection uses the content rectangle, not the padded buffer edge.
    """
    padding = padding or {}
    tile_edges = tile_edges or {e: None for e in ('left', 'top', 'right', 'bottom')}
    bounds = polygon_bbox(polygon)
    w, h = input_size
    pad = padding.get('px', 0) or 0
    finite = bounds is not None and all(math.isfinite(v) for v in bounds)
    contact = dict.fromkeys(('left', 'top', 'right', 'bottom'), False)
    content_contact = contact.copy()
    intersects = False
    if finite:
        x0, y0, x1, y1 = bounds
        contact = dict(left=x0 <= 1, top=y0 <= 1, right=x1 >= w-1, bottom=y1 >= h-1)
        content_contact = dict(left=x0 <= pad+1, top=y0 <= pad+1,
                               right=x1 >= w-pad-1, bottom=y1 >= h-pad-1)
        intersects = bool(pad and (x0 < pad or y0 < pad or x1 > w-pad or y1 > h-pad))
    clipped = [e for e, hit in content_contact.items() if hit and tile_edges.get(e) is not True]
    return {**{'touches_'+e: hit for e, hit in contact.items()},
            'tile_touches_image_boundary': dict(tile_edges),
            'candidate_intersects_padding': intersects,
            'potentially_clipped': bool(clipped), 'clipped_edges': clipped,
            'padding_px': pad, 'version': 'candidate-boundary-03.1',
            'contact_tolerance_px': 1, 'clipping_is_hypothesis': True}


def build_candidate(engine: EngineDetections, index: int, score: float | None,
                    score_semantics: str | None, tile_spec_dict: dict,
                    detector_dict: dict, source_w: int, source_h: int,
                    orientation: int,
                    pass_role: str = PASS_ROLE_PRIMARY,
                    evidence_refs: tuple = ()) -> DetectionCandidate:
    """Factory tất định: EngineDetections[i] → DetectionCandidate đã transform.

    Transform đúng MỘT lần theo chuỗi:
        engine polygon (input-image của tile)
        → inverse transform_chain tile (normalized space)
        → inverse EXIF liên tục (source space).
    Polygon malformed ⇒ status=rejected + reason, polygon engine giữ nguyên,
    normalized/source polygon = () (không bịa tọa độ).

    detector_dict là DetectorIdentity.to_dict() đầy đủ (EngineDetections chỉ mang
    detector_key hash — không nhét identity đầy đủ vào cache value).
    """
    polygons = tuple(engine.polygons)
    if not (0 <= index < len(polygons)):
        raise IndexError(f"index {index} ngoài phạm vi {len(polygons)} polygon của tile")
    poly_in = tuple((float(p[0]), float(p[1])) for p in polygons[index])
    ident = engine  # alias cho rõ
    detector_key = ident.detector_key
    tile_chain = TransformChain.from_dict(tile_spec_dict["transform_chain"])
    exif_inv = normalized_to_source_chain(source_w, source_h, orientation)

    ok, reason = validate_engine_polygon(poly_in)
    if ok:
        norm = tuple(tile_chain.polygon_inverse(poly_in))
        src = tuple(exif_inv.point_inverse(x, y) for x, y in norm)
    else:
        norm, src = (), ()

    candidate_id = sha256_json({
        "image": ident.image_sha256, "frame": ident.frame_id,
        "scale": ident.scale_id, "tile": ident.tile_id,
        "detector": detector_key, "index": index,
    })[:24]
    padding = tile_spec_dict.get("padding") or {}
    overlap = tile_spec_dict.get("overlap") or {}
    boundary = candidate_boundary(poly_in, ident.input_size, padding,
                                  tile_spec_dict.get('tile_image_edges'))
    boundary.update(overlap_left=overlap.get('left'), overlap_top=overlap.get('top'))
    return DetectionCandidate(
        candidate_id=candidate_id, kind="det",
        status=STATUS_ACCEPTED if ok else STATUS_REJECTED,
        rejection_reason=reason,
        image_sha256=ident.image_sha256, frame_id=ident.frame_id,
        detector=dict(detector_dict),
        scale_id=ident.scale_id, tile_id=ident.tile_id,
        pass_role=pass_role,
        engine_polygon=poly_in,
        engine_input_size=ident.input_size,
        engine_bbox=polygon_bbox(poly_in),
        score=score, score_semantics=score_semantics,
        raw_access=detector_dict.get("raw_access") or RAW_ACCESS_ENGINE_FILTERED,
        normalized_polygon=norm, source_polygon=src,
        source_bbox=polygon_bbox(src) if src else None,
        transform_ref=tile_spec_dict["transform_chain"],
        tile_output_size=tuple(tile_spec_dict.get("output_size") or ()),
        boundary=boundary,
        padded=bool(padding.get("applied", False)),
        evidence_refs=tuple(evidence_refs),
        warnings=ident.warnings,
    )


# ---------------------------------------------------------------------------
# DetectionBatch / Budget / ExecutionReport / Result (Task 2/7)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectionBatch:
    """Một lần gọi inference cho tối đa N tile (bounded). Metadata-only."""

    batch_id: str
    detector: str                    # detector name
    device: str
    tile_ids: tuple
    n_tiles: int
    n_candidates: int                # accepted + rejected tạo ra từ batch
    seconds: float
    cache_hits: int
    warnings: tuple = ()

    def to_dict(self) -> dict:
        return {
            "batch_id": self.batch_id, "detector": self.detector, "device": self.device,
            "tile_ids": list(self.tile_ids), "n_tiles": self.n_tiles,
            "n_candidates": self.n_candidates, "seconds": round(self.seconds, 6),
            "cache_hits": self.cache_hits, "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class DetectionBudget:
    """Ngân sách thực thi detection (Task 7). Hard: kiểm tra TRƯỚC khi launch
    batch kế tiếp — không bao giờ vượt để 'giữ coverage'; phần chưa xử lý được
    báo cáo tường minh (unprocessed_tiles). Advisory: ghi vi phạm, không cắt."""

    max_tiles_per_image: int | None = None
    max_inference_calls: int | None = None
    inference_time_budget_seconds: float | None = None

    def to_dict(self) -> dict:
        return {
            "max_tiles_per_image": self.max_tiles_per_image,
            "max_inference_calls": self.max_inference_calls,
            "inference_time_budget_seconds": self.inference_time_budget_seconds,
            "enforcement": dict(DETECTION_BUDGET_ENFORCEMENT),
        }


@dataclass(frozen=True)
class DetectionExecutionReport:
    """Báo cáo thực thi MỘT ảnh (Task 7). Geometric coverage ≠ complete text
    detection: report mô tả cái ĐÃ xử lý, không tuyên bố đã thấy hết chữ."""

    state: str                       # ProcessingState value
    image_sha256: str
    frame_id: int
    detector: dict | None            # DetectorIdentity.to_dict()
    planned_tiles: int
    processed_tiles: int
    unprocessed_tiles: tuple         # tile_id chưa inference (budget/hủy/lỗi)
    tiles_by_scale: dict
    accepted_candidates: int
    rejected_candidates: int
    score_stats: dict | None         # {"n", "min", "max", "mean"} — None nếu không score
    budget: dict
    budget_status: str               # "within" | "exhausted" | "not_limited"
    limiting_budgets: tuple
    partial_reasons: tuple
    init_seconds: float | None
    predict_seconds: float
    device: str
    gpu_memory_mb: dict | None       # {"allocated", "reserved"} — adapter cung cấp, None nếu CPU
    note: str = ("Báo cáo thực thi, không phải bằng chứng phát hiện đủ chữ; "
                 "coverage hình học ≠ text detection hoàn chỉnh (spec Phase 03 §9).")

    def to_dict(self) -> dict:
        return {
            "state": self.state, "image_sha256": self.image_sha256,
            "frame_id": self.frame_id, "detector": self.detector,
            "planned_tiles": self.planned_tiles, "processed_tiles": self.processed_tiles,
            "unprocessed_tiles": list(self.unprocessed_tiles),
            "tiles_by_scale": self.tiles_by_scale,
            "accepted_candidates": self.accepted_candidates,
            "rejected_candidates": self.rejected_candidates,
            "score_stats": self.score_stats,
            "budget": self.budget, "budget_status": self.budget_status,
            "limiting_budgets": list(self.limiting_budgets),
            "partial_reasons": list(self.partial_reasons),
            "init_seconds": self.init_seconds, "predict_seconds": round(self.predict_seconds, 6),
            "device": self.device, "gpu_memory_mb": self.gpu_memory_mb,
            "note": self.note,
        }


@dataclass(frozen=True)
class DetectionResult:
    """Trả về của detection stage cho MỘT ảnh: state + candidates + report + events."""

    state: str                       # ProcessingState value
    image_sha256: str
    frame_id: int
    candidates: tuple                # DetectionCandidate accepted
    rejected: tuple                  # DetectionCandidate rejected (giữ bằng chứng)
    batches: tuple                   # DetectionBatch
    report: DetectionExecutionReport
    events: tuple = ()

    def to_dict(self) -> dict:
        return {
            "detection_version": DETECTION_VERSION,
            "state": self.state, "image_sha256": self.image_sha256,
            "frame_id": self.frame_id,
            "candidates": [c.to_dict() for c in self.candidates],
            "rejected": [c.to_dict() for c in self.rejected],
            "batches": [b.to_dict() for b in self.batches],
            "report": self.report.to_dict(),
            "events": [e.to_dict() for e in self.events],
        }

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)
