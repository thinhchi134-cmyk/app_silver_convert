"""Recognition contracts — Phase 07 (MASTER_SPEC Phase 07 §3, metadata thuần).

NGUYÊN TẮC:
- RecCandidate = bằng chứng nhận dạng THÔ từ MỘT engine trên MỘT variant buffer
  của region. Stage KHÔNG sửa text (Phase 08), KHÔNG quyết định row cuối
  (controller), KHÔNG so sánh confidence raw giữa các engine khi chưa
  calibration (bất biến có test — spec Phase 07 §5/§12).
- `confidence_calibrated` LUÔN None cho tới khi có calibration data (GT — bị
  chặn bởi A3). `alignment` chỉ dùng cho agreement/ranking, method ghi tường
  minh "edit_distance_folded".
- Ranking evidence-based: công thức ghi trong report (`ranking_formula`),
  weight mặc định = neutral: (-kích thước agreement group, thứ tự engine pool,
  thứ tự variant — original trước). Raw confidence KHÔNG tham gia xếp hạng
  cross-engine.
- Cache key đủ chiều danh tính như detection (content × frame × engine ×
  checkpoint × config × device) — khác engine/checkpoint/config ⇒ không reuse.
- Pixel không nằm trong contract này: buffers chỉ sống in-process trong
  PreprocessingResult (Phase 06); text thô được giữ nguyên văn (raw preservation).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from core.aero.regions.detection import sha256_json
from core.aero.types import jsonable

REC_VERSION = "aero-recognition-07"

# Quy ước hard/advisory giống resolution/detection (C26):
# hard = kiểm tra THUẦN SỐ HỌC trước khi launch inference; advisory = ghi.
RECOGNITION_BUDGET_ENFORCEMENT = {
    "max_regions": "hard",
    "max_inference_calls": "hard",
    "max_engine_calls_per_region": "hard",
    "inference_time_budget_seconds": "advisory",
}

POLICY_PRIMARY_ONLY = "primary_only"
POLICY_ADAPTIVE = "adaptive"
POLICY_BOUNDED_COMPARE = "bounded_compare"
REC_POLICIES = (POLICY_PRIMARY_ONLY, POLICY_ADAPTIVE, POLICY_BOUNDED_COMPARE)

# Công thức xếp hạng neutral — weight mặc định, không tự chế theo benchmark (spec §5).
RANKING_FORMULA = ("rank key = (-agreement_group_size, engine_pool_order, "
                   "variant_order[original_first]); confidence_raw KHÔNG dùng "
                   "xếp hạng cross-engine khi chưa calibration")

ALIGNMENT_METHOD = "edit_distance_folded"


@dataclass(frozen=True)
class RecModelCard:
    """Model card của engine rec sau INIT thực tế — acceptance Phase 07 §14:
    day đủ languages/charset/limits/resource; những gì chưa verify ghi notes,
    không fabricate."""

    engine: str                       # vd "paddle_rec"
    model_name: str                   # vd "latin_PP-OCRv5_mobile_rec"
    framework: str                    # vd "paddleocr"
    framework_version: str | None = None
    languages: tuple = ()             # vd ("vie", "eng") — charset khai báo
    charset: str = ""                 # mô tả charset (provenance ghi rõ)
    limits: dict = field(default_factory=dict)
    resources: dict = field(default_factory=dict)
    checkpoint_sha256: str | None = None   # None = không hash được (ghi notes)
    score_available: bool = True
    calibrated: bool = False          # LUÔN False khi chưa có calibration data
    notes: tuple = ()

    def identity_key(self) -> str:
        return sha256_json(self.to_dict())[:32]

    def to_dict(self) -> dict:
        return {
            "engine": self.engine, "model_name": self.model_name,
            "framework": self.framework, "framework_version": self.framework_version,
            "languages": list(self.languages), "charset": self.charset,
            "limits": self.limits, "resources": self.resources,
            "checkpoint_sha256": self.checkpoint_sha256,
            "score_available": self.score_available, "calibrated": self.calibrated,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class RawRecText:
    """Payload cache cho MỘT nội dung pixel (variant buffer) + engine identity.
    Chỉ sống in-process (Amendment 7); text là nội dung OCR — không persist."""

    text: str
    confidence: float | None
    input_size: tuple          # (w, h) buffer đã đưa vào engine
    seconds: float
    warnings: tuple = ()


def rec_cache_key(image_sha256: str, frame_id: int, content_identity: str,
                  engine_key: str, config_hash: str, device: str) -> str:
    """Khóa cache rec đủ chiều danh tính (gương detection_cache_key, spec Phase 03
    Task 6 áp dụng cho rec): content (variant pixel sha + size + operation) ×
    frame × engine/checkpoint × config × device."""
    return sha256_json({
        "image_sha256": image_sha256, "frame_id": int(frame_id),
        "content_identity": content_identity, "engine_key": engine_key,
        "config_hash": config_hash, "device": device,
    })


@dataclass(frozen=True)
class RecognitionBudget:
    """Ngân sách thực thi recognition. Hard: kiểm tra trước khi launch — không
    vượt âm thầm; phần chưa xử lý báo cáo tường minh. Advisory: ghi, không cắt."""

    max_regions: int | None = None
    max_inference_calls: int | None = None
    max_engine_calls_per_region: int | None = None
    inference_time_budget_seconds: float | None = None

    def to_dict(self) -> dict:
        return {
            "max_regions": self.max_regions,
            "max_inference_calls": self.max_inference_calls,
            "max_engine_calls_per_region": self.max_engine_calls_per_region,
            "inference_time_budget_seconds": self.inference_time_budget_seconds,
            "enforcement": dict(RECOGNITION_BUDGET_ENFORCEMENT),
        }


@dataclass(frozen=True)
class RecognitionOptions:
    """Tùy chọn stage recognition — policy + ladder escalation + agreement.

    - policy: primary_only | adaptive | bounded_compare (benchmark).
    - fallback_engines: tên adapter chạy sau primary khi rung primary hết
      (adaptive) hoặc song song (bounded_compare). Mặc định ("tesseract_rec",)
      — engine không khả dụng được stage bỏ qua với event tường minh.
    - variant_retry_limit: số variant phái sinh tối đa thử lại khi primary
      lỗi/rỗng (adaptive).
    - retry_below_confidence: None = TẮT (không bịa threshold); khi set,
      candidate có confidence_raw thấp hơn cũng kích hoạt escalation.
    - agreement_threshold: skeleton_distance (edit distance unit-cost trên
      chuỗi fold) ≤ threshold ⇒ cùng agreement group (mặc định 0.0 = skeleton
      khớp tuyệt đối, không threshold tự chế).
    - language_hint: hint ngôn ngữ từ profile (hi chưa có trong pipeline —
      ghi nhận limitation); None = routing mặc định.
    """

    policy: str = POLICY_PRIMARY_ONLY
    primary_engine: str = "paddle_rec"
    fallback_engines: tuple = ("tesseract_rec",)
    variant_retry_limit: int = 1
    retry_below_confidence: float | None = None
    agreement_threshold: float = 0.0
    language_hint: str | None = None
    # Language routing (policy operator 18/12): sau consensus, probe ngôn ngữ
    # bằng text CÓ dấu của `routing_probe_engine`; region "vie" dùng text của
    # probe, region còn lại dùng `routing_nonvi_engine`. Adapter phải được inject
    # (adapters dict); thiếu ⇒ event + giữ nguyên consensus (không đoán bừa).
    language_routing: bool = False
    routing_probe_engine: str = "vietocr_rec"
    routing_nonvi_engine: str = "tesseract_rec"
    # Deskew-first (C38): variant rectify đã tồn tại từ Phase 06 (route() sinh
    # 'deskew'/'rectify' khi |orientation_deg| >= skew_deg) nhưng ladder adaptive
    # dừng ở rung đầu tiên chấp nhận được — read yếu của original nghiêng chặn
    # không cho rung deskew chạy. Khi variant đầu (original) có nghiêng đo được
    # |orientation_deg| >= góc này TỒN tại variant deskew/rectify có buffer,
    # ladder đặt variant rectified lên đầu. None = tắt (original luôn đầu).
    deskew_first_angle_deg: float | None = 2.0
    # Small-text-first (C40): cùng lỗi cấu trúc với C38 nhưng trục chiều cao —
    # original chữ nhỏ (< ngưỡng px) đọc ra garbage KHÔNG rỗng (acceptable=True)
    # nên chặn rung 'upscale'/'context*' phái sinh. Khi original cao dưới ngưỡng
    # và tồn tại variant upscale/context có buffer, ladder đặt nó lên đầu.
    # MẶC ĐỊNH None = tắt: A/B trên ảnh CAD 3.jpg (21/12) cho thấy rung upscale
    # làm SAI số nét sắc (1120→1126, 405→465) mà chữ trên nền gạch vẫn không
    # sạch — chờ A/B chứng minh trên tập ảnh khác trước khi bật default.
    upscale_first_height_px: float | None = None
    corroborate_letters: bool = False
    output_minimum: float = 0.0
    lean: bool = False
    search_text_only: bool = False

    def __post_init__(self):
        if self.policy not in REC_POLICIES:
            raise ValueError(f"policy phải thuộc {REC_POLICIES}, nhận {self.policy!r}")
        if self.variant_retry_limit < 0:
            raise ValueError("variant_retry_limit phải >= 0")
        if not 0.0 <= self.agreement_threshold <= 10.0:
            raise ValueError("agreement_threshold ngoài [0, 10]")
        if self.retry_below_confidence is not None and not 0.0 <= self.retry_below_confidence <= 1.0:
            raise ValueError("retry_below_confidence ngoài [0, 1]")
        if self.deskew_first_angle_deg is not None \
                and not 0.0 <= self.deskew_first_angle_deg <= 90.0:
            raise ValueError("deskew_first_angle_deg ngoài [0, 90] hoặc None")

    def to_dict(self) -> dict:
        return jsonable(self)


@dataclass(frozen=True)
class RecCandidate:
    """Một kết quả nhận dạng thô (spec Phase 07 §3) — text NGUYÊN VĂN từ engine."""

    rec_id: str
    region: str                    # key region của Phase 06 records
    engine: str                    # adapter name
    model_card_version: dict       # RecModelCard.to_dict()
    text: str                      # raw text, không sửa
    confidence_raw: float | None   # engine confidence CHƯA hiệu chuẩn
    confidence_calibrated: None    # LUÔN None khi chưa calibration (A3)
    alignment: dict                # {"vs_best": float|None, "method": ...}
    agreement_group: str | None    # id group agreement trong region (None = đơn độc)
    variant_ref: str               # variant_id của buffer đã nhận dạng
    language_hint: str | None
    from_cache: bool = False
    seconds: float = 0.0
    warnings: tuple = ()

    def to_dict(self) -> dict:
        return {
            "rec_id": self.rec_id, "region": self.region, "engine": self.engine,
            "model_card_version": self.model_card_version, "text": self.text,
            "confidence_raw": self.confidence_raw,
            "confidence_calibrated": self.confidence_calibrated,
            "alignment": self.alignment, "agreement_group": self.agreement_group,
            "variant_ref": self.variant_ref, "language_hint": self.language_hint,
            "from_cache": self.from_cache, "seconds": round(self.seconds, 6),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class RegionSummary:
    """Tóm tắt một region sau recognition — status tường minh, không bịa text."""

    region: str
    status: str                    # recognized | unreadable | no_buffer |
                                   # budget_skipped | no_variants
    candidate_ids: tuple = ()
    agreement_groups: dict = field(default_factory=dict)   # gid -> (rec_id, ...)
    consensus_id: str | None = None
    review_required: bool = False
    reasons: tuple = ()
    # rec_id của consensus bị language routing thay thế (evidence preserved:
    # candidate cũ vẫn nằm trong result.candidates; controller đưa text cũ vào
    # alternatives của row). Rỗng = không routing / không áp dụng.
    routed_from: tuple = ()

    def to_dict(self) -> dict:
        return {
            "region": self.region, "status": self.status,
            "candidate_ids": list(self.candidate_ids),
            "agreement_groups": {k: list(v) for k, v in self.agreement_groups.items()},
            "consensus_id": self.consensus_id,
            "review_required": self.review_required, "reasons": list(self.reasons),
            "routed_from": list(self.routed_from),
        }


@dataclass(frozen=True)
class RecExecutionReport:
    """Báo cáo thực thi recognition MỘT ảnh — mô tả cái ĐÃ chạy, không tuyên bố
    đã nhận diện đủ/nhận diện đúng chữ (chưa có GT — A3)."""

    state: str
    image_sha256: str
    frame_id: int
    policy: str
    engines: tuple                 # list[RecModelCard.to_dict()] đã init thành công
    regions_total: int
    regions_recognized: int
    regions_unreadable: int
    regions_no_buffer: int
    regions_budget_skipped: int
    candidates: int
    agreement_groups: int          # số group có ≥2 member trên toàn ảnh
    budget: dict
    budget_status: str             # within | exhausted | not_limited
    limiting_budgets: tuple
    partial_reasons: tuple
    init_seconds: dict             # engine -> seconds
    infer_seconds: float
    cache: dict                    # InferenceCache.stats()
    ranking_formula: str = RANKING_FORMULA
    calibration_note: str = ("confidence_calibrated=None: chưa có calibration data "
                             "(GT chặn bởi A3); so sánh cross-engine CHỈ dùng "
                             "agreement/hình học, không dùng raw confidence.")
    note: str = ("Báo cáo thực thi, không phải bằng chứng nhận diện đúng text; "
                 "CER/WER chỉ tính được khi có GT verified (A3).")

    def to_dict(self) -> dict:
        return {
            "state": self.state, "image_sha256": self.image_sha256,
            "frame_id": self.frame_id, "policy": self.policy,
            "engines": [dict(e) for e in self.engines],
            "regions_total": self.regions_total,
            "regions_recognized": self.regions_recognized,
            "regions_unreadable": self.regions_unreadable,
            "regions_no_buffer": self.regions_no_buffer,
            "regions_budget_skipped": self.regions_budget_skipped,
            "candidates": self.candidates, "agreement_groups": self.agreement_groups,
            "budget": self.budget, "budget_status": self.budget_status,
            "limiting_budgets": list(self.limiting_budgets),
            "partial_reasons": list(self.partial_reasons),
            "init_seconds": self.init_seconds,
            "infer_seconds": round(self.infer_seconds, 6),
            "cache": self.cache, "ranking_formula": self.ranking_formula,
            "calibration_note": self.calibration_note, "note": self.note,
        }


@dataclass(frozen=True)
class RecognitionResult:
    """Trả về của recognition stage cho MỘT ảnh."""

    state: str                     # ProcessingState value
    image_sha256: str
    frame_id: int
    candidates: tuple              # RecCandidate (thứ tự: region rồi ladder)
    regions: tuple                 # RegionSummary
    report: RecExecutionReport
    events: tuple = ()

    def to_dict(self) -> dict:
        return {
            "recognition_version": REC_VERSION,
            "state": self.state, "image_sha256": self.image_sha256,
            "frame_id": self.frame_id,
            "candidates": [c.to_dict() for c in self.candidates],
            "regions": [r.to_dict() for r in self.regions],
            "report": self.report.to_dict(),
            "events": [e.to_dict() for e in self.events],
        }

    def to_json(self, **kwargs) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


def collect_calibration_pairs(region_candidates, reference: str | None,
                              verified: bool) -> dict:
    """Interface thu cặp (engine, confidence_raw, correctness) để fit
    calibration mapping SAU NÀY (isotonic/Platt — chọn theo dữ liệu, không tiền
    định). Current: correctness = so khớp NGUYÊN VĂN provisional (chưa có
    phương án chuẩn được duyệt — ghi rõ, không fabricate thành quả thật).
    Chặn vì chưa có GT (A3): verified=False ⇒ pairs rỗng + reason."""
    if reference is None:
        return {"pairs": [], "reason": "missing_ground_truth", "provisional": True}
    if not verified:
        return {"pairs": [], "reason": "unverified_ground_truth", "provisional": True}
    pairs = [
        {"engine": c.engine, "confidence_raw": c.confidence_raw,
         "correct": c.text == reference}
        for c in region_candidates if c.text
    ]
    return {"pairs": pairs, "reason": None, "provisional": True,
            "correctness_rule": "exact_text_match (provisional — chưa duyệt)"}
