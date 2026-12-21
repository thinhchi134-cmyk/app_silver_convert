"""Contracts Phase 09 — Occlusion & Missing Text Analysis (recovery tối thiểu).

Phạm vi operator (18/12/2026): subsystem recovery TỐI THIỂU, bounded — tiêu thụ
evidence chưa giải từ Phase 06/07/08, phân loại nghi vấn missing/clipped/
occluded/unreadable, retry có kiểm soát bằng CHÍNH các stage hiện có
(recognition/verification), phục hồi từ pixels gốc khi có, bảo toàn evidence
gốc + ledger provenance. KHÔNG LLM, KHÔNG inpainting, KHÔNG sinh text bịa,
KHÔNG Phase 10.

Amendment 3 (MASTER_SPEC): visual recovery từ pixels có thể đạt `verified`
SAU KHI qua evidence validation (re-verify đồng thuận/gate — Phase 08);
context-only reconstruction LUÔN `inferred`. Phạm vi tối thiểu Phase 09
KHÔNG triển khai contextual reconstruction (rủi ro fabricate — spec §9);
mọi method hiện có đều đòi pixels thật.

Ngưỡng phân loại crop là quy ước đã established của Phase 06 (PreprocessingConfig:
`blank_range=3` cho uniform/blank, `blur_limit=90` cho low-laplacian) — mirror
bằng constants tại đây để recovery import nhẹ (numpy-only); tests assert
parity với PreprocessingConfig, không bịa ngưỡng mới.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.aero.imaging.metrics import laplacian_variance, to_luminance

RECOVERY_VERSION = "aero-recovery-09"
STAGE = "recover"

# --- Phân loại gap (spec §3 — 5 loại + unknown, định nghĩa viết tại đây) -----
# detector_omission : detection bỏ sót vùng có chữ — CHỈ từ gap hint tường minh
#                     của upstream; KHÔNG BAO GIỜ suy từ empty detection (X7:
#                     empty output ≠ no-text).
# boundary_clipping : region/bbox sát hoặc cắt biên ảnh (flag `clipped` Phase 06
#                     hoặc box chạm biên trong margin_px) — chữ có thể bị cắt.
# blur_loss         : crop có ink nhưng độ nét cục bộ thấp (laplacian_variance
#                     dưới ngưỡng blur_limit Phase 06) — thông tin mờ do blur.
# partial_occlusion : crop có MỘT PHẦN bị khối đồng nhất (quadrant uniform) đè
#                     lên phần còn lại có ink — che phủ một phần.
# opaque_occlusion  : crop đồng nhất hoàn toàn (ptp ≤ blank_range Phase 06) tại
#                     vùng đáng lẽ có chữ — che phủ đặc (tem/chữ ký/che kín);
#                     không bao giờ "phục hồi nhìn xuyên" (spec §15).
# unknown           : không đủ evidence kết luận — review, không suy đoán.
CLASS_DETECTOR_OMISSION = "detector_omission"
CLASS_BOUNDARY_CLIPPING = "boundary_clipping"
CLASS_BLUR_LOSS = "blur_loss"
CLASS_PARTIAL_OCCLUSION = "partial_occlusion"
CLASS_OPAQUE_OCCLUSION = "opaque_occlusion"
CLASS_UNKNOWN = "unknown"
CLASSIFICATIONS = (CLASS_DETECTOR_OMISSION, CLASS_BOUNDARY_CLIPPING,
                   CLASS_BLUR_LOSS, CLASS_PARTIAL_OCCLUSION,
                   CLASS_OPAQUE_OCCLUSION, CLASS_UNKNOWN)

# --- kinds tín hiệu ----------------------------------------------------------
KIND_UNREADABLE = "unreadable_region"        # Phase 07: region recognized nhưng engine trả rỗng/sai
KIND_BUDGET = "budget_skipped_region"        # Phase 07: budget cắt giữa region
KIND_NO_BUFFER = "no_buffer_region"          # Phase 07: buffer variant không retained
KIND_NO_VARIANTS = "no_variants_region"      # Phase 07: region không có variant nào
KIND_UNRESOLVED = "unresolved_candidate"     # Phase 08: candidate unresolved (conflict/gate/flags)
KIND_CLIPPED = "clipped_region"              # Phase 06: record clipped=True
KIND_EMPTY_DETECTION = "empty_detection"     # 0 region/0 candidate — KHÔNG kết luận missing text
KIND_GAP_HINT = "gap_hint"                   # hint tường minh (input/replay JSON)

# --- trạng thái recovery candidate (Amendment 3) -----------------------------
STATE_VERIFIED = "verified"          # chỉ khi re-verify (Phase 08) xác nhận bằng evidence
STATE_INFERRED = "inferred"          # có pixels thật + engine đọc ra, chưa có evidence độc lập
STATE_REVIEW = "review_required"     # không pixels / gate từ chối / budget cắt / không kết luận được

# --- method phục hồi (spec §3; "contextual" KHÔNG triển khai — xem docstring) -
METHOD_REDETECTION = "redetection"
METHOD_VARIANTS = "variants"
RECOVERY_METHODS = (METHOD_REDETECTION, METHOD_VARIANTS)

# Mirror PreprocessingConfig defaults (blank_range=3, blur_limit=90) — parity
# được tests/test_aero_recovery.py assert; KHÔNG phải ngưỡng mới.
BLANK_RANGE = 3.0
BLUR_LIMIT = 90.0

LIMITATIONS = (
    "Contextual reconstruction (suy từ ngữ cảnh) KHÔNG triển khai trong phạm vi "
    "tối thiểu Phase 09 — method duy nhất là redetection/variants từ pixels thật.",
    "Phân loại occlusion/blur là heuristic theo quy ước Phase 06 (blank_range/"
    "blur_limit), chưa validate bằng GT; confidence_note bắt buộc trên mọi "
    "candidate.",
    "Empty detection không bao giờ thành kết luận 'không có chữ' (X7) — chỉ "
    "unknown + review, người xác minh GT mới kết luận.",
    "Opaque occlusion không phục hồi 'nhìn xuyên' (spec §15) — chỉ ghi nhận + "
    "review_required.",
    "LLM/VLM query cho classification (spec §5, experimental) không chạy — "
    "llm_calls_used=0 cố định.",
)


@dataclass(frozen=True)
class RecoveryOptions:
    """Budget CỨNG + công tắc recovery — không vòng lặp tự do (spec §8)."""

    max_gap_signals: int = 8        # tối đa signal đưa vào recovery attempt
    max_redetections: int = 4       # tối đa lần redetect cục bộ
    max_recognitions: int = 8       # tối đa lần recognize retry (mọi method)
    max_reverify_calls: int = 4     # tối đa lần gọi re-verify (Phase 08)
    margin_px: int = 2              # biên ảnh coi là 'sát biên' cho clipping
    redetect_margin_px: int = 48    # mở rộng context quanh box khi redetect
    enable_redetection: bool = True
    enable_variant_retry: bool = True

    def to_dict(self) -> dict:
        return dict(max_gap_signals=self.max_gap_signals,
                    max_redetections=self.max_redetections,
                    max_recognitions=self.max_recognitions,
                    max_reverify_calls=self.max_reverify_calls,
                    margin_px=self.margin_px,
                    redetect_margin_px=self.redetect_margin_px,
                    enable_redetection=self.enable_redetection,
                    enable_variant_retry=self.enable_variant_retry,
                    recovery_version=RECOVERY_VERSION)


@dataclass(frozen=True)
class RecoverySignal:
    """Một nghi vấn missing/clipped/occluded/unreadable thu từ evidence upstream.
    `classification` ban đầu CHỈ từ metadata (clipped flag/hint); stage refine
    bằng pixels khi có. `expected_text=None` = không kết luận được (empty
    detection) — schema spec ghi bool; để None là trung thực, ghi DECISION_LOG."""

    signal_id: str
    kind: str
    region: str | None
    box: tuple | None               # (x0, y0, x1, y1) pixel ảnh nguồn nếu biết
    image_size: tuple | None        # (W, H) frame đã giải
    expected_text: bool | None
    classification: str
    classification_evidence: tuple  # quy tắc nào nổ (nguyên văn, có provenance)
    detail: dict                    # reasons/flags upstream — BẤT BIẾN, giữ nguyên

    def to_dict(self) -> dict:
        return {"signal_id": self.signal_id, "kind": self.kind,
                "region": self.region, "box": self.box,
                "image_size": self.image_size,
                "expected_text": self.expected_text,
                "classification": self.classification,
                "classification_evidence": list(self.classification_evidence),
                "detail": dict(self.detail)}


@dataclass(frozen=True)
class RecoveryAttempt:
    """Một dòng ledger — MỌI attempt (kể cả thất bại) đều được ghi (spec §8)."""

    attempt_id: str
    signal_id: str
    method: str
    engine: str | None
    outcome: str                    # recovered|no_text|redetect_no_regions|no_pixels|
                                    # budget_cut|no_recovery_opaque|not_attempted|error
    consumed: dict                  # snapshot budget tại attempt
    note: str

    def to_dict(self) -> dict:
        return {"attempt_id": self.attempt_id, "signal_id": self.signal_id,
                "method": self.method, "engine": self.engine,
                "outcome": self.outcome, "consumed": dict(self.consumed),
                "note": self.note}


@dataclass(frozen=True)
class RecoveryCandidate:
    """Text phục hồi — LUÔN kèm provenance; không bao giờ thay thế text gốc."""

    candidate_id: str
    signal_id: str
    region: str | None
    text: str
    method: str                     # redetection | variants
    state: str                      # verified | inferred | review_required
    engine: str | None
    grounding: str                  # "pixels" (đọc từ pixels gốc) | "unavailable"
    confidence_note: str
    evidence: tuple                 # refs: engine:variant / bbox / reverify status.
                                    # Phase 10: payload reverify dùng buffer key
                                    # resolve được (stage ghi riêng
                                    # `buffer_ref` — variant key hoặc
                                    # "recover:{signal_id}" trong
                                    # `_reverify_buffers` của payload).

    def to_dict(self) -> dict:
        return {"candidate_id": self.candidate_id, "signal_id": self.signal_id,
                "region": self.region, "text": self.text, "method": self.method,
                "state": self.state, "engine": self.engine,
                "grounding": self.grounding,
                "confidence_note": self.confidence_note,
                "evidence": list(self.evidence)}


@dataclass(frozen=True)
class RecoveryExecutionReport:
    """Báo cáo thực thi recovery — deterministic (không timestamp)."""

    state: str                      # success|partial|failed|not_applicable
    image_sha256: str
    frame_id: int
    signals: int
    gaps: int
    recovered: int                  # candidate có state verified|inferred
    review_required: int
    outcomes: dict
    budget_consumed: dict
    llm_calls_used: int             # luôn 0
    recovery_version: str = RECOVERY_VERSION

    def to_dict(self) -> dict:
        return {"state": self.state, "image_sha256": self.image_sha256,
                "frame_id": self.frame_id, "signals": self.signals,
                "gaps": self.gaps, "recovered": self.recovered,
                "review_required": self.review_required,
                "outcomes": dict(self.outcomes),
                "budget_consumed": dict(self.budget_consumed),
                "llm_calls_used": self.llm_calls_used,
                "recovery_version": self.recovery_version}


@dataclass(frozen=True)
class MissingTextReport:
    """Output spec §3 — region_gaps + recovery_candidates + uncertainty."""

    region_gaps: tuple              # tuple[dict] — gap_id/between/expected_text/
                                    # classification/evidence/disposition
    recovery_candidates: tuple      # tuple[RecoveryCandidate]
    uncertainty: dict

    def to_dict(self) -> dict:
        return {"region_gaps": [dict(g) for g in self.region_gaps],
                "recovery_candidates": [c.to_dict() for c in self.recovery_candidates],
                "uncertainty": dict(self.uncertainty)}


@dataclass(frozen=True)
class RecoveryResult:
    state: str
    image_sha256: str
    frame_id: int
    missing_text_report: MissingTextReport
    report: RecoveryExecutionReport
    signals: tuple = ()             # tuple[RecoverySignal] — evidence gốc bất biến
    ledger: tuple = ()              # tuple[RecoveryAttempt]
    events: tuple = ()

    def to_dict(self) -> dict:
        return {"recovery_version": RECOVERY_VERSION, "state": self.state,
                "image_sha256": self.image_sha256, "frame_id": self.frame_id,
                "missing_text_report": self.missing_text_report.to_dict(),
                "report": self.report.to_dict(),
                "signals": [s.to_dict() for s in self.signals],
                "ledger": [a.to_dict() for a in self.ledger],
                "events": [e.to_dict() for e in self.events]}

    def to_json(self, **kwargs) -> str:
        import json
        return json.dumps(self.to_dict(), ensure_ascii=False, **kwargs)


# ---------------------------------------------------------------------------
# Heuristic phân loại crop — THUẦN, quy ước Phase 06 (blank_range/blur_limit)
# ---------------------------------------------------------------------------

def crop_metrics(crop) -> dict | None:
    """(ptp, laplacian_variance, quadrant_ptps) của crop uint8 HxWx3. None nếu
    crop không đọc được. ptp ≤ BLANK_RANGE ⇔ đồng nhất (quy ước `blank` Phase 06)."""
    try:
        gray = to_luminance(np.asarray(crop))
    except (ValueError, TypeError):
        return None
    g = np.rint(gray).astype(np.uint8)
    h, w = g.shape
    quads = []
    if h >= 2 and w >= 2:
        for part in (g[:h // 2, :w // 2], g[:h // 2, w - w // 2:],
                     g[h - h // 2:, :w // 2], g[h - h // 2:, w - w // 2:]):
            if part.size:
                quads.append(float(np.ptp(part)))
    return {"ptp": float(np.ptp(g)), "lap_var": laplacian_variance(gray),
            "quad_ptps": quads, "shape": (h, w)}


def classify_crop(crop, box=None, image_size=None, margin_px=2) -> tuple:
    """(classification, evidence) từ pixels crop + geometry. Thứ tự quy tắc
    (tất định, tài liệu hóa): clipping → opaque → partial → blur → unknown.
    Không có crop/geometry đủ → giữ nguyên unknown (metadata đã xử ở stage)."""
    if crop is None:
        return CLASS_UNKNOWN, ()
    evidence = []
    if box is not None and image_size is not None:
        W, H = image_size
        x0, y0, x1, y1 = box
        if x0 <= margin_px or y0 <= margin_px or x1 >= W - margin_px or y1 >= H - margin_px:
            evidence.append("box_touches_border_within_margin")
            return CLASS_BOUNDARY_CLIPPING, tuple(evidence)
    m = crop_metrics(crop)
    if m is None:
        return CLASS_UNKNOWN, ()
    if m["ptp"] <= BLANK_RANGE:
        evidence.append(f"crop_uniform_ptp={m['ptp']:.2f}<=blank_range={BLANK_RANGE}")
        return CLASS_OPAQUE_OCCLUSION, tuple(evidence)
    if m["quad_ptps"]:
        uniform = [q <= BLANK_RANGE for q in m["quad_ptps"]]
        if any(uniform) and not all(uniform):
            evidence.append(f"mixed_quadrants_uniform={sum(uniform)}/{len(uniform)}"
                            f"_blank_range={BLANK_RANGE}")
            return CLASS_PARTIAL_OCCLUSION, tuple(evidence)
    if m["lap_var"] is not None and m["lap_var"] < BLUR_LIMIT:
        evidence.append(f"low_sharpness_lap_var={m['lap_var']:.1f}<blur_limit={BLUR_LIMIT}")
        return CLASS_BLUR_LOSS, tuple(evidence)
    evidence.append(f"ink_present_ptp={m['ptp']:.1f}_sharpness_ok")
    return CLASS_UNKNOWN, tuple(evidence)


def box_touches_border(box, image_size, margin_px=2) -> bool:
    """Geometry clipping thuần (dùng khi không có crop pixels)."""
    if box is None or image_size is None:
        return False
    W, H = image_size
    x0, y0, x1, y1 = box
    return bool(x0 <= margin_px or y0 <= margin_px
                or x1 >= W - margin_px or y1 >= H - margin_px)