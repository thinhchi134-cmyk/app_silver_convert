"""Controller tối thiểu Phase 01 (Task 8): ảnh -> ImageProfile tái lập được.

Thứ tự stage: load -> geometry -> global_quality -> local_quality
-> text_presence_hints (tùy chọn). Semantic routing (SigLIP) CHƯA triển khai
ở Phase 01 — nếu bật config, chỉ ghi event deferred (không placeholder module).

Ý nghĩa state:
- SUCCESS: mọi stage bắt buộc xong.
- PARTIAL : stage tùy chọn (text hints) lỗi; measurement khác giữ nguyên.
- FAILED  : load/required stage lỗi -> profile=None, chỉ có events.
- NOT_APPLICABLE: input ngoài phạm vi raster (vector).

Budget nền tảng (BudgetLedger): vượt ngân sách -> event warning + dừng các
stage tùy chọn còn lại; stage bắt buộc không bị cắt giữa chừng ở Phase 01.
"""
from __future__ import annotations

import time

from core.aero import AERO_VERSION
from core.aero.budgets import BudgetLedger
from core.aero.evidence import EvidenceStore, EvidenceRef
from core.aero.geometry import CoordinateMapper
from core.aero.loader import load_image
from core.aero.stages import (
    compute_geometry,
    compute_global_quality,
    compute_local_quality,
    compute_text_presence_hints,
)
from core.aero.types import (
    AeroConfig,
    AeroEvent,
    EventLevel,
    ImageProfile,
    ProcessingState,
    ProfileResult,
    StageLatency,
)

AERO_PROFILE_VERSION = f"aero-profile-{AERO_VERSION}"


def _ev(stage: str, level: EventLevel, code: str, message: str, detail=None) -> AeroEvent:
    return AeroEvent(stage=stage, level=level, code=code, message=message, detail=detail)


def profile_image(path, config: AeroConfig | None = None) -> ProfileResult:
    """Profile một file ảnh. Không sửa file; không persist nội dung."""
    config = config or AeroConfig()
    ledger = BudgetLedger(stage_time_budget_seconds=config.stage_time_budget_seconds,
                          total_time_budget_seconds=config.total_time_budget_seconds)
    store = EvidenceStore(persist_content=config.persist_content)
    events: list[AeroEvent] = []
    latencies: list[StageLatency] = []

    def timed(stage: str, fn):
        t0 = time.perf_counter()
        try:
            return fn()
        finally:
            seconds = time.perf_counter() - t0
            ledger.record(stage, seconds)
            latencies.append(StageLatency(stage=stage, seconds=round(seconds, 6)))

    def budget_warning(stage: str) -> AeroEvent | None:
        if ledger.stage_exceeded(stage) or ledger.total_exceeded():
            return _ev("controller", EventLevel.WARNING, "budget_exceeded",
                       f"vượt ngân sách sau stage '{stage}' — dừng stage tùy chọn còn lại.",
                       ledger.to_dict())
        return None

    # --- Stage: load ---------------------------------------------------------
    outcome = timed("load", lambda: load_image(path, config))
    events.extend(outcome.events)
    if outcome.state is ProcessingState.NOT_APPLICABLE:
        return ProfileResult(
            state=ProcessingState.NOT_APPLICABLE,
            profile=ImageProfile(
                profile_version=AERO_PROFILE_VERSION,
                state=ProcessingState.NOT_APPLICABLE,
                input=outcome.input.to_dict() if outcome.input else None,
                events=tuple(events),
                stage_latencies=tuple(latencies),
                budgets=ledger.to_dict(),
            ),
            events=tuple(events),
        )
    if outcome.state is ProcessingState.FAILED or outcome.image is None:
        return ProfileResult(state=ProcessingState.FAILED, profile=None,
                             events=tuple(events))

    image = outcome.image
    evidence = outcome.evidence
    state = ProcessingState.SUCCESS

    # Evidence: metadata-only (hash + kích thước); store snapshot không mang nội dung.
    store.add(EvidenceRef(kind="image_sha", sha256=evidence.input.sha256,
                          meta={"bytes": evidence.input.bytes,
                                "format": evidence.format}))
    if config.persist_content:
        events.append(_ev("controller", EventLevel.ERROR, "persist_content_disabled",
                          "persist_content=True bị từ chối ở Phase 01 tới khi có "
                          "privacy & retention policy được duyệt (Amendment 7); "
                          "chỉ persist metadata.", {"requested": True}))
        store = EvidenceStore(persist_content=False)
        store.add(EvidenceRef(kind="image_sha", sha256=evidence.input.sha256,
                              meta={"bytes": evidence.input.bytes,
                                    "format": evidence.format}))
        state = ProcessingState.PARTIAL

    evidence_dict = {**evidence.to_dict(), "store": store.snapshot()}

    # --- Stage: geometry ------------------------------------------------------
    geometry = timed("geometry", lambda: compute_geometry(evidence))
    mapper = CoordinateMapper(evidence.source_size[0], evidence.source_size[1],
                              evidence.exif_orientation)

    # --- Stage: global_quality --------------------------------------------------
    global_quality = timed("global_quality",
                           lambda: compute_global_quality(image, config))

    # --- Stage: local_quality ---------------------------------------------------
    local_quality = timed("local_quality",
                          lambda: compute_local_quality(image, mapper, config))

    # --- Stage tùy chọn: text_presence_hints ------------------------------------
    text_hints = None
    if config.include_text_presence_hints:
        warn = budget_warning("local_quality")
        if warn:
            events.append(warn)
        else:
            try:
                text_hints = timed("text_presence_hints",
                                   lambda: compute_text_presence_hints(image, config))
            except Exception as exc:  # noqa: BLE001 — stage tùy chọn: PARTIAL, giữ phần còn lại
                state = ProcessingState.PARTIAL
                events.append(_ev(
                    "text_presence_hints", EventLevel.ERROR, "optional_stage_failed",
                    f"stage tùy chọn lỗi: {type(exc).__name__}: {exc}",
                    {"state_impact": "partial"}))

    # --- Semantic routing: deferred (chưa triển khai Phase 01) ---------------------
    if config.siglip_enabled:
        events.append(_ev(
            "semantic_routing", EventLevel.WARNING, "siglip_deferred",
            "SigLIP semantic routing chưa triển khai ở Phase 01 (transformers không "
            "có trong .venv-gpu, không checkpoint); ghi nhận trì hoãn, xem DECISION_LOG. "
            "Không có adapter placeholder.", {"config_siglip_enabled": True}))

    profile = ImageProfile(
        profile_version=AERO_PROFILE_VERSION,
        state=state,
        input=evidence.input.to_dict(),
        evidence=evidence_dict,
        geometry=geometry,
        global_quality=global_quality,
        local_quality=local_quality,
        text_presence_hints=text_hints,
        events=tuple(events),
        stage_latencies=tuple(latencies),
        budgets=ledger.to_dict(),
    )
    return ProfileResult(state=state, profile=profile, events=tuple(events))


# ---------------------------------------------------------------------------
# Phase 02 — plan flow (Task 9): KHÔNG detection/recognition, KHÔNG persist pixel
# ---------------------------------------------------------------------------

def plan_image(path, config: AeroConfig | None = None) -> "PlanResult":
    """Load → quality context (metadata-only) → plan_resolution."""
    config = config or AeroConfig()
    return plan_from_outcome(load_image(path, config), config)


def plan_from_outcome(outcome, config: AeroConfig | None = None) -> "PlanResult":
    """Planning từ LoadOutcome đã có (tránh load lại ảnh lớn).

    Cùng input + config ⇒ cùng plan (hình học xác định, không RNG/thời gian
    trong contract). Quality CHỈ được ghi vào plan như context (chưa calibration
    → không routing). Ảnh chuẩn hóa chỉ sống in-process; không ghi pixel ra đĩa.
    """
    from core.aero.resolution import PlannerInput, PlanResult, plan_resolution

    config = config or AeroConfig()
    t0 = time.perf_counter()
    events: list[AeroEvent] = list(outcome.events)

    if outcome.state is ProcessingState.NOT_APPLICABLE:
        events.append(_ev("controller", EventLevel.INFO, "plan_not_applicable",
                          "input ngoài phạm vi raster planning (vd: EMF) — không có plan."))
        return PlanResult(ProcessingState.NOT_APPLICABLE.value, None, (),
                          tuple(events), time.perf_counter() - t0)
    if outcome.state is ProcessingState.FAILED or outcome.image is None:
        return PlanResult(ProcessingState.FAILED.value, None, (),
                          tuple(events), time.perf_counter() - t0)

    evidence = outcome.evidence
    # quality context: dùng lại stage Phase 01 — chỉ GHI LẠI, không quyết định gì
    quality_summary = None
    try:
        gq = compute_global_quality(outcome.image, config)
        quality_summary = {
            "source": "phase01_global_quality — chỉ ghi context, không routing "
                      "(chưa calibration, P11/P16)",
            "analysis_resolution": gq["analysis_resolution"],
            "blur": gq["blur"]["value"],
            "noise": gq["noise"]["value"],
            "brightness_mean": gq["brightness"]["mean"],
            "contrast_std": gq["contrast"]["std"],
        }
    except Exception:  # noqa: BLE001 — planning không phụ thuộc quality measurement
        quality_summary = None

    inp = PlannerInput(
        image_sha256=evidence.input.sha256,
        normalized_size=evidence.normalized_size,
        frame_id=0,
        quality_summary=quality_summary,
    )
    result = plan_resolution(inp, config)
    merged = tuple(events) + tuple(result.events)
    return PlanResult(result.state, result.plan, result.coverage_reports,
                      merged, time.perf_counter() - t0)


def detect_and_arbitrate(path, arbitration_config=None, **detection_options):
    """Explicit standalone AERO flow. Production routing remains disabled."""
    from core.aero.detect_stage import run_detection
    from core.aero.arbitrate_stage import after_detection
    detection = run_detection(path, **detection_options)
    return detection, after_detection(detection, arbitration_config)
