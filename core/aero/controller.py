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

Phase 10 (Global Controller & Layout): thêm `run_ocr` — entry point hợp nhất
toàn pipeline (preprocess → recognize → verify → recover → layout → rows)
sau một state machine tường minh, global HARD budgets, cancel/timeout tại
stage boundary, bảo vệ text đã verified và reading order hình học
(UNCALIBRATED). Xem DECISION_LOG C36.
"""
from __future__ import annotations
from core.aero.regions.dedup import suppress_duplicates

import hashlib
import time
from dataclasses import dataclass, replace

from core.aero import AERO_VERSION
from core.aero.budgets import BudgetLedger, GlobalBudgets, apply_global_budgets
from core.aero.evidence import EvidenceStore, EvidenceRef
from core.aero.imaging.geometry import CoordinateMapper
from core.aero.imaging.loader import load_image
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
    from core.aero.imaging.resolution import PlannerInput, PlanResult, plan_resolution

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
    from core.aero.regions.detect_stage import run_detection
    from core.aero.regions.arbitrate_stage import after_detection
    detection = run_detection(path, **detection_options)
    return detection, after_detection(detection, arbitration_config)


def detect_and_reconstruct(path, reconstruction_config=None, **options):
    from core.aero.regions.reconstruction import reconstruct
    _, arbitration = detect_and_arbitrate(path, **options)
    return reconstruct(arbitration, reconstruction_config, path)


def detect_and_preprocess(path, preprocessing_config=None, **options):
    """Opt-in AERO flow only. Offline replay calls preprocess directly."""
    from core.aero.imaging.preprocessing import preprocess
    return preprocess(detect_and_reconstruct(path, **options), path, preprocessing_config)


def detect_and_recognize(path, preprocessing_config=None, recognition_options=None,
                         recognition_budget=None, cache=None, adapters=None, **options):
    """Opt-in AERO flow tới recognition (Phase 07). Offline replay gọi
    recognize_regions trực tiếp từ PreprocessingResult. Production routing
    vẫn tắt (AERO_ENABLED mặc định False)."""
    from core.aero.recognizers.rec_stage import recognize_regions
    prepared = detect_and_preprocess(path, preprocessing_config, **options)
    return recognize_regions(prepared, recognition_options, recognition_budget,
                             cache=cache, adapters=adapters)


def detect_and_verify(path, preprocessing_config=None, recognition_options=None,
                      recognition_budget=None, cache=None, adapters=None,
                      verify_options=None, **options):
    """Opt-in AERO flow tới verification (Phase 08). Cross-engine re-read dùng
    buffer Phase 06 + adapter pool (engine KHÁC engine đã nhận dạng) — nguồn
    evidence duy nhất cho trạng thái `verified`. Offline replay gọi
    verify_regions trực tiếp từ RecognitionResult (không pixel → không
    verified). Production routing vẫn tắt (AERO_ENABLED mặc định False)."""
    from core.aero.recognizers.rec_stage import recognize_regions
    from core.aero.quality.verify_stage import verify_regions
    prepared = detect_and_preprocess(path, preprocessing_config, **options)
    recognized = recognize_regions(prepared, recognition_options, recognition_budget,
                                   cache=cache, adapters=adapters)
    return verify_regions(recognized, verify_options, buffers=prepared.buffers,
                          adapters=adapters)


def detect_and_recover(path, preprocessing_config=None, recognition_options=None,
                       recognition_budget=None, cache=None, adapters=None,
                       verify_options=None, recovery_options=None,
                       det_adapters=None, source_array=None, reverify=None,
                       gap_hints=(), **options):
    """Opt-in AERO flow tới recovery (Phase 09). Chain: preprocess → recognize →
    verify → recover. Recovery tiêu thụ signal chưa giải từ cả ba stage trước,
    retry có kiểm soát (variant buffer Phase 06 + local redetection từ
    `source_array`/`det_adapters` khi có). `reverify` (inject Phase 08
    verify) là đường DUY NHẤT để một recovery candidate đạt `verified`
    (Amendment 3); mặc định None → candidate dừng ở `inferred` (pixel-grounded,
    chưa có evidence độc lập). Offline replay gọi `recover` trực tiếp từ
    payload JSON (không pixel → không verified). Production routing vẫn tắt
    (AERO_ENABLED mặc định False). KHÔNG LLM, KHÔNG inpainting."""
    from core.aero.recognizers.rec_stage import recognize_regions
    from core.aero.quality.verify_stage import verify_regions
    from core.aero.quality.recovery_stage import recover
    prepared = detect_and_preprocess(path, preprocessing_config, **options)
    recognized = recognize_regions(prepared, recognition_options, recognition_budget,
                                   cache=cache, adapters=adapters)
    verified = verify_regions(recognized, verify_options, buffers=prepared.buffers,
                              adapters=adapters)
    return recover(recognized, verified, recovery_options, prepared=prepared,
                   buffers=prepared.buffers, adapters=adapters,
                   det_adapters=det_adapters, source_array=source_array,
                   reverify=reverify, gap_hints=gap_hints)


# ---------------------------------------------------------------------------
# Phase 10 — Global Controller & Layout: run_ocr (entry point hợp nhất)
# ---------------------------------------------------------------------------

CONTROLLER_VERSION = "aero-controller-10"


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _tdict(x):
    if hasattr(x, "to_dict"):
        return x.to_dict()
    if isinstance(x, dict):
        return dict(x)
    return x


def _recovery_feed(recovery_result):
    """R5: danh sách ứng viên recovery đưa qua Decision Engine (KHÔNG tự phát
    hành row). rec_id deterministic theo thứ tự candidate trong báo cáo
    recovery — dùng chung giữa decision stage và build_rows."""
    out = []
    if recovery_result is None:
        return out
    all_cands = (_get(_get(recovery_result, "missing_text_report"),
                      "recovery_candidates", ()) or ())
    for i, rc in enumerate(all_cands):
        state = str(_get(rc, "state", "") or "")
        if state not in ("verified", "inferred"):
            continue
        rid = str(_get(rc, "candidate_id", "") or "") \
            or f"recovery:{_get(rc, 'signal_id', '') or 'sig'}:{i}"
        out.append({"rec_id": rid, "idx": i, "candidate": rc,
                    "region": _get(rc, "region", None),
                    "text": str(_get(rc, "text", "") or ""),
                    "state": state, "engine": _get(rc, "engine", None)})
    return out


def _cancel_requested(cancel) -> bool:
    """Duck-typing cancel: object có `.is_set()` | callable | truthy scalar."""
    if cancel is None:
        return False
    is_set = getattr(cancel, "is_set", None)
    if callable(is_set):
        return bool(is_set())
    if callable(cancel):
        return bool(cancel())
    return bool(cancel)


def _rows_meta(rows) -> list:
    """Projection metadata-only của rows cho evidence pack (Amendment 7:
    persist_content=False ⇒ pack KHÔNG mang nội dung text — chỉ hash)."""
    out = []
    for r in rows:
        text = r.get("text") or ""
        out.append({
            "row_id": r.get("row_id"), "order": r.get("order"),
            "region": r.get("region"), "state": r.get("state"),
            "engine": r.get("engine"),
            "agreement_group": r.get("agreement_group"),
            "has_text": bool(text.strip()),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()
                           if text else None,
            "bbox": list(r["bbox"]) if r.get("bbox") else None,
            "coordinate_space": r.get("coordinate_space"),
            "provenance_source": (r.get("provenance") or {}).get("source"),
            "flags": list(r.get("flags") or ()),
        })
    return out


@dataclass(frozen=True)
class ControllerOptions:
    """Công tắc stage + ngân sách global + layout options cho `run_ocr`."""

    run_verify: bool = True
    run_recovery: bool = True
    run_decision: bool = True      # AERO V3 — Final Decision Engine (stage sau recovery)
    run_layout: bool = True
    global_budgets: GlobalBudgets | None = None
    layout_options: "object | None" = None   # LayoutOptions | None

    def to_dict(self):
        return {"run_verify": self.run_verify,
                "run_recovery": self.run_recovery,
                "run_decision": self.run_decision,
                "run_layout": self.run_layout,
                "global_budgets": self.global_budgets.to_dict()
                                 if self.global_budgets is not None else None,
                "layout_options": self.layout_options.to_dict()
                                  if self.layout_options is not None else None}


@dataclass(frozen=True)
class ControllerResult:
    """Kết quả hợp nhất của `run_ocr`. Controller là module DU YẤT ghi final
    rows (ARCHITECTURE §3) — mọi stage đi qua đây, không stage nào tự ghi.

    Row schema (dict): {row_id, order, region, text (NGUYÊN VĂN, không sửa),
    state (B.3: observed|verified|inferred|review_required), engine,
    agreement_group, confidence_raw, bbox, coordinate_space="image_pixels"
    (pixel ảnh nguồn TRƯỚC EXIF — provenance Phase 06), alternatives
    (proposals Phase 08 — KHÔNG tự áp dụng), provenance
    (source=recognition|recovery + ids/evidence + decision V3), flags}.

    AERO V3: `decision` = report của Final Decision Engine (None nếu stage
    skipped/lỗi); `unresolved` = tuple[dict] vùng chưa đủ bằng chứng (bbox,
    candidates, reason) — KHÔNG mất dữ liệu, dùng cho aero_unresolved.jsonl.
    """

    state: str            # ProcessingState value
    rows: tuple           # tuple[dict] — final ordered rows
    report: dict          # ExecutionReport hợp nhất
    evidence_pack: dict   # B.4 — metadata-only mặc định (Amendment 7)
    events: tuple         # tuple[AeroEvent]
    transitions: tuple    # tuple[dict] — state machine log {from,to,stage,reason,latency_ms?}
    decision: dict | None = None   # report decision engine (AERO V3)
    unresolved: tuple = ()         # tuple[dict] — vùng conflict/unresolved (AERO V3)

    def to_dict(self):
        return {"controller_version": CONTROLLER_VERSION,
                "state": self.state,
                "rows": [dict(r) for r in self.rows],
                "report": self.report,
                "evidence_pack": self.evidence_pack,
                "events": [e.to_dict() for e in self.events],
                "transitions": [dict(t) for t in self.transitions],
                "decision": self.decision,
                "unresolved": [dict(u) for u in self.unresolved]}


def run_ocr(path, config: AeroConfig | None = None, *,
            options: ControllerOptions | None = None,
            preprocessing_config=None,
            recognition_options=None, recognition_budget=None,
            verify_options=None, recovery_options=None,
            decision_options=None,
            adapters=None, det_adapters=None, source_array=None,
            cache=None, gap_hints=(), cancel=None,
            prepared=None, recognize_fn=None, verify_fn=None, recover_fn=None,
            **detect_options) -> ControllerResult:
    """Entry point hợp nhất Phase 01–09 + layout cho MỘT ảnh (opt-in; production
    routing vẫn tắt — AERO_ENABLED mặc định False).

    Chain: (preprocess →) recognize → verify → recover → layout → final rows.
    State machine (ARCHITECTURE §4): INIT → RECONSTRUCTED → RECOGNIZED →
    VERIFIED → RECOVERING → LAYOUTED → FINALIZED; nhánh ABORTED (cancel tại
    boundary) / DEGRADED (vượt ngân sách thời gian advisory — best-so-far rows,
    semantic order) / FAILED & NOT_APPLICABLE (propagate upstream, không sinh
    rows bịa). LEGACY_HANDOFF là seam Phase 11 — Phase 10 KHÔNG gọi legacy.

    Global HARD budgets (`ControllerOptions.global_budgets`): inference calls /
    recovery attempts / pixel consumer tùy chọn / stage_attempts_limit
    (chống retry loop — mặc định 1, controller KHÔNG tự retry). Thời gian vẫn
    ADVISORY (BudgetLedger) → vượt chỉ DEGRADED, không cắt giữa stage.

    Boundary: cancel (`cancel.is_set()`/callable) và timeout chỉ được kiểm tra
    TẠI STAGE BOUNDARY (spec §8) — không cắt giữa stage.

    Reverify (Amendment 3): recovery candidate chỉ đạt `verified` qua re-verify
    Phase 08 — closure dựng tự động khi có `adapters` hoặc `verify_fn`, tiêu
    thụ `payload["_reverify_buffers"]` (gồm crop redetection) do recovery
    chuẩn bị.

    Injection seams (test/offline, KHÔNG cần engine): `prepared` (bỏ qua
    detect/preprocess), `recognize_fn(prepared, recognition_options,
    recognition_budget, cache=, adapters=)`, `verify_fn(recognized,
    verify_options, buffers=, adapters=)`, `recover_fn(recognized, verified,
    recovery_options, prepared=, buffers=, adapters=, det_adapters=,
    source_array=, reverify=, gap_hints=)`. Stage results nhận object HOẶC dict.

    BẤT BIẾN: text engine/người dùng không bị sửa bởi controller (verified
    không bao giờ bị overwrite — D13; proposals chỉ nằm ở `alternatives`);
    inputs không bị sửa; output deterministic với cùng input (latency chỉ nằm
    trong transitions, KHÔNG nằm trong hash của evidence pack)."""
    config = config or AeroConfig()
    options = options or ControllerOptions()
    gb = options.global_budgets
    stage_limit = max(1, int(getattr(gb, "stage_attempts_limit", 1) or 1))

    ledger = BudgetLedger(stage_time_budget_seconds=config.stage_time_budget_seconds,
                          total_time_budget_seconds=config.total_time_budget_seconds)
    events: list = []
    transitions: list = []
    stage_reports: dict = {}
    budget_notes: list = []

    current = "INIT"
    prepared_state = None
    recognized = None
    verified = None
    recovery = None
    decision = None
    rec_feed = []   # R5: ứng viên recovery qua decision engine (xem _recovery_feed)
    degraded = False
    partial = False
    pixels_used = None
    pixel_gate = False

    def ev(code, message, level=EventLevel.INFO, detail=None):
        events.append(_ev("controller", level, code, message, detail))

    def merge_stage_events(result):
        """Gộp AeroEvent của stage vào events controller — evidence đầy đủ
        trong ControllerResult (bất biến: chỉ extend, không sửa event gốc).
        Payload dict (fake test) không có AeroEvent → bỏ qua an toàn."""
        for e in (_get(result, "events", ()) or ()):
            if isinstance(e, AeroEvent):
                events.append(e)

    def transition(from_s, to_s, stage, reason, seconds=None):
        t = {"from": from_s, "to": to_s, "stage": stage, "reason": reason}
        if seconds is not None:
            t["latency_ms"] = round(seconds * 1000, 3)
        transitions.append(t)

    def boundary():
        """'abort' khi cancel; 'degrade' khi vượt ngân sách thời gian advisory;
        None = chạy tiếp. CHỈ gọi tại stage boundary (spec §8)."""
        if _cancel_requested(cancel):
            return "abort"
        if ledger.total_exceeded():
            return "degrade"
        return None

    def run_stage(stage, fn):
        """Chạy fn tối đa `stage_limit` lần (stage_attempts_limit — chống retry
        loop). Trả (value|None, seconds, exc|None)."""
        value = None
        last_exc = None
        t_all = time.perf_counter()
        for attempt in range(stage_limit):
            try:
                value = fn()
                last_exc = None
                if attempt:
                    ev("stage_retry_succeeded",
                       f"stage '{stage}' attempt {attempt + 1}/{stage_limit} "
                       f"thành công (stage_attempts_limit={stage_limit}).")
                break
            except Exception as exc:  # noqa: BLE001 — stage lỗi không sập controller
                last_exc = exc
                value = None
                ev("stage_attempt_failed",
                   f"stage '{stage}' attempt {attempt + 1}/{stage_limit} lỗi: "
                   f"{type(exc).__name__}: {exc}", EventLevel.ERROR,
                   {"stage": stage, "attempt": attempt + 1})
        seconds = time.perf_counter() - t_all
        ledger.record(stage, seconds)
        return value, seconds, last_exc

    def _identity():
        sha = str(_get(recognized, "image_sha256", "") or "")
        fid = _get(recognized, "frame_id", None)
        if not sha and prepared is not None:
            prov = _get(prepared, "provenance", None)
            if isinstance(prov, dict):
                sha = str(prov.get("image_sha256", "") or "")
                fid = prov.get("frame_id", fid)
        return sha, int(fid or 0)

    def _source_size():
        if prepared is not None:
            prov = _get(prepared, "provenance", None)
            if isinstance(prov, dict):
                size = prov.get("source_size")
                if size and len(size) == 2:
                    return [int(size[0]), int(size[1])]
        return None

    def region_bbox(region_key):
        """bbox pixel ảnh nguồn (TRƯỚC EXIF) của region — crop Phase 06 ưu tiên,
        rồi union `parts` polygon, rồi `box` envelope. None = không geometry."""
        rec = None
        if prepared is not None:
            regions = _get(prepared, "regions", None) or {}
            rec = regions.get(region_key) if isinstance(regions, dict) else None
        if not isinstance(rec, dict):
            return None
        crop = rec.get("crop")
        if crop:
            return tuple(float(v) for v in crop)
        parts = rec.get("parts")
        if parts:
            try:
                import numpy as np
                pts = np.concatenate([np.asarray(p, dtype=float) for p in parts])
                return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                        float(pts[:, 0].max()), float(pts[:, 1].max()))
            except Exception:  # noqa: BLE001 — geometry hỏng ⇒ không bbox
                pass
        box = rec.get("box")
        if box:
            return tuple(float(v) for v in box)
        return None

    def build_rows():
        """Rows từ recognized (decision engine chọn ứng viên theo bằng chứng)
        + recovery candidates qua decision (R5). Cluster R1: region thành viên
        không phát hành row riêng. Text NGUYÊN VĂN; proposals chỉ vào
        `alternatives`; trùng (region, text) bị suppress kèm event."""
        if recognized is None:
            return []
        cands = {str(_get(c, "rec_id", "")): c
                 for c in (_get(recognized, "candidates", ()) or ())}
        # R5: ứng viên recovery cũng là ứng viên hợp lệ để decision chọn.
        for rcv in rec_feed:
            cands.setdefault(rcv["rec_id"], {
                "rec_id": rcv["rec_id"], "region": rcv["region"],
                "engine": rcv["engine"], "text": rcv["text"],
                "confidence_raw": None, "variant_ref": "",
                "agreement_group": None, "source": "recovery"})
        ver_by_id = {}
        if verified is not None:
            for v in (_get(verified, "verifications", ()) or ()):
                ver_by_id[str(_get(v, "rec_id", ""))] = v
        decisions_by_region = {}
        if decision is not None:
            for d in (_get(decision, "decisions", ()) or ()):
                rk = str(_get(d, "region", "") or "")
                if rk:
                    decisions_by_region[rk] = d
        # R1: cluster region — thành viên không phát hành row riêng (trùng
        # detection); dữ liệu ứng viên được bảo toàn trong decision cluster.
        clusters = _get(_get(decision, "report", None), "clusters", None) or {}
        attempted_regions = {
            str(_get(u, "region", "")) for u in (_get(decision, "unresolved", ()) or ())
            if _get(u, "reread_attempted", False)
        }
        member_to_primary = {}
        primary_members = {}
        for primary, members in clusters.items():
            primary_members[str(primary)] = list(members)
            for m in members:
                if str(m) != str(primary):
                    member_to_primary[str(m)] = str(primary)
        rows: list = []
        seq = 0
        for rs in (_get(recognized, "regions", ()) or ()):
            region = str(_get(rs, "region", "") or "")
            cid = _get(rs, "consensus_id", None)
            if str(_get(rs, "status", "") or "") != "recognized" \
                    or cid is None or str(cid) not in cands:
                continue
            if region in member_to_primary:
                ev("region_cluster_merged",
                   f"Region '{region}' gộp vào cluster '{member_to_primary[region]}' "
                   f"(R1 — duplicate detection cùng vùng chữ) — không phát hành "
                   f"row trùng; ứng viên của region được bảo toàn trong "
                   f"decision của cluster.",
                   {"region": region, "primary": member_to_primary[region]})
                continue
            # AERO V3 decision engine: chọn ứng viên theo bằng chứng (thay
            # consensus neutral khi có phân xử); conflict/unresolved ⇒ row
            # review_required + provenance.decision (không mất dữ liệu).
            d = decisions_by_region.get(region)
            chosen = str(cid)
            decision_info = None
            if d is not None:
                sel = _get(d, "selected_rec_id", None)
                if sel is not None and str(sel) in cands:
                    chosen = str(sel)
                decision_info = {
                    "state": str(_get(d, "state", "") or ""),
                    "classification": _get(d, "classification"),
                    "reason": _get(d, "reason"),
                    "selected_rec_id": sel,
                    "reread_attempted": region in attempted_regions,
                    "candidates": [dict(c)
                                   for c in (_get(d, "candidates", ()) or ())],
                    "disputed": [dict(x)
                                 for x in (_get(d, "disputed", ()) or ())],
                }
            c = cands[chosen]
            v = ver_by_id.get(chosen)
            alt_list: list = []
            if v is None:
                rstate, vflags, vstatus = "observed", (), None
            else:
                st = str(_get(v, "status", "") or "")
                rstate = {"verified": "verified",
                          "inferred": "inferred"}.get(st, "review_required")
                vflags = tuple(_get(v, "flags", ()) or ())
                alt_list.extend(_tdict(p)
                                for p in (_get(v, "proposals", ()) or ()))
                vstatus = st
            if decision_info is not None:
                dstate = decision_info["state"]
                flag = {"conflict": "decision_conflict",
                        "unresolved": "decision_unresolved",
                        "verified": "decision_verified",
                        "accepted": "decision_accepted",
                        "searchable": "decision_searchable"}.get(dstate)
                if flag and flag not in vflags:
                    vflags = tuple(vflags) + (flag,)
                # R2: trạng thái row THEO quyết định mới của decision engine —
                # trạng thái verification cũ không ghi đè quyết định.
                rstate = {"verified": "verified",
                          "accepted": "observed",
                          "searchable": "searchable",
                          "deferred": "deferred"}.get(dstate,
                                                      "review_required")
            # Language routing: text first-pass bị thay bằng engine routed vẫn
            # được bảo toàn — vào alternatives của row (evidence preserved, D13).
            for fid in tuple(_get(rs, "routed_from", ()) or ()):
                fc = cands.get(str(fid))
                if fc is not None:
                    alt_list.append({
                        "proposal_id": f"language-routing-{cid}-{fid}",
                        "rec_id": str(fid),
                        "before": str(_get(fc, "text", "") or ""),
                        "proposed_text": str(_get(c, "text", "") or ""),
                        "evidence": [{"kind": "language_routing",
                                      "ref": str(_get(c, "engine", "") or "")}],
                        "gate": "language_routing",
                        "state_after": "observed",
                    })
            # Decision engine đổi ứng viên so với consensus Phase 07 ⇒ giữ
            # consensus cũ vào alternatives (evidence preserved, D13).
            if chosen != str(cid):
                old = cands[str(cid)]
                alt_list.insert(0, {
                    "proposal_id": f"decision-{cid}-{chosen}",
                    "rec_id": str(cid),
                    "before": str(_get(old, "text", "") or ""),
                    "proposed_text": str(_get(c, "text", "") or ""),
                    "evidence": [{"kind": "decision_engine",
                                  "ref": str(_get(d, "reason", "") or "")}],
                    "gate": "decision_engine",
                    "state_after": rstate,
                })
            rows.append({
                "_seq": seq, "_layout_key": region or None,
                "region": region or None,
                "text": str(_get(c, "text", "") or ""),
                "state": rstate,
                "engine": _get(c, "engine"),
                "agreement_group": _get(c, "agreement_group"),
                "confidence_raw": _get(c, "confidence_raw"),
                "bbox": region_bbox(region),
                "coordinate_space": "image_pixels",
                "alternatives": tuple(alt_list),
                "provenance": {"source": "recognition", "rec_id": chosen,
                               "variant_ref": _get(c, "variant_ref"),
                               "verification_status": vstatus,
                               **({"decision": decision_info}
                                  if decision_info is not None else {}),
                               **({"cluster_members": [
                                      {"region": m, "bbox": region_bbox(m)}
                                      for m in primary_members[region]
                                      if m != region]}
                                  if primary_members.get(region) else {})},
                "flags": list(vflags),
            })
            seq += 1
        # --- recovery rows (R5: qua decision engine — không tự phát hành) ----
        if recovery is not None:
            seen = {(r["region"], r["text"].strip()) for r in rows}
            sig_box = {}
            for sig in (_get(recovery, "signals", ()) or ()):
                b = _get(sig, "box", None)
                if b is not None:
                    sig_box[str(_get(sig, "signal_id", ""))] = tuple(b)
            for i, rc in enumerate(_get(_get(recovery, "missing_text_report"),
                                        "recovery_candidates", ()) or ()):
                rstate = str(_get(rc, "state", "") or "")
                if rstate not in ("verified", "inferred"):
                    continue
                region = _get(rc, "region", None)
                text = str(_get(rc, "text", "") or "")
                key = (region, text.strip())
                if key in seen:
                    ev("recovery_duplicate_suppressed",
                       "Recovery candidate trùng (region, text) với row hiện "
                       "có — suppress, không thêm row trùng lặp.",
                       detail={"candidate_id": _get(rc, "candidate_id")})
                    continue
                seen.add(key)
                # rid PHẢI khớp công thức trong _recovery_feed (cùng idx).
                rid = str(_get(rc, "candidate_id", "") or "") \
                    or f"recovery:{_get(rc, 'signal_id', '') or 'sig'}:{i}"
                rk = region or f"recovery:{rid}"
                # cluster R1: region thành viên dùng decision của primary.
                d = decisions_by_region.get(rk) \
                    or decisions_by_region.get(member_to_primary.get(rk, rk))
                rflags = ["recovery_candidate", "heuristic_uncalibrated"]
                decision_info = None
                if d is not None:
                    dstate = str(_get(d, "state", "") or "")
                    sel = _get(d, "selected_rec_id", None)
                    decision_info = {
                        "state": dstate,
                        "classification": _get(d, "classification"),
                        "reason": _get(d, "reason"),
                        "selected_rec_id": sel,
                        "candidates": [dict(c)
                                       for c in (_get(d, "candidates", ()) or ())],
                        "disputed": [dict(x)
                                     for x in (_get(d, "disputed", ()) or ())],
                    }
                    if sel is not None and str(sel) == rid \
                            and dstate in ("verified", "accepted"):
                        # R5: recovery được decision CHỌN có bằng chứng —
                        # trạng thái row theo quyết định (không dùng state cũ).
                        rstate = "verified" if dstate == "verified" else "observed"
                        rflags.append("decision_selected")
                    else:
                        # chưa chắc chắn ⇒ KHÔNG phát hành final — review,
                        # dữ liệu bảo toàn qua provenance.decision (R6).
                        rstate = "review_required"
                        rflags.append(
                            {"unresolved": "decision_unresolved",
                             "conflict": "decision_conflict"}.get(
                                 dstate, "decision_not_selected"))
                bbox = region_bbox(region) if region else None
                if bbox is None:
                    bbox = sig_box.get(str(_get(rc, "signal_id", "")))
                rows.append({
                    "_seq": seq, "_layout_key": region or None,
                    "region": region,
                    "text": text,
                    "state": rstate,
                    "engine": _get(rc, "engine"),
                    "agreement_group": None,
                    "confidence_raw": None,
                    "bbox": bbox,
                    "coordinate_space": "image_pixels",
                    "alternatives": (),
                    "provenance": {
                        "source": "recovery",
                        "candidate_id": _get(rc, "candidate_id"),
                        "rec_id": rid,
                        "signal_id": _get(rc, "signal_id"),
                        "method": _get(rc, "method"),
                        "grounding": _get(rc, "grounding"),
                        "evidence": list(_get(rc, "evidence", ()) or ()),
                        "note": _get(rc, "confidence_note"),
                        **({"decision": decision_info}
                           if decision_info is not None else {})},
                    "flags": rflags,
                })
                seq += 1
        # --- final verification pass (spec §5): presence + garbage ------------
        from core.aero.quality.verify_gates import garbage_flags
        for r in rows:
            text = r["text"]
            if not text.strip():
                r["flags"].append("empty_text")
                if r["state"] != "verified":
                    r["state"] = "review_required"
                continue
            gflags = garbage_flags(text)
            if gflags:
                for gf in gflags:
                    if gf not in r["flags"]:   # dedupe — flag verification có thể
                        r["flags"].append(gf)  # đã gắn cùng tên từ Phase 08
                if r["state"] == "verified":
                    # D13: controller KHÔNG overwrite state/text đã verified —
                    # chỉ flag để review.
                    r["flags"].append("garbage_flagged_verified_kept")
                else:
                    r["state"] = "review_required"
        return rows

    def assign_ids(rows, order_index=None):
        if order_index is None:
            rows.sort(key=lambda r: r["_seq"])
        else:
            rows.sort(key=lambda r: (order_index.get(r["_layout_key"],
                                                      len(order_index)),
                                     r["_seq"]))
        return _finalize_rows(rows, getattr(recognition_options, "output_minimum", 0.0))

    def build_result(state_value, rows_out, notes=(), decision=None,
                     unresolved=()):
        image_sha, frame_id = _identity()
        rows_by_state = {}
        for r in rows_out:
            rows_by_state[r["state"]] = rows_by_state.get(r["state"], 0) + 1
        report = {
            "report_version": CONTROLLER_VERSION,
            "state": state_value,
            "image_sha256": image_sha,
            "frame_id": frame_id,
            "stages": stage_reports,
            "rows_total": len(rows_out),
            "rows_by_state": rows_by_state,
            "decision": decision,
            "unresolved": [dict(u) for u in (unresolved or ())],
            "global_budgets": gb.to_dict() if gb is not None else None,
            "budget_notes": list(budget_notes),
            "pixel_consumption": {
                "pixels_used": pixels_used,
                "max_total_pixels": gb.max_total_pixels if gb is not None else None,
                "gate_triggered": pixel_gate,
            },
            "level_cap": config.level_cap,
            "llm_calls_used": 0,
            "coordinate_space": "image_pixels — pixel ảnh nguồn TRƯỚC EXIF "
                                "(provenance Phase 06); bbox layout cùng hệ",
            "notes": list(notes) + [
                "layout UNCALIBRATED (P12) — reading order là giả thuyết hình "
                "học, không phải GT",
                "occlusion classification (Phase 09) là giả thuyết chưa "
                "calibration ở mọi row recovery",
                "confidence_calibrated=None (A3) — không dùng confidence so "
                "sánh cross-engine",
                "llm_calls_used=0 — semantic gate chưa chạy (O3)",
                "empty detection ≠ không có chữ (X7)",
                "controller không tự retry stage (stage_attempts_limit); "
                "text verified không bị overwrite (D13)",
            ],
            "transitions": [dict(t) for t in transitions],
        }
        # --- evidence pack B.4 (metadata-only mặc định — Amendment 7) --------
        from core.aero.regions.detection import sha256_json
        rows_meta = _rows_meta(rows_out)
        transitions_projection = [
            {k: v for k, v in t.items() if k != "latency_ms"} for t in transitions]
        config_snapshot = {
            "aero_config": _tdict(config),
            "controller_options": options.to_dict(),
            "global_budgets": gb.to_dict() if gb is not None else None,
            "level_cap": config.level_cap,
            "stage_attempts_limit": stage_limit,
        }
        stage_states = {k: (v.get("state") if isinstance(v, dict) else None)
                        for k, v in stage_reports.items()}
        pack = {
            "pack_version": CONTROLLER_VERSION,
            "item_key": image_sha,
            "config_snapshot": config_snapshot,
            "image_evidence": {"sha256": image_sha, "frame_id": frame_id,
                               "source_size": _source_size()},
            "candidates_summary": {
                "recognition_candidates":
                    len(_get(recognized, "candidates", ()) or ())
                    if recognized is not None else 0,
                "recovery_candidates":
                    len(_get(_get(recovery, "missing_text_report"),
                             "recovery_candidates", ()) or ())
                    if recovery is not None else 0,
                "rows": len(rows_out),
            },
            "decisions": transitions_projection,
            "budget_ledger": ledger.to_dict(),
            "stage_states": stage_states,
            "hashes": {
                "config_hash": sha256_json(config_snapshot),
                "rows_hash": sha256_json(rows_meta),
                "transitions_hash": sha256_json(transitions_projection),
                "pack_hash": sha256_json({"config": config_snapshot,
                                          "transitions": transitions_projection,
                                          "rows": rows_meta,
                                          "stage_states": stage_states}),
            },
        }
        if config.persist_content:
            pack["final_rows"] = [dict(r) for r in rows_out]
        else:
            pack["final_rows_meta"] = rows_meta
            pack["content_policy"] = "metadata_only (Amendment 7: persist_content=False)"
        return ControllerResult(state_value, tuple(rows_out), report, pack,
                                tuple(events), tuple(transitions),
                                decision=decision,
                                unresolved=tuple(unresolved or ()))

    def abort(stage_name, rows_built=None):
        transition(current, "ABORTED", stage_name,
                   "cancel tại stage boundary — dừng sạch (spec §8)")
        ev("controller_aborted",
           f"Cancel tại boundary trước '{stage_name}' — dừng sạch; "
           f"rows best-so-far được đóng gói kèm evidence.", EventLevel.WARNING)
        if rows_built is None:
            rows_built = build_rows()
        return build_result(ProcessingState.ABORTED.value,
                            assign_ids(rows_built),
                            ("controller aborted — best-so-far rows",))

    # --- global hard budgets: shrink recovery trước, recognition không đói ----
    recognition_budget, recovery_options, budget_notes = apply_global_budgets(
        recognition_budget, recovery_options, gb)
    for note in budget_notes:
        ev("global_budget_applied", note, EventLevel.WARNING)
    ev("level_cap_recorded",
       f"level_cap='{config.level_cap}' — escalation theo bằng chứng CHƯA triển "
       f"khai (calibration P12 chưa có); Phase 10 chỉ ghi nhận cap.",
       detail={"level_cap": config.level_cap})

    # --- Stage: preprocessing (bắt buộc trừ khi prepared inject) --------------
    if prepared is None:
        act = boundary()
        if act == "abort":
            return abort("preprocessing")
        prepared, pseconds, pexc = run_stage(
            "preprocessing",
            lambda: detect_and_preprocess(path, preprocessing_config,
                                          **detect_options))
        if pexc is not None:
            stage_reports["preprocessing"] = {"state": "failed",
                                              "error": str(pexc)}
            transition("INIT", "FAILED", "preprocessing",
                       f"lỗi: {type(pexc).__name__}")
            return build_result(ProcessingState.FAILED.value, [],
                                ("preprocessing lỗi — không có rows",))
        prepared_state = str(_get(_get(prepared, "report"), "state", "") or "")
        pixels_used = _get(_get(prepared, "report"), "pixels", None)
        stage_reports["preprocessing"] = {
            "state": prepared_state,
            "regions": _get(_get(prepared, "report"), "regions", None),
            "pixels": pixels_used,
        }
        transition("INIT", "RECONSTRUCTED", "preprocessing",
                   "detect→arbitrate→reconstruct→preprocess hoàn tất", pseconds)
        current = "RECONSTRUCTED"
        if prepared_state == "failed":
            ev("preprocessing_failed",
               "Preprocessing failed — KHÔNG kết luận gì về text; dừng, không "
               "sinh rows.", EventLevel.ERROR)
            return build_result(ProcessingState.FAILED.value, [],
                                ("preprocessing failed — propagate",))
        if prepared_state == "not_applicable":
            return build_result(ProcessingState.NOT_APPLICABLE.value, [],
                                ("input ngoài phạm vi raster OCR (vd: vector)",))
        if prepared_state == "partial":
            partial = True
    else:
        stage_reports["preprocessing"] = {"state": "injected", "skipped": True}
        prepared_state = str(_get(_get(prepared, "report"), "state", "") or "")
        pixels_used = _get(_get(prepared, "report"), "pixels", None)
        transition("INIT", "RECONSTRUCTED", "preprocessing",
                   "prepared inject — bỏ qua detect/preprocess (test/offline)")
        current = "RECONSTRUCTED"
        if prepared_state == "failed":
            return build_result(ProcessingState.FAILED.value, [],
                                ("prepared inject state=failed — propagate",))
        if prepared_state == "not_applicable":
            return build_result(ProcessingState.NOT_APPLICABLE.value, [],
                                ("prepared inject state=not_applicable",))
        if prepared_state == "partial":
            partial = True

    # --- Stage: recognition (bắt buộc) ----------------------------------------
    act = boundary()
    if act == "abort":
        return abort("recognition")
    if recognize_fn is not None:
        recognized, rseconds, rexc = run_stage(
            "recognition",
            lambda: recognize_fn(prepared, recognition_options,
                                 recognition_budget, cache=cache,
                                 adapters=adapters))
    else:
        from core.aero.recognizers.rec_stage import recognize_regions
        recognized, rseconds, rexc = run_stage(
            "recognition",
            lambda: recognize_regions(prepared, recognition_options,
                                      recognition_budget, cache=cache,
                                      adapters=adapters))
    if rexc is not None:
        stage_reports["recognition"] = {"state": "failed", "error": str(rexc)}
        transition("RECONSTRUCTED", "FAILED", "recognition",
                   f"lỗi: {type(rexc).__name__}")
        return build_result(ProcessingState.FAILED.value, [],
                            ("recognition lỗi — không có rows",))
    rec_state = str(_get(recognized, "state", "") or "")
    merge_stage_events(recognized)
    stage_reports["recognition"] = {
        "state": rec_state,
        "regions_total": _get(_get(recognized, "report"), "regions_total", None),
        "candidates": _get(_get(recognized, "report"), "candidates", None),
    }
    if rec_state == "failed":
        ev("recognition_failed_propagated",
           "Recognition failed — KHÔNG kết luận gì về text; dừng, không sinh "
           "rows.", EventLevel.ERROR)
        transition("RECONSTRUCTED", "FAILED", "recognition",
                   "upstream state=failed — propagate")
        return build_result(ProcessingState.FAILED.value, [],
                            ("recognition failed — propagate",))
    if rec_state == "not_applicable":
        transition("RECONSTRUCTED", "NOT_APPLICABLE", "recognition",
                   "upstream not_applicable")
        return build_result(ProcessingState.NOT_APPLICABLE.value, [],
                            ("input ngoài phạm vi raster OCR",))
    if rec_state == "partial":
        partial = True
    transition("RECONSTRUCTED", "RECOGNIZED", "recognition",
               f"state={rec_state}", rseconds)
    current = "RECOGNIZED"

    buffers = (_get(prepared, "buffers", None) or {}) if prepared is not None else {}

    # --- Stage: verification (tùy chọn) ----------------------------------------
    verify_skip = None
    if not options.run_verify:
        verify_skip = "run_verify=False"
    else:
        act = boundary()
        if act == "abort":
            return abort("verification")
        if act == "degrade":
            degraded = True
            verify_skip = "degraded — ngân sách thời gian advisory vượt trước verification"
        else:
            if verify_fn is not None:
                verified, vseconds, vexc = run_stage(
                    "verification",
                    lambda: verify_fn(recognized, verify_options,
                                      buffers=buffers, adapters=adapters))
            else:
                from core.aero.quality.verify_stage import verify_regions
                verified, vseconds, vexc = run_stage(
                    "verification",
                    lambda: verify_regions(recognized, verify_options,
                                           buffers=buffers, adapters=adapters))
            if vexc is not None:
                partial = True
                ev("verification_stage_error",
                   f"Verification lỗi ({type(vexc).__name__}: {vexc}) — rows giữ "
                   f"trạng thái observed; không sửa text.", EventLevel.ERROR)
                verified = None
            else:
                v_state = str(_get(verified, "state", "") or "")
                if v_state == "partial":
                    partial = True
                merge_stage_events(verified)
                stage_reports["verification"] = {"state": v_state}
                transition(current, "VERIFIED", "verification",
                           f"state={v_state}", vseconds)
                current = "VERIFIED"
    if verify_skip:
        stage_reports["verification"] = {"state": "skipped",
                                         "reason": verify_skip}

    # --- Stage: recovery (tùy chọn) + reverify closure (Amendment 3) -----------
    recovery_skip = None
    if not options.run_recovery:
        recovery_skip = "run_recovery=False"
    else:
        act = boundary()
        if act == "abort":
            return abort("recovery")
        if act == "degrade":
            degraded = True
            recovery_skip = "degraded — ngân sách thời gian vượt trước recovery"
        else:
            if (recovery_options is None and gb is None
                    and getattr(preprocessing_config, "small_text_context", False)):
                from core.aero.quality.recovery import RecoveryOptions
                limit = min(32, max(8, len(_get(recognized, "regions", ()) or ()) // 2))
                recovery_options = RecoveryOptions(max_gap_signals=limit, max_recognitions=limit)
            # pixel gate: budget pixel toàn cục vượt ⇒ tắt consumer TÙY CHỌN
            # (redetection); variant retry trên buffer có sẵn không tốn pixel
            # decode mới nên vẫn chạy.
            if gb is not None and gb.max_total_pixels is not None \
                    and pixels_used is not None and pixels_used > gb.max_total_pixels:
                pixel_gate = True
                from core.aero.quality.recovery import RecoveryOptions
                base = recovery_options if recovery_options is not None \
                    else RecoveryOptions()
                recovery_options = replace(base, enable_redetection=False)
                ev("pixel_budget_gate",
                   f"pixels_used={pixels_used} > max_total_pixels="
                   f"{gb.max_total_pixels} — tắt redetection (consumer pixel tùy "
                   f"chọn); variant retry trên buffer có sẵn vẫn chạy.",
                   EventLevel.WARNING,
                   {"pixels_used": pixels_used,
                    "max_total_pixels": gb.max_total_pixels})
            reverify = None
            if verify_fn is not None:
                def reverify(payload):  # noqa: F811 — closure theo nhánh
                    b = payload.get("_reverify_buffers") \
                        if isinstance(payload, dict) else None
                    return verify_fn(payload, verify_options,
                                     buffers=b if b is not None else buffers,
                                     adapters=adapters)
            elif adapters:
                from core.aero.quality.verify_stage import verify_regions
                def reverify(payload):  # noqa: F811
                    b = payload.get("_reverify_buffers") \
                        if isinstance(payload, dict) else None
                    return verify_regions(payload, verify_options,
                                          buffers=b if b is not None else buffers,
                                          adapters=adapters)
            else:
                ev("reverify_unavailable",
                   "Không có adapters/verify_fn — reverify không chạy được; "
                   "recovery candidate dừng ở inferred (pixel-grounded, chưa "
                   "có evidence độc lập).")
            if recover_fn is not None:
                recovery, recseconds, recexc = run_stage(
                    "recovery",
                    lambda: recover_fn(recognized, verified, recovery_options,
                                       prepared=prepared, buffers=buffers,
                                       adapters=adapters,
                                       det_adapters=det_adapters,
                                       source_array=source_array,
                                       reverify=reverify,
                                       gap_hints=gap_hints))
            else:
                from core.aero.quality.recovery_stage import recover
                recovery, recseconds, recexc = run_stage(
                    "recovery",
                    lambda: recover(recognized, verified, recovery_options,
                                    prepared=prepared, buffers=buffers,
                                    adapters=adapters,
                                    det_adapters=det_adapters,
                                    source_array=source_array,
                                    reverify=reverify,
                                    gap_hints=gap_hints))
            if recexc is not None:
                partial = True
                ev("recovery_stage_error",
                   f"Recovery lỗi ({type(recexc).__name__}: {recexc}) — gap giữ "
                   f"nguyên trạng thái review; rows recognition không đổi.",
                   EventLevel.ERROR)
                recovery = None
            else:
                rc_state = str(_get(recovery, "state", "") or "")
                rep = _get(recovery, "report")
                merge_stage_events(recovery)
                stage_reports["recovery"] = {
                    "state": rc_state,
                    "signals": _get(rep, "signals", None),
                    "gaps": _get(rep, "gaps", None),
                    "recovered": _get(rep, "recovered", None),
                    "review_required": _get(rep, "review_required", None),
                    "budget_consumed": _get(rep, "budget_consumed", None),
                }
                if rc_state == "partial":
                    partial = True
                transition(current, "RECOVERING", "recovery",
                           f"state={rc_state}", recseconds)
                current = "RECOVERING"
    if recovery_skip:
        stage_reports["recovery"] = {"state": "skipped",
                                      "reason": recovery_skip}

    # R5: ứng viên recovery PHẢI đi qua decision engine (không bypass phát
    # hành row) — build_rows dùng chung danh sách này (rec_id ổn định).
    rec_feed = _recovery_feed(recovery)

    # --- Stage: decision (AERO V3 — Final Decision Engine) -----------------------
    # Phân xử ứng viên thành một kết quả có bằng chứng cho mỗi region; chạy
    # sau recovery, trước layout. Lỗi/skip ⇒ rows giữ consensus Phase 07/08
    # (hành vi cũ) — decision không bao giờ làm mất rows.
    if options.run_decision:
        act = boundary()
        if act == "abort":
            return abort("decision")
        if act == "degrade":
            degraded = True
            stage_reports["decision"] = {
                "state": "skipped",
                "reason": "degraded — ngân sách thời gian advisory vượt"}
            ev("decision_skipped_degraded",
               "Ngân sách thời gian vượt — bỏ qua decision engine; rows giữ "
               "consensus Phase 07/08.", EventLevel.WARNING)
        else:
            from core.aero.decision.engine import DecisionOptions, decide_regions
            if decision_options is None:
                decision_options = DecisionOptions()
            bbox_map = {}
            for rs in (_get(recognized, "regions", ()) or ()):
                rk = str(_get(rs, "region", "") or "")
                if rk and rk not in bbox_map:
                    bbox_map[rk] = region_bbox(rk)
            decision, dseconds, dexc = run_stage(
                "decision",
                lambda: decide_regions(recognized, verified,
                                       region_bboxes=bbox_map,
                                       options=decision_options,
                                       recovery=rec_feed))
            if dexc is not None:
                partial = True
                ev("decision_stage_error",
                   f"Decision engine lỗi ({type(dexc).__name__}: {dexc}) — giữ "
                   f"consensus Phase 07/08; không sửa text.", EventLevel.ERROR)
                stage_reports["decision"] = {"state": "failed",
                                             "error": str(dexc)}
                decision = None
            else:
                merge_stage_events(decision)
                drep = _get(decision, "report", None) or {}
                stage_reports["decision"] = {
                    "state": _get(decision, "state", None),
                    "counts": _get(drep, "counts", None),
                    "classifications": _get(drep, "classifications", None),
                    "unresolved": _get(drep, "unresolved", None),
                    "clusters": _get(drep, "clusters", None),
                    "grouping": _get(drep, "grouping", None),
                    "recovery": _get(drep, "recovery", None),
                    "reread": _get(drep, "reread", None),
                }
                transition(current, "DECIDED", "decision",
                           f"state={_get(decision, 'state', '')}", dseconds)
                current = "DECIDED"
    else:
        stage_reports["decision"] = {"state": "skipped",
                                     "reason": "run_decision=False"}

    # --- Rows + layout (tùy chọn) + finalize -----------------------------------
    rows_built = build_rows()
    act = boundary()
    if act == "abort":
        return abort("layout", rows_built)
    if act == "degrade" and not degraded:
        degraded = True

    from core.aero.layout import (LayoutItem, LayoutResult, reading_order,
                                  semantic_fallback_order)
    items = []
    item_ids = set()
    for rs in (_get(recognized, "regions", ()) or ()):
        region = str(_get(rs, "region", "") or "")
        if not region or region in item_ids:
            continue
        item_ids.add(region)
        items.append(LayoutItem(
            item_id=region, bbox=region_bbox(region),
            has_text=str(_get(rs, "status", "") or "") == "recognized"))
    if degraded:
        layout_result = LayoutResult(
            semantic_fallback_order(items), "fallback_semantic", 1,
            ("degraded_timeout_semantic_order", "layout_uncalibrated(P12)"))
        layout_state = "degraded"
        ev("layout_degraded",
           "Ngân sách thời gian vượt — layout fallback semantics "
           "(global y,x); best-so-far rows.", EventLevel.WARNING)
    elif not options.run_layout:
        layout_result = LayoutResult(semantic_fallback_order(items),
                                     "fallback_semantic", 1,
                                     ("layout_disabled",))
        layout_state = "disabled"
    else:
        try:
            layout_result = reading_order(items, options.layout_options)
            layout_state = "success"
        except Exception as exc:  # noqa: BLE001 — spec §10: layout lỗi ⇒ fallback
            ev("layout_error_fallback",
               f"Layout lỗi ({type(exc).__name__}: {exc}) — fallback semantic "
               f"sort (spec §10).", EventLevel.ERROR)
            layout_result = LayoutResult(
                semantic_fallback_order(items), "fallback_semantic", 1,
                ("layout_error_fallback_semantic", "layout_uncalibrated(P12)"))
            layout_state = "error_fallback"
    stage_reports["layout"] = {"state": layout_state,
                               "order_basis": layout_result.order_basis,
                               "columns": layout_result.columns,
                               "uncertainty": list(layout_result.uncertainty)}
    order_index = {iid: i for i, iid in enumerate(layout_result.order)}
    rows_out = assign_ids(rows_built, order_index)
    transition(current, "LAYOUTED", "layout",
               f"order_basis={layout_result.order_basis}", None)
    current = "LAYOUTED"

    if degraded:
        state_value = ProcessingState.DEGRADED.value
    elif partial:
        state_value = ProcessingState.PARTIAL.value
    else:
        state_value = ProcessingState.SUCCESS.value
    transition(current, "FINALIZED", "finalize", f"state={state_value}", None)
    drep = _get(decision, "report", None) if decision is not None else None
    dunres = tuple(_get(decision, "unresolved", ()) or ()) \
        if decision is not None else ()
    return build_result(state_value, rows_out, decision=drep,
                        unresolved=dunres)


def _finalize_rows(rows, minimum=0.0):
    for r in rows:
        r.pop("_seq", None)
        r.pop("_layout_key", None)
    out = suppress_duplicates(rows, minimum)
    for i, r in enumerate(out):
        r["order"] = i
        r["row_id"] = f"row-{i:03d}"
    return out
