"""Detection stage — Phase 03 (Task 5/6/7): chạy detection trên plan Phase 02.

Luồng: load → plan (controller Phase 02) → adapter init (lazy, 1 lần) →
execution_order(grouped) → batch bounded → TileProvider.materialize →
InferenceCache (full identity) → adapter.detect_batch (chỉ phần miss) →
EngineDetections → build_candidate (transform MỘT lần: input-image →
normalized → source) → DetectionResult (metadata-only).

NGUYÊN TẮC BUDGET (C26 — hard kiểm tra THUẦN SỐ HỌC trước khi launch):
- `max_tiles_per_image` (hard): trần số tile đưa vào ENGINE (số công inference).
  Tile cache-hit không tốn engine nên không tính — ghi rõ; batch sắp vượt bị cắt,
  phần dư vào unprocessed_tiles, state=PARTIAL. Không bao giờ vượt để "giữ coverage".
- `max_inference_calls` (hard): trần số lần gọi detect_batch; kiểm tra ngay trước
  khi launch batch có phần miss (batch toàn hit không gọi engine).
- `inference_time_budget_seconds` (advisory): vượt ⇒ ghi event + limiting_budgets,
  không cắt coverage.
- Lỗi adapter có cấu trúc (DetectorError): batch lỗi ⇒ event ERROR + tile trong
  batch vào failed/unprocessed, TIẾP tục batch kế tiếp (mất coverage tường minh);
  init lỗi ⇒ FAILED (fallback legacy là quyết định của consumer, spec §10).

KHÁC: không arbitration/NMS/merge candidate (Phase 04); adapter do caller truyền
không bị stage close (caller owns); geometric coverage ≠ complete text detection.
"""
from __future__ import annotations

import time
import hashlib
from uuid import uuid4

from core.aero.controller import plan_from_outcome
from core.aero.regions.detection import (
    DETECTION_VERSION,
    PASS_ROLE_PRIMARY,
    STATUS_ACCEPTED,
    DetectionBatch,
    DetectionBudget,
    DetectionCandidate,
    DetectionExecutionReport,
    DetectionResult,
    DetectorConfig,
    EngineDetections,
    build_candidate,
    detection_cache_key,
)
from core.aero.regions.detectors import DetectorError, DetectorInput, create_detector
from core.aero.recognizers.inference_cache import InferenceCache, RawDetections
from core.aero.imaging.loader import load_image
from core.aero.imaging.resolution import execution_order
from core.aero.imaging.tile_provider import TileProvider
from core.aero.types import AeroConfig, AeroEvent, EventLevel, ProcessingState

STAGE = "detection"
DEFAULT_ADAPTER = "paddle_ppocr_det"


def _ev(level: EventLevel, code: str, message: str, detail: dict | None = None) -> AeroEvent:
    return AeroEvent(STAGE, level, code, message, detail)


def _report(state: str, image_sha256: str, frame_id: int, budget: DetectionBudget,
            budget_status: str, limiting: tuple, partial_reasons: tuple,
            detector: dict | None = None, planned: int = 0, processed: int = 0,
            unprocessed: tuple = (), tiles_by_scale: dict | None = None,
            accepted: int = 0, rejected: int = 0, score_stats: dict | None = None,
            init_seconds: float | None = None, predict_seconds: float = 0.0,
            device: str = "", gpu_memory_mb: dict | None = None) -> DetectionExecutionReport:
    return DetectionExecutionReport(
        state=state, image_sha256=image_sha256, frame_id=frame_id, detector=detector,
        planned_tiles=planned, processed_tiles=processed, unprocessed_tiles=unprocessed,
        tiles_by_scale=tiles_by_scale or {}, accepted_candidates=accepted,
        rejected_candidates=rejected, score_stats=score_stats, budget=budget.to_dict(),
        budget_status=budget_status, limiting_budgets=limiting,
        partial_reasons=partial_reasons, init_seconds=init_seconds,
        predict_seconds=round(predict_seconds, 6), device=device,
        gpu_memory_mb=gpu_memory_mb)


def run_detection(path, config: AeroConfig | None = None,
                  detector_config: DetectorConfig | None = None,
                  budget: DetectionBudget | None = None,
                  cache: InferenceCache | None = None, adapter=None,
                  inference_batch_size: int = 1,
                  score_semantics: str | None = None,
                  scale_ids: tuple | None = None) -> DetectionResult:
    """Detection MỘT ảnh raster theo plan Phase 02. KHÔNG fallback legacy ở đây
    (consumer quyết — spec §10).

    `scale_ids`: lọc plan chỉ giữ các scale này (benchmark so sánh chế độ
    ctx-only / native / ctx+native / multiscale — chạy độc lập, mỗi chế độ một
    cache). None = tất cả scale của plan.
    """
    config = config or AeroConfig()
    detector_config = detector_config or DetectorConfig()
    budget = budget or DetectionBudget()
    if inference_batch_size < 1:
        raise ValueError(f"inference_batch_size phải >= 1, nhận {inference_batch_size}")
    t0 = time.perf_counter()
    events: list[AeroEvent] = []

    # --- 1) load + plan (tái dùng Phase 02) ----------------------------------
    outcome = load_image(path, config)
    events.extend(outcome.events)
    if outcome.state is ProcessingState.NOT_APPLICABLE:
        events.append(_ev(EventLevel.INFO, "detection_not_applicable",
                          "input ngoài phạm vi raster (vd: EMF) — không detect."))
        return DetectionResult(
            ProcessingState.NOT_APPLICABLE.value, "", 0, (), (), (),
            _report(ProcessingState.NOT_APPLICABLE.value, "", 0, budget,
                    "not_limited", (), ("not_applicable",)),
            tuple(events))
    if outcome.state is ProcessingState.FAILED or outcome.image is None:
        events.append(_ev(EventLevel.ERROR, "load_failed",
                          "load ảnh thất bại — không detect được."))
        return DetectionResult(
            ProcessingState.FAILED.value, "", 0, (), (), (),
            _report(ProcessingState.FAILED.value, "", 0, budget,
                    "not_limited", (), ("load_failed",)),
            tuple(events))

    plan_result = plan_from_outcome(outcome, config)
    events.extend(plan_result.events)
    plan = plan_result.plan
    if plan_result.state != ProcessingState.SUCCESS.value or plan is None:
        events.append(_ev(EventLevel.ERROR, "plan_unavailable",
                          f"plan state='{plan_result.state}' — không có plan để detect."))
        return DetectionResult(
            ProcessingState.FAILED.value, "", 0, (), (), (),
            _report(ProcessingState.FAILED.value, "", 0, budget,
                    "not_limited", (), ("plan_unavailable",)),
            tuple(events))

    image_sha = plan.image_sha256
    frame_id = plan.frame_id
    if scale_ids is not None:
        from dataclasses import replace as _dc_replace
        keep = set(scale_ids)
        plan = _dc_replace(
            plan,
            scales=tuple(s for s in plan.scales if s.scale_id in keep),
            tiles=tuple(t for t in plan.tiles if t.scale_id in keep))
        if not plan.tiles:
            events.append(_ev(
                EventLevel.ERROR, "plan_empty_scale_filter",
                f"scale_ids={tuple(scale_ids)} không giữ được scale nào của plan."))
            return DetectionResult(
                ProcessingState.FAILED.value, image_sha, frame_id, (), (), (),
                _report(ProcessingState.FAILED.value, image_sha, frame_id, budget,
                        "not_limited", (), ("plan_empty_scale_filter",)),
                tuple(events))

    image_sha = plan.image_sha256
    frame_id = plan.frame_id
    evidence = outcome.evidence

    # --- 2) adapter: init một lần (lazy) ---------------------------------------
    own_adapter = adapter is None
    try:
        if own_adapter:
            adapter = create_detector(DEFAULT_ADAPTER, detector_config)
        identity = adapter.initialize()
    except DetectorError as exc:
        events.append(_ev(EventLevel.ERROR, f"init_failed:{exc.code}", exc.message, exc.detail))
        if own_adapter and adapter is not None:
            adapter.close()
        return DetectionResult(
            ProcessingState.FAILED.value, image_sha, frame_id, (), (), (),
            _report(ProcessingState.FAILED.value, image_sha, frame_id, budget,
                    "not_limited", (), (f"init_failed:{exc.code}",)),
            tuple(events))
    device = str(getattr(adapter, "resolved_device", None) or detector_config.device)
    detector_dict = identity.to_dict()
    detector_key = identity.identity_key()
    # An injected adapter owns its effective settings. Reject misleading caller settings.
    if adapter.config.config_hash() != detector_config.config_hash():
        events.append(_ev(EventLevel.WARNING, 'effective_config_from_adapter',
                          'Injected adapter configuration overrides caller configuration.'))
    config_hash = adapter.config.config_hash()
    # Unknown checkpoints may reuse only within the same loaded adapter session.
    if identity.checkpoint_sha256 is None:
        if not hasattr(adapter, '_cache_session'):
            adapter._cache_session = uuid4().hex
        detector_key += ':' + adapter._cache_session

    # --- 3) provider + thứ tự grouped (giảm eviction scale cache) ---------------
    provider = TileProvider(outcome.image)
    cache = cache if cache is not None else InferenceCache()
    scale_by_tile = {t.tile_id: t for t in plan.tiles}
    scales_by_id = {s.scale_id: s for s in plan.scales}

    candidates: list[DetectionCandidate] = []
    batches: list[DetectionBatch] = []
    processed = 0                 # tile có kết quả (engine hoặc cache hit)
    processed_tiles: set = set()  # tile_id đã có kết quả
    engine_tiles = 0              # tile thực sự đưa vào engine (hard budget tính cái này)
    failed_tiles: list[str] = []      # batch lỗi engine
    budget_skipped: list[str] = []    # tile bị hard budget cắt (không infer)
    limiting: list[str] = []
    partial_reasons: list[str] = []
    engine_calls = 0
    predict_seconds = 0.0
    score_values: list[float] = []
    batch_index = 0
    stop_reason: str | None = None

    groups: list[tuple[str, list]] = []
    for tile in execution_order(plan, grouped=True):
        if groups and groups[-1][0] == tile.scale_id:
            groups[-1][1].append(tile)
        else:
            groups.append((tile.scale_id, [tile]))

    for scale_id, group_tiles in groups:
        if stop_reason:
            break
        scale = scales_by_id[scale_id]
        tw, th = int(scale.target_size[0]), int(scale.target_size[1])
        for start in range(0, len(group_tiles), inference_batch_size):
            if stop_reason:
                break
            batch_tiles = group_tiles[start:start + inference_batch_size]

            # --- materialize + cache split (trước, để biết có phải gọi engine) --
            tile_meta = {}
            inputs_miss: list[DetectorInput] = []
            payloads: dict[str, RawDetections] = {}
            for tile in batch_tiles:
                mat = provider.materialize(tile, scale)
                pixel_identity = hashlib.sha256(mat.array.tobytes()).hexdigest()
                content_identity = f'RGB-uint8-v1:{tile.content_key}:{mat.array.shape}:{scale.resample}:{pixel_identity}'
                key = detection_cache_key(image_sha, frame_id, content_identity,
                                          detector_key, config_hash, device)
                tile_meta[tile.tile_id] = (tile.to_dict(), mat, key)
                cached = cache.get(key)
                if cached is None:
                    inputs_miss.append(DetectorInput(key=tile.tile_id, array=mat.array))
                else:
                    payloads[tile.tile_id] = cached

            # --- budget HARD #1: max_tiles_per_image (engine tiles) --------------
            if (budget.max_tiles_per_image is not None
                    and engine_tiles + len(inputs_miss) > budget.max_tiles_per_image):
                allow = max(0, budget.max_tiles_per_image - engine_tiles)
                limiting.append("max_tiles_per_image")
                if allow == 0:
                    stop_reason = "max_tiles_per_image"
                    partial_reasons.append("budget:max_tiles_per_image")
                    events.append(_ev(
                        EventLevel.WARNING, "budget_tiles_exhausted",
                        f"max_tiles_per_image={budget.max_tiles_per_image} reached — "
                        "dừng trước khi launch batch (hard budget, không vượt).",
                        {"scale_id": scale_id, "engine_tiles": engine_tiles}))
                    budget_skipped.extend(i.key for i in inputs_miss)
                    inputs_miss = []
                n_miss_before = len(inputs_miss)
                budget_skipped.extend(i.key for i in inputs_miss[allow:])
                inputs_miss = inputs_miss[:allow]
                partial_reasons.append("budget:max_tiles_per_image")
                events.append(_ev(
                    EventLevel.WARNING, "budget_tiles_truncated",
                    f"max_tiles_per_image={budget.max_tiles_per_image}: batch giữ "
                    f"{allow}/{n_miss_before} tile miss được engine (hard budget); "
                    f"{n_miss_before - allow} tile không infer.", {"scale_id": scale_id}))

            # --- budget HARD #2: max_inference_calls (chỉ khi có phần miss) ------
            if inputs_miss and (budget.max_inference_calls is not None
                                and engine_calls + 1 > budget.max_inference_calls):
                stop_reason = "max_inference_calls"
                limiting.append("max_inference_calls")
                partial_reasons.append("budget:max_inference_calls")
                events.append(_ev(
                    EventLevel.WARNING, "budget_calls_exhausted",
                    f"max_inference_calls={budget.max_inference_calls} — dừng trước khi "
                    "launch batch có phần miss (hard budget).",
                    {"engine_calls": engine_calls}))
                budget_skipped.extend(i.key for i in inputs_miss)
                inputs_miss = []     # batch này chỉ xử lý phần cache-hit

            # --- inference phần miss ----------------------------------------------
            raw_results: dict | None = {}
            batch_seconds = 0.0
            if inputs_miss:
                t1 = time.perf_counter()
                try:
                    engine_calls += 1
                    engine_tiles += len(inputs_miss)
                    raw_list = adapter.detect_batch(inputs_miss)
                    raw_results = {r.key: r for r in raw_list}
                except DetectorError as exc:
                    events.append(_ev(
                        EventLevel.ERROR, f"inference_failed:{exc.code}", exc.message,
                        {**exc.detail, "tile_ids": [i.key for i in inputs_miss]}))
                    raw_results = None
                finally:
                    batch_seconds = time.perf_counter() - t1
                    predict_seconds += batch_seconds

            # --- đóng gói EngineDetections + candidates ----------------------------
            n_candidates = 0
            cache_hits = 0
            for tile in batch_tiles:
                td, mat, key = tile_meta[tile.tile_id]
                if tile.tile_id in payloads:
                    raw = payloads[tile.tile_id]
                    from_cache = True
                    cache_hits += 1
                elif raw_results is not None and tile.tile_id in raw_results:
                    rr = raw_results[tile.tile_id]
                    raw = RawDetections(polygons=rr.polygons, scores=rr.scores,
                                        input_size=rr.input_size, seconds=rr.seconds,
                                        warnings=rr.warnings)
                    from_cache = False
                    cache.put(key, raw)
                else:
                    # batch lỗi engine (không phải tile bị budget cắt — đã ghi riêng)
                    if tile.tile_id not in budget_skipped:
                        failed_tiles.append(tile.tile_id)
                    continue
                eng = EngineDetections(
                    image_sha256=image_sha, frame_id=frame_id,
                    scale_id=tile.scale_id, tile_id=tile.tile_id,
                    content_key=tile.content_key, detector_key=detector_key,
                    config_hash=config_hash, device=device,
                    polygons=raw.polygons, scores=raw.scores,
                    input_size=raw.input_size, seconds=raw.seconds,
                    from_cache=from_cache, warnings=raw.warnings)
                rx0, ry0, rx1, ry1 = (int(v) for v in tile.raster_box)
                td = dict(td)
                td['tile_image_edges'] = dict(left=rx0 == 0, top=ry0 == 0,
                                             right=rx1 >= tw, bottom=ry1 >= th)
                td["overlap"] = {**tile.overlap,
                                 "touches_right": rx1 >= tw,
                                 "touches_bottom": ry1 >= th}
                for idx in range(len(eng.polygons)):
                    score = eng.scores[idx] if idx < len(eng.scores) else None
                    cand = build_candidate(
                        eng, idx, score, score_semantics, td, detector_dict,
                        source_w=evidence.source_size[0],
                        source_h=evidence.source_size[1],
                        orientation=evidence.exif_orientation,
                        pass_role=PASS_ROLE_PRIMARY,
                        evidence_refs=({"kind": "image_sha", "sha256": image_sha},))
                    if score is not None:
                        score_values.append(score)
                    n_candidates += 1
                    candidates.append(cand)   # status accepted/rejected phân loại ở report
                processed += 1
                processed_tiles.add(tile.tile_id)

            batches.append(DetectionBatch(
                batch_id=f"{image_sha[:12]}-b{batch_index:04d}",
                detector=identity.detector, device=device,
                tile_ids=tuple(t.tile_id for t in batch_tiles),
                n_tiles=len(batch_tiles), n_candidates=n_candidates,
                seconds=round(batch_seconds, 6), cache_hits=cache_hits))
            batch_index += 1

    # --- phân loại accepted/rejected + tổng hợp --------------------------------
    rejected = [c for c in candidates if c.status != STATUS_ACCEPTED]
    accepted = [c for c in candidates if c.status == STATUS_ACCEPTED]
    candidates = accepted

    # unprocessed = mọi tile plan có mà chưa cho kết quả (lỗi engine, budget cắt,
    # hoặc dừng sớm) — thứ tự plan, tất định
    unprocessed = tuple(t.tile_id for t in plan.tiles
                        if t.tile_id not in processed_tiles)

    # --- advisory time budget (ghi, không cắt) ----------------------------------
    if (budget.inference_time_budget_seconds is not None
            and predict_seconds > budget.inference_time_budget_seconds):
        limiting.append("inference_time_budget_seconds")
        events.append(_ev(
            EventLevel.WARNING, "budget_time_exceeded",
            f"predict {predict_seconds:.3f}s > ngân sách advisory "
            f"{budget.inference_time_budget_seconds}s (ghi tường minh, không cắt)."))

    # --- state -------------------------------------------------------------------
    if processed == 0 and (failed_tiles or stop_reason or budget_skipped):
        state = ProcessingState.FAILED
    elif failed_tiles or unprocessed:
        state = ProcessingState.PARTIAL
    else:
        state = ProcessingState.SUCCESS

    tiles_by_scale: dict[str, int] = {}
    for b in batches:
        for tid in b.tile_ids:
            tile = scale_by_tile.get(tid)
            if tile is not None and tid in processed_tiles:
                tiles_by_scale[tile.scale_id] = tiles_by_scale.get(tile.scale_id, 0) + 1

    score_stats = None
    if score_values:
        score_stats = {"n": len(score_values), "min": round(min(score_values), 6),
                       "max": round(max(score_values), 6),
                       "mean": round(sum(score_values) / len(score_values), 6)}

    budget_limited = budget.max_tiles_per_image is not None \
        or budget.max_inference_calls is not None \
        or budget.inference_time_budget_seconds is not None
    gpu_mem = adapter.gpu_memory_mb() if hasattr(adapter, "gpu_memory_mb") else None
    report = _report(
        state.value, image_sha, frame_id, budget,
        budget_status=("exhausted" if stop_reason
                       else ("within" if budget_limited else "not_limited")),
        limiting=tuple(dict.fromkeys(limiting)),
        partial_reasons=tuple(dict.fromkeys(partial_reasons)) + (
            tuple(f"inference_failed:{tid}" for tid in failed_tiles) if failed_tiles else ()),
        detector=detector_dict, planned=len(plan.tiles), processed=processed,
        unprocessed=unprocessed, tiles_by_scale=tiles_by_scale,
        accepted=len(accepted), rejected=len(rejected), score_stats=score_stats,
        init_seconds=getattr(adapter, "init_seconds", None),
        predict_seconds=predict_seconds, device=device, gpu_memory_mb=gpu_mem)

    events.append(_ev(EventLevel.INFO, "detection_complete",
                      f"state={state.value} processed={processed}/{len(plan.tiles)} "
                      f"accepted={len(accepted)} rejected={len(rejected)} "
                      f"cache_hits={cache.hits} engine_calls={engine_calls} "
                      f"engine_tiles={engine_tiles}",
                      {"seconds": round(time.perf_counter() - t0, 4),
                       "detection_version": DETECTION_VERSION, "cache": cache.stats()}))
    if own_adapter:
        adapter.close()
    return DetectionResult(state=state.value, image_sha256=image_sha, frame_id=frame_id,
                           candidates=tuple(candidates), rejected=tuple(rejected),
                           batches=tuple(batches), report=report, events=tuple(events))
