"""Recovery stage — Phase 09: occlusion & missing text analysis (tối thiểu, bounded).

Luồng: RecognitionResult (Phase 07) + VerificationResult (Phase 08, optional) +
PreprocessingResult (Phase 06, optional) → collect_signals (metadata) → refine
classification bằng pixels (quy ước Phase 06: blank_range/blur_limit) → retry
có kiểm soát bằng CHÍNH các engine hiện có (variant retry / local redetection)
→ re-verify qua Phase 08 (inject) → MissingTextReport + ledger.

TRẠNG THÁI KẾT QUẢ (execution semantics):
- `failed`         : propagate upstream `failed` (bài học Phase 08 — không che lỗi).
- `not_applicable` : upstream `not_applicable` (EMF/vector).
- `partial`        : upstream partial, HOẶC budget hết giữa các attempt, HOẶC
                     không có pixels nên không attempt được, HOẶC error.
- `success`        : phân tích hoàn tất — gap `review_required`/`no_recovery`
                     trung thực (spec §10: kết quả HỢP LỆ) vẫn là success.

TRẠNG THÁI CANDIDATE (Amendment 3):
- `verified`       : CHỈ khi re-verify (Phase 08) trả verified cho candidate
                     recovery (evidence ảnh độc lập — cross-engine re-read).
- `inferred`       : pixels thật + engine đọc ra text, chưa có evidence độc lập.
- `review_required`: không pixels, gate từ chối, budget cắt, hoặc không suy luận
                     được — không bao giờ nâng cấp tự động.

BẤT BIẾN: inputs (recognition/verification/preprocessing payloads) không bị sửa;
text gốc của Phase 07/08 không bị thay thế — candidates là additions có
provenance; empty detection KHÔNG thành kết luận missing text (X7); opaque
occlusion không "nhìn xuyên" (spec §15); không LLM; không sinh text; output
deterministic (không timestamp).
"""
from __future__ import annotations

from core.aero.quality.recovery import (
    CLASS_BOUNDARY_CLIPPING,
    CLASS_DETECTOR_OMISSION,
    CLASS_OPAQUE_OCCLUSION,
    CLASS_UNKNOWN,
    KIND_BUDGET,
    KIND_EMPTY_DETECTION,
    KIND_GAP_HINT,
    KIND_NO_BUFFER,
    KIND_NO_VARIANTS,
    KIND_UNREADABLE,
    KIND_UNRESOLVED,
    METHOD_REDETECTION,
    METHOD_VARIANTS,
    MissingTextReport,
    RecoveryAttempt,
    RecoveryCandidate,
    RecoveryExecutionReport,
    RecoveryOptions,
    RecoveryResult,
    RecoverySignal,
    STATE_INFERRED,
    STATE_REVIEW,
    STATE_VERIFIED,
    box_touches_border,
    classify_crop,
)

from core.aero.types import EventLevel, ProcessingState

# make_event reuse từ Phase 08 (cùng shape AeroEvent)
from core.aero.quality.verification import make_event


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


# ---------------------------------------------------------------------------
# Collect signals — metadata only, thứ tự tất định
# ---------------------------------------------------------------------------

_STATUS_KIND = {
    "unreadable": KIND_UNREADABLE,
    "budget_skipped": KIND_BUDGET,
    "no_buffer": KIND_NO_BUFFER,
    "no_variants": KIND_NO_VARIANTS,
}


def _prepared_region_meta(prepared):
    """(regions_meta, image_size) từ PreprocessingResult (object hoặc dict)."""
    if prepared is None:
        return {}, None
    regions = _get(prepared, "regions", None) or {}
    prov = _get(prepared, "provenance", None) or {}
    size = prov.get("source_size") if isinstance(prov, dict) else getattr(prov, "source_size", None)
    image_size = tuple(size) if size and len(size) == 2 else None
    return regions, image_size


def collect_signals(recognition_result, verification_result=None,
                    prepared=None, gap_hints=()):
    """Thu RecoverySignal từ evidence upstream — BẤT BIẾN inputs, thứ tự tất định:
    region summaries (Phase 07) → unresolved candidates (Phase 08) → gap hints →
    empty detection (nếu 0 region/0 candidate hoặc upstream failed)."""
    signals = []
    counter = [0]

    def next_id():
        counter[0] += 1
        return f"sig-{counter[0] - 1:03d}"

    regions_meta, image_size = _prepared_region_meta(prepared)

    def attach_meta(sig):
        """Gán box/clipped/image_size từ Phase 06 metadata (object hoặc dict)."""
        if sig.region and sig.region in regions_meta:
            rec = regions_meta[sig.region] or {}
            crop_box = rec.get("crop") if isinstance(rec, dict) else None
            clipped = bool(rec.get("clipped")) if isinstance(rec, dict) else False
            if clipped:
                sig = _replace(sig, classification=CLASS_BOUNDARY_CLIPPING,
                               classification_evidence=sig.classification_evidence
                               + ("phase06_clipped_flag",))
            if sig.box is None and crop_box:
                sig = _replace(sig, box=tuple(crop_box))
            if sig.image_size is None and image_size is not None:
                sig = _replace(sig, image_size=image_size)
        elif sig.image_size is None and image_size is not None:
            sig = _replace(sig, image_size=image_size)
        return sig

    for r in (_get(recognition_result, "regions", ()) or ()):
        status = str(_get(r, "status", "") or "")
        kind = _STATUS_KIND.get(status)
        if kind is None:
            continue
        sig = attach_meta(RecoverySignal(
            signal_id=next_id(), kind=kind,
            region=str(_get(r, "region", "") or "") or None,
            box=None, image_size=None, expected_text=True,
            classification=CLASS_UNKNOWN, classification_evidence=(),
            detail={"upstream_status": status,
                    "reasons": tuple(_get(r, "reasons", ()) or ())}))
        signals.append(sig)

    if verification_result is not None:
        for v in (_get(verification_result, "verifications", ()) or ()):
            if str(_get(v, "status", "") or "") != "unresolved":
                continue
            region = str(_get(v, "region", "") or "") or None
            sig = attach_meta(RecoverySignal(
                signal_id=next_id(), kind=KIND_UNRESOLVED, region=region,
                box=None, image_size=None, expected_text=True,
                classification=CLASS_UNKNOWN, classification_evidence=(),
                detail={"rec_id": _get(v, "rec_id"),
                        "before": _get(v, "before"),
                        "flags": tuple(_get(v, "flags", ()) or ()),
                        "engine": _get(v, "engine")}))
            signals.append(sig)

    for hint in (gap_hints or ()):
        expected = hint.get("expected_text") if isinstance(hint, dict) \
            else getattr(hint, "expected_text", None)
        box = hint.get("box") if isinstance(hint, dict) else getattr(hint, "box", None)
        expected = bool(expected) if expected is not None else None
        cls = CLASS_DETECTOR_OMISSION if expected else CLASS_UNKNOWN
        signals.append(RecoverySignal(
            signal_id=next_id(), kind=KIND_GAP_HINT,
            region=(hint.get("region") if isinstance(hint, dict)
                    else getattr(hint, "region", None)),
            box=tuple(box) if box else None, image_size=image_size,
            expected_text=expected, classification=cls,
            classification_evidence=(
                f"explicit_gap_hint(expected_text={expected})",),
            detail={"note": (hint.get("note") if isinstance(hint, dict)
                             else getattr(hint, "note", None))}))

    raw_regions = _get(recognition_result, "regions", ()) or ()
    raw_cands = _get(recognition_result, "candidates", ()) or ()
    upstream_state = str(_get(recognition_result, "state", "") or "")
    if not raw_regions and not raw_cands and upstream_state != "not_applicable":
        signals.append(RecoverySignal(
            signal_id=next_id(), kind=KIND_EMPTY_DETECTION, region=None,
            box=None, image_size=image_size, expected_text=None,
            classification=CLASS_UNKNOWN,
            classification_evidence=("empty_detection_not_confirmed_missing",),
            detail={"upstream_state": upstream_state,
                    "policy": "X7 — empty output ≠ no-text; người xác minh GT kết luận"}))
    return tuple(signals)


def _replace(sig: RecoverySignal, **changes) -> RecoverySignal:
    data = sig.to_dict()
    data.update(changes)
    data["classification_evidence"] = tuple(data["classification_evidence"])
    data["detail"] = dict(data["detail"])
    return RecoverySignal(**data)


# ---------------------------------------------------------------------------
# Default builders — inject được để test/offline
# ---------------------------------------------------------------------------

def _build_default_recognize(adapters):
    """recognize(key, buffer) -> (engine, text)|None: adapter rec khả dụng đầu
    tiên (thứ tự insertion của dict — deterministic), initialize idempotent."""
    if not adapters:
        return None
    from core.aero.recognizers.rec_adapters import RecInput, RecAdapterError
    pool = {}
    for name, adapter in adapters.items():
        try:
            if not adapter.available().get("available"):
                continue
            adapter.initialize()
            pool[name] = adapter
        except RecAdapterError:
            continue
        except Exception:  # noqa: BLE001 — engine hỏng không sập recovery
            continue
    if not pool:
        return None

    def recognize(key, buffer):
        if buffer is None:
            return None
        for name, adapter in pool.items():
            try:
                raw = adapter.recognize(RecInput(key=key, array=buffer))
                return name, (raw.text or "")
            except RecAdapterError:
                continue
            except Exception:  # noqa: BLE001
                continue
        return None

    return recognize


def _build_default_redetect(source_array, det_adapters, margin):
    """redetect(box, margin) -> list[dict(bbox, array)]|None: crop source pixels
    quanh box ± margin, chạy detector đầu tiên khả dụng trên CROP (local
    redetection, spec §5), map polygon về bbox toàn ảnh. Detector lỗi → []"""
    if source_array is None or not det_adapters:
        return None
    import numpy as np
    from core.aero.regions.detectors import DetectorInput
    pool = {}
    for name, adapter in det_adapters.items():
        try:
            adapter.initialize()
            pool[name] = adapter
        except Exception:  # noqa: BLE001
            continue
    if not pool:
        return None
    H, W = source_array.shape[:2]

    def redetect(box, margin_px=None):
        m = margin if margin_px is None else margin_px
        x0, y0, x1, y1 = (int(v) for v in box)
        cx0, cy0 = max(0, x0 - m), max(0, y0 - m)
        cx1, cy1 = min(W, x1 + m), min(H, y1 + m)
        if cx1 - cx0 < 3 or cy1 - cy0 < 3:
            return []
        crop = np.ascontiguousarray(source_array[cy0:cy1, cx0:cx1])
        out = []
        for name, adapter in pool.items():
            try:
                raws = adapter.run_batch([DetectorInput(key="recover-local", array=crop)])
            except Exception:  # noqa: BLE001 — detector lỗi không sập recovery
                continue
            for raw in raws[:1]:
                for poly in (getattr(raw, "polygons", ()) or ()):
                    pts = np.asarray(poly, dtype=float)
                    if pts.size == 0:
                        continue
                    bx0, by0 = pts.min(axis=0)
                    bx1, by1 = pts.max(axis=0)
                    gx0 = max(0, int(cx0 + bx0))
                    gy0 = max(0, int(cy0 + by0))
                    gx1 = min(W, int(np.ceil(cx0 + bx1)))
                    gy1 = min(H, int(np.ceil(cy0 + by1)))
                    if gx1 - gx0 < 3 or gy1 - gy0 < 3:
                        continue
                    out.append({"bbox": (gx0, gy0, gx1, gy1),
                                "array": np.ascontiguousarray(source_array[gy0:gy1, gx0:gx1]),
                                "engine": name})
            if out:
                break  # adapter đầu tiên có kết quả — deterministic, bounded
        return out

    return redetect


# ---------------------------------------------------------------------------
# recover — orchestration
# ---------------------------------------------------------------------------

def recover(recognition_result, verification_result=None, options=None, *,
            prepared=None, buffers=None, adapters=None, det_adapters=None,
            source_array=None, image_size=None, redetect=None, recognize=None,
            reverify=None, gap_hints=()) -> RecoveryResult:
    """Recover MỘT ảnh từ evidence Phase 06/07/08. Mọi callable inject được:
    - `recognize(key, buffer) -> (engine, text)|None`
    - `redetect(box, margin) -> list[{bbox, array, engine}]|None`
    - `reverify(payload_dict) -> VerificationResult|dict` (Phase 08)
    Không inject → default dựng từ adapters/det_adapters/source_array."""
    options = options or RecoveryOptions()
    image_sha = str(_get(recognition_result, "image_sha256", "") or "")
    frame_id = int(_get(recognition_result, "frame_id", 0) or 0)
    upstream_state = str(_get(recognition_result, "state", "") or "")

    events = []

    def ev(level, code, message, detail=None):
        events.append(make_event(level, code, message, detail))

    if image_size is None:
        _, prepared_size = _prepared_region_meta(prepared)
        image_size = prepared_size

    signals = collect_signals(recognition_result, verification_result,
                              prepared=prepared, gap_hints=gap_hints)

    # --- propagate trạng thái terminal upstream (bài học Phase 08) ----------
    if upstream_state == "failed":
        ev(EventLevel.ERROR, "recovery_upstream_failed",
           f"upstream state='failed' — recovery KHÔNG kết luận gì về text; "
           f"{len(signals)} signal được ghi trung thực.",
           {"signals": len(signals)})
    for sig in signals:
        if sig.kind == KIND_EMPTY_DETECTION:
            ev(EventLevel.WARNING, "empty_detection_not_confirmed_missing",
               "Empty detection KHÔNG phải bằng chứng 'không có chữ' (X7) — "
               "gap ghi unknown + review_required; người xác minh GT kết luận.",
               {"signal_id": sig.signal_id})

    if upstream_state == "not_applicable":
        report = RecoveryExecutionReport(
            state=ProcessingState.NOT_APPLICABLE.value, image_sha256=image_sha,
            frame_id=frame_id, signals=len(signals), gaps=len(signals),
            recovered=0, review_required=0, outcomes={},
            budget_consumed={"redetections": 0, "recognitions": 0, "reverify": 0},
            llm_calls_used=0)
        gaps = tuple(_gap_dict(sig, "review_required", ()) for sig in signals)
        ev(EventLevel.INFO, "recovery_complete",
           f"state=not_applicable (upstream) — signals={len(signals)}")
        return RecoveryResult(ProcessingState.NOT_APPLICABLE.value, image_sha,
                              frame_id, MissingTextReport(gaps, (), _uncertainty(False, reverify)),
                              report, signals, (), tuple(events))

    # --- default builders ---------------------------------------------------
    if recognize is None:
        recognize = _build_default_recognize(adapters)
    if redetect is None:
        redetect = _build_default_redetect(source_array, det_adapters,
                                           options.redetect_margin_px)

    buffers = buffers or {}
    # Bản sao cục bộ để đăng ký crop do redetection sinh ra — KHÔNG sửa dict
    # của caller (bất biến input). Key "recover:{signal_id}" để reverify
    # (Phase 10 controller closure) resolve được buffer qua payload.
    buffers_ext = dict(buffers)
    # variant_refs đã thử theo region ( từ candidates Phase 07)
    tried_by_region = {}
    for c in (_get(recognition_result, "candidates", ()) or ()):
        rk = str(_get(c, "region", "") or "")
        tried_by_region.setdefault(rk, set()).add(str(_get(c, "variant_ref", "") or ""))

    budget = {"redetections": 0, "recognitions": 0, "reverify": 0}
    budget_exhausted = [False]
    ledger = []
    candidates = []
    dispositions = {}
    refined = {}  # signal_id -> (classification, evidence) sau refine pixels/geometry
    buffer_ref_by_id = {}  # candidate_id -> buffer key resolve được cho reverify

    def ledger_add(sig, method, engine, outcome, note):
        ledger.append(RecoveryAttempt(
            attempt_id=f"att-{len(ledger):03d}", signal_id=sig.signal_id,
            method=method, engine=engine, outcome=outcome,
            consumed=dict(budget), note=note))

    def budget_left(key, limit):
        if budget[key] >= limit:
            if not budget_exhausted[0]:
                budget_exhausted[0] = True
                ev(EventLevel.WARNING, "recovery_budget_exhausted",
                   f"Budget cứng '{key}'={limit} tiêu thụ hết — dừng attempts; "
                   "gap còn lại ghi review_required trung thực.",
                   {"key": key, "limit": limit})
            return False
        return True

    attempted = 0
    gap_cap_hit = [False]
    for sig in signals:
        if sig.kind == KIND_EMPTY_DETECTION:
            dispositions[sig.signal_id] = "review_required"
            continue
        if attempted >= options.max_gap_signals:
            if not gap_cap_hit[0]:
                gap_cap_hit[0] = True
                ev(EventLevel.WARNING, "recovery_gap_cap_reached",
                   f"Đã đạt max_gap_signals={options.max_gap_signals} — các signal "
                   "còn lại ghi review_required trung thực (không attempt).",
                   {"max_gap_signals": options.max_gap_signals})
            dispositions[sig.signal_id] = "review_required"
            continue
        attempted += 1

        # refine classification: geometry clipping trước, rồi pixels crop
        crop = buffers.get(f"{sig.region}/original") if sig.region else None
        classification, evidence = sig.classification, sig.classification_evidence
        if classification not in (CLASS_BOUNDARY_CLIPPING, CLASS_DETECTOR_OMISSION) \
                or not evidence:
            geo = box_touches_border(sig.box, sig.image_size or image_size,
                                     options.margin_px)
            if geo and CLASS_BOUNDARY_CLIPPING not in classification:
                classification = CLASS_BOUNDARY_CLIPPING
                evidence = evidence + ("box_touches_border_within_margin",)
            elif crop is not None and classification == CLASS_UNKNOWN:
                cls_px, ev_px = classify_crop(crop, sig.box,
                                              sig.image_size or image_size,
                                              options.margin_px)
                if cls_px != CLASS_UNKNOWN:
                    classification, evidence = cls_px, evidence + ev_px
        refined[sig.signal_id] = (classification, tuple(evidence))

        # opaque occlusion — không phục hồi 'nhìn xuyên' (spec §15)
        if classification == CLASS_OPAQUE_OCCLUSION:
            ledger_add(sig, "-", None, "no_recovery_opaque",
                       "Che phủ đặc — không redetect 'nhìn xuyên'; review_required.")
            dispositions[sig.signal_id] = "no_recovery"
            continue

        # --- variant retry (unreadable/budget/unresolved/blur/partial/...) ---
        recovered = None
        if options.enable_variant_retry and sig.region:
            tried = tried_by_region.get(sig.region, set())
            untried = [vid for vid in buffers
                       if vid.startswith(f"{sig.region}/") and vid not in tried]
            for vid in untried:
                if not budget_left("recognitions", options.max_recognitions):
                    break
                budget["recognitions"] += 1
                outcome = recognize(vid, buffers[vid])
                if outcome is None:
                    ledger_add(sig, METHOD_VARIANTS, None, "no_text",
                               f"recognize không khả dụng/trả None cho '{vid}'.")
                    continue
                engine, text = outcome
                if text and text.strip():
                    recovered = {"method": METHOD_VARIANTS, "engine": engine,
                                 "text": text, "grounding": "pixels",
                                 "evidence": (f"{engine}:{vid}",),
                                 "buffer_ref": vid,
                                 "note": f"variant retry engine '{engine}' trên buffer '{vid}'"}
                    ledger_add(sig, METHOD_VARIANTS, engine, "recovered",
                               recovered["note"])
                    break
                ledger_add(sig, METHOD_VARIANTS, engine, "no_text",
                           f"Engine '{engine}' trả text rỗng trên '{vid}'.")

        # --- local redetection (gap hints / detector_omission / clipping) -----
        if recovered is None and options.enable_redetection and \
                (sig.kind == KIND_GAP_HINT
                 or classification in (CLASS_DETECTOR_OMISSION,
                                       CLASS_BOUNDARY_CLIPPING)) and sig.box:
            if redetect is None:
                ledger_add(sig, METHOD_REDETECTION, None, "no_pixels",
                           "Không có source pixels/det adapter — không redetect được.")
            elif budget_left("redetections", options.max_redetections):
                budget["redetections"] += 1
                found = redetect(tuple(sig.box), options.redetect_margin_px) or []
                if not found:
                    ledger_add(sig, METHOD_REDETECTION, None, "redetect_no_regions",
                               "Local redetection không tìm thấy region mới.")
                else:
                    got = False
                    for item in found:
                        if not budget_left("recognitions", options.max_recognitions):
                            break
                        budget["recognitions"] += 1
                        bbox = tuple(item.get("bbox", ()))
                        outcome = recognize(f"redetect:{bbox}", item.get("array"))
                        if outcome is None:
                            continue
                        engine, text = outcome
                        if text and text.strip():
                            rec_key = f"recover:{sig.signal_id}"
                            buffers_ext[rec_key] = item.get("array")
                            recovered = {
                                "method": METHOD_REDETECTION, "engine": engine,
                                "text": text, "grounding": "pixels",
                                "evidence": (f"{engine}:bbox{bbox}",),
                                "buffer_ref": rec_key,
                                "note": f"redetection cục bộ bbox={bbox} engine '{engine}'"}
                            ledger_add(sig, METHOD_REDETECTION, engine, "recovered",
                                       recovered["note"])
                            got = True
                            break
                    if not got and not budget_exhausted[0]:
                        ledger_add(sig, METHOD_REDETECTION, None, "no_text",
                                   "Redetection tìm region mới nhưng engine không đọc ra text.")

        if recovered is None:
            if crop is None and sig.kind in (KIND_UNREADABLE, KIND_BUDGET,
                                             KIND_NO_VARIANTS, KIND_UNRESOLVED):
                ledger_add(sig, METHOD_VARIANTS, None, "no_pixels",
                           "Không có buffer gốc cho region — không retry được.")
            dispositions.setdefault(sig.signal_id, "review_required")
            continue
        dispositions[sig.signal_id] = "recovered"
        candidates.append(RecoveryCandidate(
            candidate_id=f"rec-{len(candidates):03d}", signal_id=sig.signal_id,
            region=sig.region, text=recovered["text"].strip(),
            method=recovered["method"], state=STATE_INFERRED,
            engine=recovered["engine"], grounding=recovered["grounding"],
            confidence_note=recovered["note"] + " — pixel-grounded, chưa có "
                            "evidence độc lập; heuristic Phase 09 chưa validate GT.",
            evidence=recovered["evidence"]))
        buffer_ref_by_id[candidates[-1].candidate_id] = recovered.get("buffer_ref")

    # --- re-verify qua Phase 08 (bằng chứng duy nhất cho verified) ----------
    if candidates:
        if reverify is None:
            ev(EventLevel.INFO, "reverify_unavailable",
               "Không có re-verify inject — candidates giữ inferred "
               "(pixel-grounded nhưng chưa verified).")
        elif budget["reverify"] < options.max_reverify_calls:
            budget["reverify"] += 1
            payload = {
                "recognition_version": "aero-recognition-07",
                "state": "success", "image_sha256": image_sha,
                "frame_id": frame_id,
                "candidates": [{
                    "rec_id": c.candidate_id, "region": c.region or "",
                    "engine": c.engine or "recovery", "text": c.text,
                    # variant_ref phải resolve được trong buffers để
                    # cross-engine re-read (Phase 08 `_build_default_reread`):
                    # ưu tiên buffer key thật; fallback evidence gốc (chỉ
                    # metadata — reverify không resolve được ⇒ giữ inferred).
                    "variant_ref": buffer_ref_by_id.get(c.candidate_id)
                                     or ",".join(c.evidence),
                    "agreement_group": None, "confidence_raw": None}
                    for c in candidates],
                "regions": [{"region": c.region or "", "status": "recognized",
                             "consensus_id": c.candidate_id} for c in candidates],
                "report": {}, "events": [],
                # Phase 10: buffers mở rộng (gồm crop redetection) để closure
                # reverify của controller resolve được — stage này KHÔNG tự
                # gọi verify (reverify inject từ ngoài).
                "_reverify_buffers": buffers_ext}
            try:
                verified_back = reverify(payload)
            except Exception as exc:  # noqa: BLE001 — reverify lỗi không sập recovery
                verified_back = None
                ev(EventLevel.WARNING, "reverify_error",
                   f"re-verify raise: {exc} — candidates giữ nguyên trạng thái.")
            if verified_back is not None:
                status_by_id = {}
                for v in (_get(verified_back, "verifications", ()) or ()):
                    status_by_id[str(_get(v, "rec_id", ""))] = \
                        str(_get(v, "status", "") or "")
                new_candidates = []
                for c in candidates:
                    st = status_by_id.get(c.candidate_id)
                    if st == "verified":
                        c = _replace_candidate(c, state=STATE_VERIFIED,
                                               confidence_note=c.confidence_note +
                                               "; re-verify Phase 08: VERIFIED "
                                               "(evidence ảnh độc lập).")
                    elif st == "inferred":
                        c = _replace_candidate(c, state=STATE_INFERRED,
                                               confidence_note=c.confidence_note +
                                               "; re-verify Phase 08: inferred.")
                    elif st == "unresolved":
                        c = _replace_candidate(c, state=STATE_REVIEW,
                                               confidence_note=c.confidence_note +
                                               "; re-verify Phase 08: UNRESOLVED.")
                    new_candidates.append(c)
                candidates = new_candidates
        else:
            budget_exhausted[0] = True
            ev(EventLevel.WARNING, "recovery_budget_exhausted",
               f"Budget 'reverify'={options.max_reverify_calls} hết — candidates "
               "giữ trạng thái chưa verify.", {"key": "reverify"})

    # --- gaps + uncertainty + report ----------------------------------------
    cand_by_signal = {}
    for c in candidates:
        cand_by_signal.setdefault(c.signal_id, []).append(c)
    gaps = []
    for sig in signals:
        cs = cand_by_signal.get(sig.signal_id, ())
        disposition = dispositions.get(sig.signal_id, "review_required")
        if cs and all(c.state == STATE_REVIEW for c in cs):
            disposition = "review_required"
        gaps.append(_gap_dict(sig, disposition,
                              tuple(dict(evidence=c.evidence, state=c.state,
                                         candidate_id=c.candidate_id) for c in cs),
                              refined.get(sig.signal_id)))

    review_count = sum(1 for g in gaps
                       if g["disposition"] in ("review_required", "no_recovery"))
    recovered_count = sum(1 for c in candidates
                          if c.state in (STATE_VERIFIED, STATE_INFERRED))
    outcomes = {}
    for att in ledger:
        outcomes[att.outcome] = outcomes.get(att.outcome, 0) + 1

    degradation = (budget_exhausted[0] or gap_cap_hit[0]
                   or any(a.outcome in ("no_pixels", "error") for a in ledger)
                   or upstream_state == "partial")
    if upstream_state == "failed":
        state = ProcessingState.FAILED
    elif degradation:
        state = ProcessingState.PARTIAL
    else:
        state = ProcessingState.SUCCESS

    report = RecoveryExecutionReport(
        state=state.value, image_sha256=image_sha, frame_id=frame_id,
        signals=len(signals), gaps=len(gaps), recovered=recovered_count,
        review_required=review_count, outcomes=outcomes,
        budget_consumed=dict(budget), llm_calls_used=0)
    ev(EventLevel.INFO, "recovery_complete",
       f"state={state.value} signals={len(signals)} recovered={recovered_count} "
       f"review_required={review_count} budget={budget}",
       {"outcomes": outcomes, "recovery_version": "aero-recovery-09"})
    return RecoveryResult(state.value, image_sha, frame_id,
                          MissingTextReport(tuple(gaps), tuple(candidates),
                                            _uncertainty(budget_exhausted[0]
                                                         or gap_cap_hit[0], reverify)),
                          report, signals, tuple(ledger), tuple(events))


def _replace_candidate(c: RecoveryCandidate, **changes) -> RecoveryCandidate:
    data = c.to_dict()
    data.update(changes)
    data["evidence"] = tuple(data["evidence"])
    return RecoveryCandidate(**data)


def _gap_dict(sig: RecoverySignal, disposition: str, candidates_info=(),
              refined=None) -> dict:
    """Gap report — classification/evidence là giá trị SAU refine (pixels/
    geometry) nếu đã attempt; signal gốc bất biến trong `signals` output."""
    classification, evidence = refined if refined is not None \
        else (sig.classification, tuple(sig.classification_evidence))
    return {"gap_id": sig.signal_id, "between": (),
            "expected_text": sig.expected_text,
            "classification": classification,
            "evidence": tuple(evidence) + (f"kind:{sig.kind}",),
            "disposition": disposition,
            "recovered": tuple(candidates_info),
            "detail": {k: v for k, v in sig.detail.items()
                       if k in ("upstream_status", "reasons", "flags", "note",
                                "policy")}}


def _uncertainty(budget_exhausted: bool, reverify) -> dict:
    return {"classification_method": "heuristic theo quy ước Phase 06 "
                                     "(blank_range/blur_limit) — chưa GT",
            "llm_semantic_gate": "not_run (Phase 09 tối thiểu, không LLM)",
            "contextual_reconstruction": "not_implemented (minimal scope)",
            "reverify": "available" if reverify is not None else "unavailable",
            "budget_exhausted": bool(budget_exhausted),
            "empty_detection_policy": "X7 — empty output ≠ no-text"}