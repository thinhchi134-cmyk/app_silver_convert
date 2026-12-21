"""Verify stage — Phase 08: quality/semantic verification của RecCandidate.

Luồng: RecognitionResult (Phase 07, BẤT BIẾN) → normalize input (object hoặc
dict payload) → gates per candidate (NFC, suspicious chars, garbage heuristic,
protected spans, dictionary cùng-skeleton, vote conflict) → optional
cross-engine re-read (evidence ảnh duy nhất cho `verified`) → per-candidate
verdict (verified|inferred|unresolved) + report deterministic.

QUY TẮC TRẠNG THÁI (spec Phase 08 §5/§10 + ràng buộc operator):
- `verified`   CHỈ khi re-read bằng engine KHÁC trên chính buffer của candidate
  (evidence "reread_crop") và gate invariant giữ: match nguyên văn, hoặc sửa
  passes check_diacritic/check_fill + protected values còn nguyên. Engine
  agreement hoặc dictionary match MỘT MÌNH không bao giờ nâng verified.
- `inferred`   proposals (dictionary/vote/nfc) hoặc corroboration cross-engine,
  không có bằng chứng ảnh.
- `unresolved` conflict chưa giải, gate từ chối, protected bị đụng, garbage/
  suspicious flags, hoặc không có evidence gì để kết luận.

BẤT BIẾN: raw text/alternatives Phase 07 không bị sửa (stage chỉ đọc); proposals
mang before/proposed_text riêng; KHÔNG sinh text cho kết quả rỗng; không LLM
(llm_calls=0 — semantic gate hoãn, O3); output deterministic (không timestamp).
"""
from __future__ import annotations
import unicodedata


from collections import OrderedDict

from core.aero.recognizers.rec_adapters import RecAdapterError, RecInput
from core.aero.types import EventLevel, ProcessingState
from core.aero.quality.verify_gates import (
    _PLAIN_ONLY,
    check_diacritic,
    check_fill,
    classify_text_type,
    garbage_flags,
    has_mark,
    load_terms,
    match_case,
    nfc_info,
    plain_word,
    protected_spans,
    protected_values_preserved,
    suggestions,
    suspicious_characters,
    vote_candidates,
)
from core.aero.quality.verification import (
    EVIDENCE_DICTIONARY,
    EVIDENCE_REREAD,
    EVIDENCE_UNICODE,
    EVIDENCE_VOTE,
    GATE_CHECK_DIACRITIC,
    GATE_CHECK_FILL,
    GATE_CROSS_ENGINE_REREAD,
    GATE_DICTIONARY,
    GATE_NFC,
    GATE_VOTE,
    STATUS_INFERRED,
    STATUS_UNRESOLVED,
    STATUS_VERIFIED,
    CandidateVerification,
    CorrectionProposal,
    Evidence,
    VerificationReport,
    VerificationResult,
    VerifyOptions,
    make_event,
    proposal_id,
)

_MAX_DICTIONARY_PROPOSALS = 3   # giữ nhỏ — proposals chỉ để review, không áp dụng

_DISQUALIFIERS = frozenset({
    "candidate_conflict", "protected_touched", "reread_rejected",
    "suspicious_characters", "low_alnum_ratio", "no_vowel_word", "abnormal_length",
})


def _get(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _cand_dict(cand) -> dict:
    return {"rec_id": _get(cand, "rec_id", "") or "",
            "region": _get(cand, "region", "") or "",
            "engine": _get(cand, "engine", "") or "",
            "text": _get(cand, "text", "") or "",
            "variant_ref": _get(cand, "variant_ref", "") or "",
            "agreement_group": _get(cand, "agreement_group")}


def _region_dict(r) -> dict:
    return {"region": _get(r, "region", "") or "",
            "status": _get(r, "status", "") or "",
            "consensus_id": _get(r, "consensus_id")}


def _no_verification_state(upstream_state: str) -> ProcessingState:
    """Trạng thái khi KHÔNG có gì để verify. PROPAGATE lỗi terminal của
    upstream thay vì che thành not_applicable (nhất quán với
    rec_stage.recognize_regions): upstream `failed` (vd: file không tồn tại,
    không engine nào khả dụng) ⇒ FAILED; `not_applicable` (EMF/vector) hoặc
    success/partial mà 0 candidate ⇒ NOT_APPLICABLE (đúng nghĩa 'không có chữ
    để verify', không phải lỗi input)."""
    if upstream_state == "failed":
        return ProcessingState.FAILED
    return ProcessingState.NOT_APPLICABLE


def _focused_reread(cand, original, readings, reread):
    """Require an independent full-line match. For disputed digits also
    check the isolated glyph, using whitespace valleys for segmentation."""
    import cv2
    import numpy as np

    from core.aero.imaging.preprocessing import focused_view

    text = nfc_info(cand["text"])[1].strip()
    numeric = text.isdecimal()
    if len(readings) > 1 and not all(t.isdecimal() and len(t) == len(text) for t in readings):
        return None
    prepared = focused_view(original, numeric)
    if prepared is None:
        return None
    gray, view, scale, padded = prepared

    def match(image, suffix):
        result = reread(dict(cand, rec_id=cand["rec_id"] + suffix), image)
        if result and result[0] != cand["engine"]:
            return result[0], nfc_info(result[1].text or "")[1].strip()
        return None

    line = match(padded, ":focus")
    if not line or line[1] != text:
        return None
    if len(readings) == 1:
        return line[0]
    diff = [i for i in range(len(text)) if len({t[i] for t in readings}) > 1]
    if len(diff) != 1:
        return None
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ink = mask == (0 if mask.mean() > 127 else 255)
    edges = np.flatnonzero(np.diff(np.r_[False, ink.any(axis=0), False]))
    if len(edges) != 2 * len(text):
        return None
    i = diff[0]
    left, right = edges[2*i:2*i+2]
    glyph = view[:, round(left * scale):round(right * scale)]
    glyph = cv2.copyMakeBorder(glyph, 0, 0, 5, 5, cv2.BORDER_REPLICATE)
    if match(glyph, ":digit") == (line[0], text[i]):
        return line[0]
    return None


def _build_default_reread(buffers, adapters):
    """Re-read mặc định: engine KHÁC engine đã nhận dạng, trên chính buffer
    variant của candidate (cross-engine confirmation — spec §5). Adapter lỗi
    hoặc không khả dụng → bỏ qua engine đó."""
    if not buffers or not adapters:
        return None
    pool = {}
    for name, adapter in (adapters or {}).items():
        try:
            if not adapter.available().get("available"):
                continue
            adapter.initialize()
            pool[name] = adapter
        except RecAdapterError:
            continue
        except Exception:  # noqa: BLE001 — engine hỏng không sập verification
            continue
    if not pool:
        return None

    def reread(cand, buffer):
        if buffer is None:
            return None
        for name, adapter in pool.items():
            if name == cand["engine"]:
                continue
            try:
                return name, adapter.recognize(RecInput(key=cand["rec_id"], array=buffer))
            except RecAdapterError:
                continue
            except Exception:  # noqa: BLE001
                continue
        return None

    return reread


def _mark_count(text):
    return sum(bool(unicodedata.combining(c)) or c in "Đđ"
               for c in unicodedata.normalize("NFD", text))


def verify_regions(recognition_result, options=None, reread=None,
                   buffers=None, adapters=None) -> VerificationResult:
    """Verify MỘT RecognitionResult (Phase 07). Nhận object hoặc dict payload
    (verify-replay). `reread(cand, buffer) -> (engine, RecRawResult)|None` để
    inject; mặc định dựng từ buffers+adapters khi cả hai có mặt."""
    options = options or VerifyOptions()
    image_sha = str(_get(recognition_result, "image_sha256", "") or "")
    frame_id = int(_get(recognition_result, "frame_id", 0) or 0)
    upstream_state = str(_get(recognition_result, "state", "") or "")

    events = []
    if options.llm_calls:
        events.append(make_event(EventLevel.INFO, "llm_semantic_deferred",
                                 f"llm_calls={options.llm_calls} bị bỏ qua — Phase 08 "
                                 "tối thiểu không gọi LLM (ownership repair chờ O3)."))

    raw_candidates = _get(recognition_result, "candidates", ()) or ()
    candidates = [_cand_dict(c) for c in raw_candidates]
    regions = [_region_dict(r) for r in (_get(recognition_result, "regions", ()) or ())]
    consensus_by_region = {r["region"]: r["consensus_id"] for r in regions}

    if not candidates:
        state = _no_verification_state(upstream_state)
        events.append(make_event(
            EventLevel.INFO if state is ProcessingState.NOT_APPLICABLE else EventLevel.ERROR,
            "verify_no_candidates",
            f"upstream state='{upstream_state}' — không có candidate để verify; "
            "không sinh text thay thế."))
        report = VerificationReport(
            state=state.value, image_sha256=image_sha,
            frame_id=frame_id, candidates_total=0, verified=0, inferred=0,
            unresolved=0, proposals=0, review_required=0, conflicts=0,
            protected_tokens=0, gates_run=(), llm_calls_used=0,
            dictionary_sources=())
        return VerificationResult(state.value, image_sha,
                                  frame_id, (), report, tuple(events))

    terms = (load_terms(options.dictionary_path, tuple(options.extra_terms))
             if options.enable_dictionary else
             {"terms": frozenset(), "known_good": frozenset(), "sources": ()})
    dictionary = terms["terms"]
    known_good = terms["known_good"]

    use_focus = reread is None
    focus_budget = 24
    if reread is None:
        reread = _build_default_reread(buffers, adapters)
    reread_unavailable = reread is None
    if reread_unavailable:
        events.append(make_event(
            EventLevel.WARNING, "reread_unavailable",
            "không có buffer/adapter hoặc reread inject — không có bằng chứng ảnh; "
            "mọi verdict tối đa là inferred/unresolved (không thể verified)."))

    groups: OrderedDict = OrderedDict()
    for cand in candidates:
        groups.setdefault(cand["region"], []).append(cand)

    verifications = []
    gates_run = set()
    totals = dict(proposals=0, review=0, conflicts=0, protected=0,
                  rereads=0, reread_confirmed=0, reread_rejected=0, skipped_empty=0)

    for region_key, region_cands in groups.items():
        valid = [c for c in region_cands if c["text"].strip()]
        skipped = len(region_cands) - len(valid)
        if skipped:
            totals["skipped_empty"] += skipped
            events.append(make_event(
                EventLevel.WARNING, "verify_empty_text_skipped",
                f"region '{region_key}': {skipped} candidate text rỗng — bỏ qua, "
                "KHÔNG sinh text thay thế.", {"region": region_key}))
        if not valid:
            continue

        nfc_texts = {nfc_info(c["text"])[1].strip() for c in valid}
        if options.search_text_only and not any(ch.isalpha() for t in nfc_texts for ch in t):
            continue
        conflict = len(nfc_texts) > 1
        if conflict:
            totals["conflicts"] += 1
            events.append(make_event(
                EventLevel.WARNING, "region_candidate_conflict",
                f"region '{region_key}': {len(nfc_texts)} text khác nhau giữa "
                "candidates — cần review, không tự giải.", {"region": region_key}))

        # Phiếu conflict (một lần mỗi region, trên consensus/first candidate)
        vote_proposal_target = None
        if conflict and options.enable_vote:
            consensus_id = consensus_by_region.get(region_key)
            anchor = next((c for c in valid if c["rec_id"] == consensus_id), valid[0])
            merged, info = vote_candidates(
                anchor["text"], [(c["engine"], c["text"]) for c in valid])
            if merged and merged != anchor["text"] and info.get("merge") == "accepted":
                vote_proposal_target = (anchor, merged,
                                        sorted({c["engine"] for c in valid}))

        attempted = set()
        for cand in valid:
            text = cand["text"]
            flags, proposals, evidence = [], [], []
            is_nfc, nfc_text = nfc_info(text)
            if not is_nfc:
                flags.append("unicode_non_nfc")
                proposals.append(CorrectionProposal(
                    proposal_id=proposal_id(image_sha, frame_id, cand["rec_id"],
                                            GATE_NFC, nfc_text, ("nfc",)),
                    rec_id=cand["rec_id"], before=text, proposed_text=nfc_text,
                    evidence=(Evidence(EVIDENCE_UNICODE, "nfc", "heuristic"),),
                    gate=GATE_NFC, state_after=STATUS_INFERRED,
                    reason="Unicode NFC lossless — ghi log để row nhất quán; "
                           "downstream normalize_record NFC lần nữa."))
                gates_run.add(GATE_NFC)
            if suspicious_characters(text):
                flags.append("suspicious_characters")
            flags.extend(garbage_flags(text))
            spans = protected_spans(text, dictionary)
            totals["protected"] += len(spans)
            text_type = classify_text_type(text, {s["kind"] for s in spans})

            # Corroboration: engine khác đọc cùng text (NFC) trong region
            engines_same_text = {cand["engine"]} | {
                c["engine"] for c in valid
                if c["engine"] != cand["engine"] and nfc_info(c["text"])[1].strip() == nfc_text.strip()}
            if len(engines_same_text) >= 2:
                flags.append("cross_engine_agreement")

            if conflict:
                flags.append("candidate_conflict")
            if vote_proposal_target and cand["rec_id"] == vote_proposal_target[0]["rec_id"]:
                anchor, merged, engines = vote_proposal_target
                refs = ",".join(engines)
                proposals.append(CorrectionProposal(
                    proposal_id=proposal_id(image_sha, frame_id, cand["rec_id"],
                                            GATE_VOTE, merged, (refs,)),
                    rec_id=cand["rec_id"], before=anchor["text"], proposed_text=merged,
                    evidence=(Evidence(EVIDENCE_VOTE, refs, "corroboration"),),
                    gate=GATE_VOTE, state_after="review_required",
                    reason="Phiếu skeleton cross-engine trên text mâu thuẫn — "
                           "chỉ đề xuất review, không tự áp dụng."))
                gates_run.add(GATE_VOTE)

            # Dictionary: chỉ vá dấu cùng skeleton (quy tắc _dictionary_fix legacy)
            if options.enable_dictionary and len(proposals) < _MAX_DICTIONARY_PROPOSALS:
                applied = 0
                for hit in suggestions(text, dictionary):
                    if applied >= _MAX_DICTIONARY_PROPOSALS:
                        break
                    if plain_word(hit["raw"]) != plain_word(hit["candidate"]):
                        continue    # đổi skeleton — từ điển không được invent từ mới
                    if hit["raw"] in known_good:
                        continue    # veto _KNOWN_GOOD: chữ đúng của bản vẽ
                    if hit["candidate"] in _PLAIN_ONLY and has_mark(hit["raw"]):
                        continue    # TƯ-class: từ đã có dấu thì để phiếu engine
                    matched = hit["candidate"] if hit["raw"].isupper() else \
                        match_case(hit["raw"], hit["candidate"])
                    proposed = text[:hit["start"]] + matched + text[hit["end"]:]
                    if proposed == text:
                        continue
                    if not protected_values_preserved(text, proposed, spans):
                        events.append(make_event(
                            EventLevel.INFO, "dictionary_rejected_protected",
                            "Gợi ý từ điển đụng protected token — từ chối.",
                            {"rec_id": cand["rec_id"], "raw": hit["raw"]}))
                        continue
                    proposals.append(CorrectionProposal(
                        proposal_id=proposal_id(image_sha, frame_id, cand["rec_id"],
                                                GATE_DICTIONARY, proposed,
                                                (hit["candidate"],)),
                        rec_id=cand["rec_id"], before=text, proposed_text=proposed,
                        evidence=(Evidence(EVIDENCE_DICTIONARY, hit["candidate"],
                                           "heuristic"),),
                        gate=GATE_DICTIONARY, state_after=STATUS_INFERRED,
                        reason="Dictionary cùng skeleton (chỉ vá dấu) — inferred; "
                               "dictionary match không bao giờ tự verified."))
                    gates_run.add(GATE_DICTIONARY)
                    applied += 1

            # Re-read ảnh bằng engine khác — bằng chứng duy nhất cho verified
            if reread is not None and not options.lean:
                buffer = (buffers or {}).get(cand["variant_ref"])
                outcome = reread(cand, buffer)
                if outcome is not None:
                    engine2, raw2 = outcome
                    totals["rereads"] += 1
                    reread_text = (raw2.text or "")
                    _, reread_norm = nfc_info(reread_text)
                    reread_norm = reread_norm.strip()
                    ref = f"{engine2}:{cand['variant_ref']}"
                    if reread_norm and reread_norm == nfc_text.strip():
                        evidence.append(Evidence(EVIDENCE_REREAD, ref, "image"))
                        flags.append("reread_confirmed")
                        totals["reread_confirmed"] += 1
                        gates_run.add(GATE_CROSS_ENGINE_REREAD)
                    elif reread_norm:
                        gate = check_diacritic(text, reread_norm)
                        gate_name = GATE_CHECK_DIACRITIC
                        if gate:
                            gate = check_fill(text, reread_norm)
                            gate_name = GATE_CHECK_FILL
                        if not gate:
                            if (_mark_count(reread_norm) < _mark_count(text)
                                    or not protected_values_preserved(text, reread_norm, spans)):
                                flags.append("protected_touched")
                                proposals.append(CorrectionProposal(
                                    proposal_id=proposal_id(image_sha, frame_id,
                                                            cand["rec_id"],
                                                            gate_name, reread_norm, (ref,)),
                                    rec_id=cand["rec_id"], before=text,
                                    proposed_text=reread_norm,
                                    evidence=(Evidence(EVIDENCE_REREAD, ref, "image"),),
                                    gate=f"{gate_name}+protected_token",
                                    state_after="review_required",
                                    reason="Re-read khác engine nhưng đụng protected "
                                           "token — hạ review_required dù có bằng ảnh."))
                            else:
                                proposals.append(CorrectionProposal(
                                    proposal_id=proposal_id(image_sha, frame_id,
                                                            cand["rec_id"],
                                                            gate_name, reread_norm, (ref,)),
                                    rec_id=cand["rec_id"], before=text,
                                    proposed_text=reread_norm,
                                    evidence=(Evidence(EVIDENCE_REREAD, ref, "image"),),
                                    gate=gate_name, state_after=STATUS_VERIFIED,
                                    reason="Re-read engine khác đồng thuận thay đổi; "
                                           "gate invariant (skeleton/số/dấu câu) giữ."))
                                gates_run.add(gate_name)
                        else:
                            flags.append("reread_rejected")
                            totals["reread_rejected"] += 1
                            proposals.append(CorrectionProposal(
                                proposal_id=proposal_id(image_sha, frame_id,
                                                        cand["rec_id"], gate,
                                                        reread_norm, (ref,)),
                                rec_id=cand["rec_id"], before=text,
                                proposed_text=reread_norm,
                                evidence=(Evidence(EVIDENCE_REREAD, ref, "image"),),
                                gate=gate, state_after="review_required",
                                reason=f"Re-read khác nhưng gate từ chối ({gate}) — "
                                       "giữ nguyên văn, cần review."))

            focused = None
            needs_focus = not options.lean or (text.strip().isdecimal()
                            and conflict and all(t.isdecimal() for t in nfc_texts))
            if (needs_focus and use_focus and reread and focus_budget and text not in attempted
                    and (conflict or not evidence)
                    and (not conflict or text.strip().isdecimal())
                    and (not proposals or "reread_rejected" in flags)
                    and not (set(flags) & (_DISQUALIFIERS - {"candidate_conflict", "reread_rejected"}))):
                original = buffers.get(region_key + "/original")
                if original is not None:
                    attempted.add(text)
                    focus_budget -= 1
                    def retry(candidate, image):
                        if "focused_reread_attempted" not in flags:
                            flags.append("focused_reread_attempted")
                        totals["rereads"] += 1
                        return reread(candidate, image)

                    focused = _focused_reread(cand, original, nfc_texts, retry)
                    if focused:
                        totals["reread_confirmed"] += 1
                        evidence.append(Evidence(EVIDENCE_REREAD, f"{focused}:{region_key}/original:focus", "image"))
                        flags.append("focused_reread_confirmed")
                        gates_run.add(GATE_CROSS_ENGINE_REREAD)

            # Verdict
            verified_proposal = any(p.state_after == STATUS_VERIFIED for p in proposals)
            confirmed = any(e.kind == EVIDENCE_REREAD for e in evidence)
            disqualifiers = sorted(set(flags) & _DISQUALIFIERS)
            if focused or ((verified_proposal or confirmed) and "candidate_conflict" not in flags):
                status = STATUS_VERIFIED
            elif disqualifiers:
                status = STATUS_UNRESOLVED
            elif proposals or "cross_engine_agreement" in flags:
                status = STATUS_INFERRED
            else:
                # Không evidence, không proposal, không corroboration — không
                # conclusion được (spec §10: review_required, không nâng, không drop).
                status = STATUS_UNRESOLVED

            verifications.append(CandidateVerification(
                rec_id=cand["rec_id"], region=region_key, engine=cand["engine"],
                before=text, status=status, text_type=text_type,
                flags=tuple(flags), proposals=tuple(proposals),
                evidence=tuple(evidence), protected=spans))
            totals["proposals"] += len(proposals)
            totals["review"] += sum(1 for p in proposals if p.state_after == "review_required")

    verifications.sort(key=lambda v: (v.region, v.rec_id))
    counts = {s: sum(1 for v in verifications if v.status == s)
              for s in (STATUS_VERIFIED, STATUS_INFERRED, STATUS_UNRESOLVED)}
    if not verifications:
        # Mọi candidate đều text rỗng (không thể xảy ra từ Phase 07 — phòng vệ);
        # vẫn propagate lỗi terminal upstream nếu có (không che thành n.a.).
        state = _no_verification_state(upstream_state)
    elif counts[STATUS_UNRESOLVED]:
        state = ProcessingState.PARTIAL
    else:
        state = ProcessingState.SUCCESS
    report = VerificationReport(
        state=state.value, image_sha256=image_sha, frame_id=frame_id,
        candidates_total=len(candidates), verified=counts[STATUS_VERIFIED],
        inferred=counts[STATUS_INFERRED], unresolved=counts[STATUS_UNRESOLVED],
        proposals=totals["proposals"], review_required=totals["review"],
        conflicts=totals["conflicts"], protected_tokens=totals["protected"],
        gates_run=tuple(sorted(gates_run)), llm_calls_used=0,
        dictionary_sources=terms["sources"])
    events.append(make_event(
        EventLevel.INFO, "verification_complete",
        f"state={state.value} candidates={len(candidates)} "
        f"verified={counts[STATUS_VERIFIED]} inferred={counts[STATUS_INFERRED]} "
        f"unresolved={counts[STATUS_UNRESOLVED]} proposals={totals['proposals']} "
        f"rereads={totals['rereads']} confirmed={totals['reread_confirmed']}",
        {"conflicts": totals["conflicts"], "protected_tokens": totals["protected"],
         "rereads": totals["rereads"], "lean": options.lean,
         "skipped_empty": totals["skipped_empty"],
         "verification_version": "aero-recognition-verify-08"}))
    return VerificationResult(state.value, image_sha, frame_id,
                              tuple(verifications), report, tuple(events))
