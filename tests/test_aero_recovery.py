"""Phase 09 recovery — tests (9 nhóm operator + state propagation + CLI).

Bao phủ: (1) clipping phục hồi được qua redetection, (2) missed-region retry từ
gap hint, (3) unreadable retry variant chưa thử, (4) occlusion thật (opaque →
không "nhìn xuyên"), (5) thiếu pixels nguồn → no_pixels/review trung thực,
(6) không fabricate — verified CHỈ qua reverify, không sinh text, llm=0,
(7) budget cứng chống retry loop, (8) bất biến evidence + ledger provenance,
(9) deterministic. cộng: parity ngưỡng Phase 06, state propagation (failed/
not_applicable/partial), empty detection ≠ missing (X7), CLI recover-replay.

Không engine thật, không ảnh thật, không LLM — recognize/redetect/reverify
đều inject; crop tổng hợp bằng numpy.
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero.imaging.preprocessing import PreprocessingConfig  # noqa: E402
from core.aero.quality.recovery import (  # noqa: E402
    BLANK_RANGE,
    BLUR_LIMIT,
    CLASS_BOUNDARY_CLIPPING,
    CLASS_BLUR_LOSS,
    CLASS_DETECTOR_OMISSION,
    CLASS_OPAQUE_OCCLUSION,
    CLASS_PARTIAL_OCCLUSION,
    CLASS_UNKNOWN,
    KIND_EMPTY_DETECTION,
    KIND_GAP_HINT,
    KIND_UNREADABLE,
    KIND_UNRESOLVED,
    METHOD_REDETECTION,
    METHOD_VARIANTS,
    RecoveryOptions,
    STATE_INFERRED,
    STATE_REVIEW,
    STATE_VERIFIED,
    box_touches_border,
    classify_crop,
)
from core.aero.quality.recovery_stage import collect_signals, recover  # noqa: E402

SHA = "c" * 64


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def ink(h=30, w=40, seed=3):
    """Crop có 'ink' (text giả bằng noise) — ptp lớn, laplacian cao."""
    rng = np.random.default_rng(seed)
    arr = np.full((h, w, 3), 235, dtype=np.uint8)
    arr[4:h - 4, 4:w - 4] = rng.integers(0, 90, size=(h - 8, w - 8, 3)).astype(np.uint8)
    return arr


def blank(h=30, w=40, value=200):
    return np.full((h, w, 3), value, dtype=np.uint8)


def blurred_ink(h=40, w=40):
    """Gradient mượt — có ink (ptp>3) nhưng laplacian variance thấp (mờ)."""
    g = np.linspace(60, 140, w, dtype=np.uint8)
    arr = np.repeat(g[None, :], h, axis=0)
    return np.stack([arr] * 3, axis=-1)


def partial_ink(h=40, w=40):
    """Nửa trái đồng nhất (bị che), nửa phải có ink."""
    arr = ink(h, w)
    arr[:, : w // 2] = 240
    return arr


def rec_payload(regions=(), candidates=(), state="success", verifications=None,
                sha=SHA, frame=0):
    return {"recognition_version": "aero-recognition-07", "state": state,
            "image_sha256": sha, "frame_id": frame,
            "candidates": list(candidates), "regions": list(regions),
            "report": {}, "events": []}


def region_row(key, status, reasons=(), consensus=None):
    return {"region": key, "status": status, "consensus_id": consensus,
            "agreement_groups": {}, "review_required": False,
            "reasons": tuple(reasons)}


def cand(rec_id, region, engine, text, variant):
    return {"rec_id": rec_id, "region": region, "engine": engine, "text": text,
            "variant_ref": variant, "agreement_group": None, "confidence_raw": 0.9}


def ver_row(rec_id, region, engine, before, status, flags=()):
    return {"rec_id": rec_id, "region": region, "engine": engine, "before": before,
            "status": status, "flags": tuple(flags), "proposals": [],
            "evidence": []}


def ver_payload(rows, state="success", sha=SHA, frame=0):
    return {"verification_version": "aero-recognition-verify-08", "state": state,
            "image_sha256": sha, "frame_id": frame, "verifications": list(rows),
            "report": {}, "events": []}


def prepared_ns(regions_meta, source_size):
    return SimpleNamespace(regions=regions_meta,
                           provenance={"source_size": source_size})


def fake_recognize(mapping=None, default=("tesseract_rec", "PHỤC HỒI"), log=None):
    """recognize(key, buffer) -> (engine, text)|None; mapping theo key, log keys."""
    def recognize(key, buffer):
        if log is not None:
            log.append(key)
        if buffer is None:
            return None
        if mapping is not None and key in mapping:
            return mapping[key]
        return default
    return recognize


def fake_redetect(results, log=None):
    def redetect(box, margin=None):
        if log is not None:
            log.append((tuple(box), margin))
        return results
    return redetect


def fake_reverify(statuses, log=None):
    """reverify(payload) -> dict VerificationResult theo rec_id; statuses: dict
    rec_id->status hoặc callable(payload)->dict."""
    def reverify(payload):
        if log is not None:
            log.append(payload)
        rows = statuses(payload) if callable(statuses) else statuses
        return {"verifications": [{"rec_id": c["rec_id"],
                                   "status": rows.get(c["rec_id"], "unresolved")}
                                  for c in payload.get("candidates", [])]}
    return reverify


def codes(result):
    return [e.code for e in result.events]


def gaps_of(result):
    return result.missing_text_report.region_gaps


# ---------------------------------------------------------------------------
# 0) Parity ngưỡng Phase 06 + classify_crop thuần
# ---------------------------------------------------------------------------

class ThresholdParityTests(unittest.TestCase):

    def test_thresholds_mirror_phase06_config(self):
        cfg = PreprocessingConfig()
        self.assertEqual(BLANK_RANGE, float(cfg.blank_range))
        self.assertEqual(BLUR_LIMIT, float(cfg.blur_limit))


class ClassifyCropTests(unittest.TestCase):

    def test_blank_crop_is_opaque_occlusion(self):
        cls, ev = classify_crop(blank())
        self.assertEqual(cls, CLASS_OPAQUE_OCCLUSION)
        self.assertTrue(any("blank_range" in e for e in ev))

    def test_ptp_boundary_inclusive(self):
        # ptp đúng bằng blank_range → vẫn uniform (quy ước Phase 06 `<=`);
        # ptp tính trên luminance đã rint — dùng R=G=B để giá trị = gray.
        arr = np.zeros((10, 10, 3), dtype=np.uint8)
        arr[:5] = 0
        arr[5:] = 3  # ptp luminance = 3
        self.assertEqual(classify_crop(arr)[0], CLASS_OPAQUE_OCCLUSION)
        arr2 = np.zeros((10, 10, 3), dtype=np.uint8)
        arr2[:5] = 0
        arr2[5:] = 4  # ptp = 4 → không uniform
        self.assertNotEqual(classify_crop(arr2)[0], CLASS_OPAQUE_OCCLUSION)

    def test_blurred_ink_is_blur_loss(self):
        cls, ev = classify_crop(blurred_ink())
        self.assertEqual(cls, CLASS_BLUR_LOSS)
        self.assertTrue(any("blur_limit" in e for e in ev))

    def test_half_uniform_half_ink_is_partial_occlusion(self):
        cls, _ = classify_crop(partial_ink())
        self.assertEqual(cls, CLASS_PARTIAL_OCCLUSION)

    def test_border_box_is_clipping_before_pixels(self):
        cls, ev = classify_crop(ink(), box=(0, 10, 50, 40), image_size=(200, 100),
                                margin_px=2)
        self.assertEqual(cls, CLASS_BOUNDARY_CLIPPING)
        self.assertIn("box_touches_border_within_margin", ev)

    def test_interior_sharp_ink_is_unknown_not_gap(self):
        cls, ev = classify_crop(ink(), box=(50, 30, 90, 60), image_size=(200, 100))
        self.assertEqual(cls, CLASS_UNKNOWN)
        self.assertTrue(any("ink_present" in e for e in ev))

    def test_none_crop_is_unknown(self):
        self.assertEqual(classify_crop(None), (CLASS_UNKNOWN, ()))


class BoxTouchesBorderTests(unittest.TestCase):

    def test_none_safe(self):
        self.assertFalse(box_touches_border(None, (100, 100)))
        self.assertFalse(box_touches_border((0, 0, 10, 10), None))

    def test_interior_false_touching_true(self):
        self.assertFalse(box_touches_border((10, 10, 90, 90), (100, 100), 2))
        self.assertTrue(box_touches_border((0, 0, 90, 90), (100, 100), 2))
        self.assertTrue(box_touches_border((10, 10, 100, 100), (100, 100), 2))
        self.assertFalse(box_touches_border((3, 3, 97, 97), (100, 100), 2))


# ---------------------------------------------------------------------------
# Collect signals
# ---------------------------------------------------------------------------

class SignalCollectionTests(unittest.TestCase):

    def test_region_statuses_map_to_kinds(self):
        rec = rec_payload(regions=[
            region_row("r0", "unreadable", reasons=["low_conf"]),
            region_row("r1", "budget_skipped"),
            region_row("r2", "no_buffer"),
            region_row("r3", "no_variants"),
            region_row("r4", "recognized"),
        ])
        sigs = collect_signals(rec)
        kinds = [s.kind for s in sigs]
        self.assertEqual(kinds, [KIND_UNREADABLE, "budget_skipped_region",
                                 "no_buffer_region", "no_variants_region"])
        self.assertNotIn("recognized", [s.region for s in sigs])

    def test_unresolved_verification_becomes_signal_with_detail(self):
        rec = rec_payload(regions=[region_row("r0", "recognized")],
                          candidates=[cand("r1", "r0", "paddle_rec", "X", "r0/original")])
        ver = ver_payload([ver_row("r1", "r0", "paddle_rec", "X", "unresolved",
                                   flags=["cross_engine_conflict"])])
        sigs = collect_signals(rec, ver)
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0].kind, KIND_UNRESOLVED)
        self.assertEqual(sigs[0].detail["flags"], ("cross_engine_conflict",))
        self.assertEqual(sigs[0].detail["before"], "X")

    def test_gap_hint_expected_true_is_detector_omission(self):
        sigs = collect_signals(rec_payload(), gap_hints=[
            {"expected_text": True, "box": (120, 60, 190, 95), "note": "biển báo"}])
        self.assertEqual(sigs[0].kind, KIND_GAP_HINT)
        self.assertEqual(sigs[0].classification, CLASS_DETECTOR_OMISSION)
        self.assertEqual(sigs[0].expected_text, True)

    def test_gap_hint_expected_none_stays_unknown_and_none(self):
        # X7 trung thực: hint không kết luận được → expected_text=None, unknown.
        sigs = collect_signals(rec_payload(),
                               gap_hints=[{"expected_text": None, "box": (1, 2, 3, 4)}])
        self.assertIsNone(sigs[0].expected_text)
        self.assertEqual(sigs[0].classification, CLASS_UNKNOWN)

    def test_empty_detection_not_confirmed_missing(self):
        sigs = collect_signals(rec_payload(regions=[], candidates=[]))
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0].kind, KIND_EMPTY_DETECTION)
        self.assertIsNone(sigs[0].expected_text)
        self.assertEqual(sigs[0].classification, CLASS_UNKNOWN)

    def test_prepared_metadata_attaches_box_clipped_image_size(self):
        rec = rec_payload(regions=[region_row("original:aa:1", "unreadable")])
        prep = prepared_ns({"original:aa:1": {"crop": (0, 5, 60, 40),
                                              "clipped": True}}, (200, 100))
        sig = collect_signals(rec, prepared=prep)[0]
        self.assertEqual(sig.box, (0, 5, 60, 40))
        self.assertEqual(sig.image_size, (200, 100))
        self.assertEqual(sig.classification, CLASS_BOUNDARY_CLIPPING)
        self.assertIn("phase06_clipped_flag", sig.classification_evidence)

    def test_signal_order_deterministic(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable"),
                                   region_row("r1", "no_buffer")],
                          candidates=[cand("r9", "r0", "paddle_rec", "", "r0/original")])
        ver = ver_payload([ver_row("r9", "r0", "paddle_rec", "", "unresolved")])
        hints = [{"expected_text": True}]
        a = collect_signals(rec, ver, gap_hints=hints)
        b = collect_signals(rec, ver, gap_hints=hints)
        self.assertEqual([s.to_dict() for s in a], [s.to_dict() for s in b])
        # thứ tự tất định: regions → verifications → gap hints → empty detection
        self.assertEqual([s.signal_id for s in a],
                         ["sig-000", "sig-001", "sig-002", "sig-003"])
        self.assertEqual([s.kind for s in a],
                         [KIND_UNREADABLE, "no_buffer_region", KIND_UNRESOLVED,
                          KIND_GAP_HINT])

    def test_object_input_supported(self):
        rec = SimpleNamespace(state="success", image_sha256=SHA, frame_id=0,
                              regions=(SimpleNamespace(region="r0", status="unreadable",
                                                       reasons=("low_conf",)),),
                              candidates=())
        sigs = collect_signals(rec)
        self.assertEqual(sigs[0].kind, KIND_UNREADABLE)
        self.assertEqual(sigs[0].detail["reasons"], ("low_conf",))


# ---------------------------------------------------------------------------
# 1) Clipping phục hồi được + 2) missed-region retry (gap hint)
# ---------------------------------------------------------------------------

class ClippedRegionRecoveryTests(unittest.TestCase):

    def test_clipped_region_recovers_via_redetection(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable")])
        prep = prepared_ns({"r0": {"crop": (0, 0, 50, 30), "clipped": True}},
                           (200, 100))
        det_log, rec_log = [], []
        result = recover(rec, options=RecoveryOptions(), prepared=prep,
                         redetect=fake_redetect(
                             [{"bbox": (0, 0, 40, 25), "array": ink(25, 40),
                               "engine": "paddle_det"}], det_log),
                         recognize=fake_recognize(default=("tesseract_rec",
                                                            "CẮT BIÊN"),
                                                  log=rec_log))
        self.assertEqual(result.state, "success")
        cands = result.missing_text_report.recovery_candidates
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].text, "CẮT BIÊN")
        self.assertEqual(cands[0].method, METHOD_REDETECTION)
        self.assertEqual(cands[0].state, STATE_INFERRED)
        self.assertEqual(cands[0].grounding, "pixels")
        self.assertEqual(gaps_of(result)[0]["disposition"], "recovered")
        self.assertEqual(det_log, [((0, 0, 50, 30), 48)])  # box + margin mặc định
        self.assertEqual(rec_log, ["redetect:(0, 0, 40, 25)"])

    def test_gap_hint_missed_region_retry(self):
        rec = rec_payload()
        result = recover(rec, options=RecoveryOptions(),
                         gap_hints=[{"expected_text": True, "box": (120, 60, 190, 95)}],
                         redetect=fake_redetect(
                             [{"bbox": (120, 60, 190, 95), "array": ink(35, 70),
                               "engine": "paddle_det"}]),
                         recognize=fake_recognize(default=("tesseract_rec",
                                                            "BIỂN BÁO")))
        cands = result.missing_text_report.recovery_candidates
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0].text, "BIỂN BÁO")
        self.assertEqual(cands[0].method, METHOD_REDETECTION)
        sig = result.signals[0]
        self.assertEqual(sig.classification, CLASS_DETECTOR_OMISSION)

    def test_gap_hint_without_redetect_pixels_is_honest_review(self):
        # spec §10: review_required là kết quả HỢP LỆ; execution state `partial`
        # vì không có pixels để attempt (no_pixels — semantics đã tài liệu hóa).
        result = recover(rec_payload(), options=RecoveryOptions(),
                         gap_hints=[{"expected_text": True, "box": (1, 1, 9, 9)}])
        self.assertEqual(result.state, "partial")
        gap = gaps_of(result)[0]
        self.assertEqual(gap["disposition"], "review_required")
        self.assertEqual(result.report.recovered, 0)
        self.assertIn("no_pixels", result.report.outcomes)


# ---------------------------------------------------------------------------
# 3) Unreadable → variant retry chỉ khi CHƯA thử
# ---------------------------------------------------------------------------

class VariantRetryTests(unittest.TestCase):

    def test_unreadable_region_tries_untried_variants(self):
        rec = rec_payload(
            regions=[region_row("r0", "unreadable"), region_row("r1", "recognized")],
            candidates=[cand("r9", "r1", "paddle_rec", "ABC", "r1/original")])
        ver = ver_payload([ver_row("r9", "r1", "paddle_rec", "ABC", "unresolved")])
        buffers = {"r0/original": ink(), "r0/clahe": ink(seed=5),
                   "r1/original": ink(seed=7), "r1/clahe": ink(seed=9)}
        keys = []
        result = recover(rec, ver, RecoveryOptions(), buffers=buffers,
                         recognize=fake_recognize(
                             mapping={"r0/original": ("tesseract_rec", "MỘT"),
                                      "r1/clahe": ("tesseract_rec", "HAI")},
                             default=(None, None), log=keys))
        # r0: thử từ đầu; r1: BỎ QUA r1/original đã thử (candidate Phase 07)
        self.assertEqual(keys, ["r0/original", "r1/clahe"])
        texts = sorted(c.text for c in result.missing_text_report.recovery_candidates)
        self.assertEqual(texts, ["HAI", "MỘT"])
        for c in result.missing_text_report.recovery_candidates:
            self.assertEqual(c.method, METHOD_VARIANTS)
            self.assertEqual(c.state, STATE_INFERRED)


# ---------------------------------------------------------------------------
# 4) Occlusion thật — không "nhìn xuyên"
# ---------------------------------------------------------------------------

class OpaqueOcclusionTests(unittest.TestCase):

    def test_opaque_crop_no_see_through_recovery(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable")])
        prep = prepared_ns({"r0": {"crop": (50, 30, 90, 60), "clipped": False}},
                           (200, 100))
        buffers = {"r0/original": blank(30, 40), "r0/clahe": blank(30, 40, 201)}
        called = []
        result = recover(rec, options=RecoveryOptions(), prepared=prep, buffers=buffers,
                         recognize=fake_recognize(log=called))
        self.assertEqual(result.missing_text_report.recovery_candidates, ())
        gap = gaps_of(result)[0]
        self.assertEqual(gap["classification"], CLASS_OPAQUE_OCCLUSION)
        self.assertEqual(gap["disposition"], "no_recovery")
        self.assertEqual(result.report.outcomes.get("no_recovery_opaque"), 1)
        self.assertEqual(called, [])  # không attempt đọc 'xuyên' qua lớp che


# ---------------------------------------------------------------------------
# 5) Thiếu pixels nguồn
# ---------------------------------------------------------------------------

class MissingPixelsTests(unittest.TestCase):

    def test_no_buffers_no_pixels_review_required_partial(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable")])
        result = recover(rec, options=RecoveryOptions())  # không adapters/source/det
        self.assertEqual(result.state, "partial")
        self.assertIn("no_pixels", result.report.outcomes)
        gap = gaps_of(result)[0]
        self.assertEqual(gap["disposition"], "review_required")
        self.assertEqual(result.missing_text_report.recovery_candidates, ())
        self.assertEqual(result.missing_text_report.uncertainty["reverify"],
                         "unavailable")

    def test_redetect_disabled_by_options_is_not_an_error(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable")])
        opts = RecoveryOptions(enable_redetection=False, enable_variant_retry=False)
        result = recover(rec, options=opts)
        self.assertEqual(result.state, "partial")  # không attempt được gì
        self.assertEqual(gaps_of(result)[0]["disposition"], "review_required")


# ---------------------------------------------------------------------------
# 6) Không fabricate — verified chỉ qua reverify, không sinh text, llm=0
# ---------------------------------------------------------------------------

class NoFabricationTests(unittest.TestCase):

    def _recovering(self, **kwargs):
        rec = rec_payload()
        return recover(rec, options=RecoveryOptions(),
                       gap_hints=[{"expected_text": True, "box": (10, 10, 60, 40)}],
                       redetect=fake_redetect(
                           [{"bbox": (10, 10, 60, 40), "array": ink(),
                             "engine": "paddle_det"}]),
                       recognize=fake_recognize(default=("tesseract_rec", "TEXT NÀY")),
                       **kwargs)

    def test_default_candidates_are_inferred_never_verified(self):
        result = self._recovering()
        c = result.missing_text_report.recovery_candidates[0]
        self.assertEqual(c.state, STATE_INFERRED)
        self.assertIn("reverify_unavailable", codes(result))
        self.assertTrue(any("chưa có" in n or "pixel-grounded" in n
                            for n in (c.confidence_note,)))

    def test_verified_only_via_reverify(self):
        result = self._recovering(reverify=fake_reverify({"rec-000": "verified"}))
        c = result.missing_text_report.recovery_candidates[0]
        self.assertEqual(c.state, STATE_VERIFIED)
        self.assertIn("VERIFIED", c.confidence_note)
        self.assertEqual(result.report.budget_consumed["reverify"], 1)

    def test_reverify_unresolved_demotes_to_review(self):
        result = self._recovering(reverify=fake_reverify({"rec-000": "unresolved"}))
        c = result.missing_text_report.recovery_candidates[0]
        self.assertEqual(c.state, STATE_REVIEW)
        self.assertEqual(gaps_of(result)[0]["disposition"], "review_required")

    def test_reverify_inferred_keeps_inferred(self):
        result = self._recovering(reverify=fake_reverify({"rec-000": "inferred"}))
        c = result.missing_text_report.recovery_candidates[0]
        self.assertEqual(c.state, STATE_INFERRED)

    def test_reverify_error_keeps_inferred_with_event(self):
        def boom(payload):
            raise RuntimeError("engine hỏng")
        result = self._recovering(reverify=boom)
        c = result.missing_text_report.recovery_candidates[0]
        self.assertEqual(c.state, STATE_INFERRED)
        self.assertIn("reverify_error", codes(result))

    def test_reverify_budget_zero_blocks_and_marks_partial(self):
        result = recover(
            rec_payload(), options=RecoveryOptions(max_reverify_calls=0),
            gap_hints=[{"expected_text": True, "box": (10, 10, 60, 40)}],
            redetect=fake_redetect(
                [{"bbox": (10, 10, 60, 40), "array": ink(), "engine": "paddle_det"}]),
            recognize=fake_recognize(default=("tesseract_rec", "TEXT NÀY")),
            reverify=fake_reverify({"rec-000": "verified"}))
        c = result.missing_text_report.recovery_candidates[0]
        self.assertEqual(c.state, STATE_INFERRED)  # không verify được → không nâng
        self.assertIn("recovery_budget_exhausted", codes(result))
        self.assertEqual(result.state, "partial")

    def test_no_text_synthesis_when_recognize_returns_none(self):
        result = recover(rec_payload(), options=RecoveryOptions(),
                         gap_hints=[{"expected_text": True, "box": (1, 1, 9, 9)}],
                         redetect=fake_redetect(
                             [{"bbox": (1, 1, 9, 9), "array": ink(),
                               "engine": "paddle_det"}]),
                         recognize=fake_recognize(default=None))
        self.assertEqual(result.missing_text_report.recovery_candidates, ())
        self.assertEqual(gaps_of(result)[0]["disposition"], "review_required")

    def test_empty_engine_text_is_not_a_candidate(self):
        result = recover(rec_payload(), options=RecoveryOptions(),
                         gap_hints=[{"expected_text": True, "box": (1, 1, 9, 9)}],
                         redetect=fake_redetect(
                             [{"bbox": (1, 1, 9, 9), "array": ink(),
                               "engine": "paddle_det"}]),
                         recognize=fake_recognize(default=("tesseract_rec", "   ")))
        self.assertEqual(result.missing_text_report.recovery_candidates, ())
        self.assertIn("no_text", result.report.outcomes)

    def test_llm_calls_always_zero(self):
        result = self._recovering(reverify=fake_reverify({"rec-000": "verified"}))
        self.assertEqual(result.report.llm_calls_used, 0)
        self.assertEqual(
            result.missing_text_report.uncertainty["llm_semantic_gate"],
            "not_run (Phase 09 tối thiểu, không LLM)")

    def test_contextual_reconstruction_not_implemented(self):
        self.assertEqual(result_uncertainty_context(), "not_implemented (minimal scope)")


def result_uncertainty_context():
    r = recover(rec_payload(), options=RecoveryOptions())
    return r.missing_text_report.uncertainty["contextual_reconstruction"]


# ---------------------------------------------------------------------------
# 7) Budget cứng — chống retry loop
# ---------------------------------------------------------------------------

class BudgetTests(unittest.TestCase):

    def test_gap_cap_records_honest_review_required(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable"),
                                   region_row("r1", "unreadable"),
                                   region_row("r2", "unreadable")])
        result = recover(rec, options=RecoveryOptions(max_gap_signals=1),
                         buffers={"r0/original": ink(), "r1/original": ink(),
                                  "r2/original": ink()},
                         recognize=fake_recognize(default=None))
        self.assertIn("recovery_gap_cap_reached", codes(result))
        self.assertEqual(result.state, "partial")
        dispositions = [g["disposition"] for g in gaps_of(result)]
        self.assertEqual(dispositions.count("review_required"), 3)

    def test_recognition_budget_exhaustion_stops_attempts(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable")])
        buffers = {f"r0/v{i}": ink(seed=i) for i in range(5)}
        keys = []
        result = recover(rec, options=RecoveryOptions(max_recognitions=2), buffers=buffers,
                         recognize=fake_recognize(
                             default=("tesseract_rec", ""), log=keys))
        self.assertEqual(len(keys), 2)  # dừng đúng tại budget, không quét hết 5
        self.assertIn("recovery_budget_exhausted", codes(result))
        self.assertEqual(result.report.budget_consumed["recognitions"], 2)
        self.assertEqual(result.state, "partial")

    def test_redetection_budget_is_hard(self):
        # 3 gap hints, mỗi hint redetect trả region — max_redetections=1.
        # Region "recognized" dummy để không nổ empty_detection signal (test tập
        # trung vào budget redetection).
        hints = [{"expected_text": True, "box": (i, i, i + 8, i + 8)} for i in range(3)]
        calls = []

        def redetect(box, margin=None):
            calls.append(tuple(box))
            return [{"bbox": tuple(box), "array": ink(), "engine": "paddle_det"}]

        rec = rec_payload(regions=[region_row("r0", "recognized")],
                          candidates=[cand("r9", "r0", "paddle_rec", "OK",
                                           "r0/original")])
        result = recover(rec, options=RecoveryOptions(max_redetections=1),
                         gap_hints=hints, redetect=redetect,
                         recognize=fake_recognize(default=("tesseract_rec", "X")))
        self.assertEqual(len(calls), 1)
        self.assertIn("recovery_budget_exhausted", codes(result))
        self.assertEqual(result.report.budget_consumed["redetections"], 1)
        # hint còn lại: redetect không attempt → review_required trung thực
        self.assertEqual(sum(1 for g in gaps_of(result)
                             if g["disposition"] == "review_required"), 2)
        self.assertEqual(len(gaps_of(result)), 3)


# ---------------------------------------------------------------------------
# 8) Bất biến evidence + ledger provenance
# ---------------------------------------------------------------------------

class EvidencePreservationTests(unittest.TestCase):

    def test_inputs_not_mutated(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable",
                                              reasons=["low_conf"])],
                          candidates=[cand("r9", "r1", "paddle_rec", "ABC",
                                           "r1/original")])
        ver = ver_payload([ver_row("r9", "r1", "paddle_rec", "ABC", "unresolved")])
        rec_before, ver_before = copy.deepcopy(rec), copy.deepcopy(ver)
        recover(rec, ver, RecoveryOptions(),
                buffers={"r1/clahe": ink()},
                recognize=fake_recognize(default=("tesseract_rec", "HAI")))
        self.assertEqual(rec, rec_before)
        self.assertEqual(ver, ver_before)

    def test_original_texts_preserved_candidates_are_additions(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable")])
        result = recover(rec, options=RecoveryOptions(),
                         gap_hints=[{"expected_text": True, "box": (1, 1, 9, 9)}],
                         redetect=fake_redetect(
                             [{"bbox": (1, 1, 9, 9), "array": ink(),
                               "engine": "paddle_det"}]),
                         recognize=fake_recognize(default=("tesseract_rec", "BÔ SUNG")))
        # text gốc trong signal detail không bị thay thế
        sig = result.signals[0]
        self.assertNotIn("BÔ SUNG", json.dumps(sig.to_dict(), ensure_ascii=False))
        c = result.missing_text_report.recovery_candidates[0]
        self.assertEqual(c.text, "BÔ SUNG")
        self.assertTrue(c.evidence)  # provenance bắt buộc
        self.assertTrue(c.confidence_note)

    def test_ledger_records_every_attempt_including_failures(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable"),
                                   region_row("r1", "unreadable")])
        result = recover(rec, options=RecoveryOptions(), buffers={"r0/original": ink()},
                         recognize=fake_recognize(default=None))
        outcomes = [a.outcome for a in result.ledger]
        self.assertIn("no_pixels", outcomes)      # r1 không buffer → no_pixels
        self.assertIn("no_text", outcomes)        # r0 có buffer, engine trả None
        for a in result.ledger:
            self.assertTrue(a.attempt_id and a.signal_id and a.method)

    def test_empty_detection_gap_is_review_never_confirmed_missing(self):
        result = recover(rec_payload(regions=[], candidates=[]), RecoveryOptions())
        gap = gaps_of(result)[0]
        self.assertIsNone(gap["expected_text"])
        self.assertEqual(gap["disposition"], "review_required")
        self.assertEqual(gap["classification"], CLASS_UNKNOWN)
        self.assertIn("empty_detection_not_confirmed_missing", codes(result))


# ---------------------------------------------------------------------------
# State propagation (bài học Phase 08 — không che lỗi upstream)
# ---------------------------------------------------------------------------

class StatePropagationTests(unittest.TestCase):

    def test_upstream_failed_propagates(self):
        rec = rec_payload(regions=[], candidates=[], state="failed")
        result = recover(rec, options=RecoveryOptions())
        self.assertEqual(result.state, "failed")
        self.assertIn("recovery_upstream_failed", codes(result))
        self.assertEqual(result.report.state, "failed")

    def test_upstream_not_applicable_propagates(self):
        rec = rec_payload(regions=[], candidates=[], state="not_applicable")
        result = recover(rec, options=RecoveryOptions())
        self.assertEqual(result.state, "not_applicable")
        self.assertEqual(result.report.gaps, 0)  # không signal nào được thu

    def test_upstream_partial_yields_partial(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable")], state="partial")
        result = recover(rec, options=RecoveryOptions())
        self.assertEqual(result.state, "partial")

    def test_upstream_recognition_none_verification_only(self):
        # verification payload một mình (không recognition) → vẫn thu signal
        # unresolved; không crash.
        ver = ver_payload([ver_row("r1", "r0", "paddle_rec", "X", "unresolved")])
        result = recover({"state": "success", "image_sha256": SHA, "frame_id": 0,
                          "regions": [], "candidates": []}, ver, RecoveryOptions())
        kinds = [s.kind for s in result.signals]
        self.assertIn(KIND_UNRESOLVED, kinds)


# ---------------------------------------------------------------------------
# 9) Deterministic
# ---------------------------------------------------------------------------

class DeterminismTests(unittest.TestCase):

    def test_double_run_identical_payload(self):
        rec = rec_payload(regions=[region_row("r0", "unreadable")],
                          candidates=[cand("r9", "r1", "paddle_rec", "ABC",
                                           "r1/original")])
        ver = ver_payload([ver_row("r9", "r1", "paddle_rec", "ABC", "unresolved")])
        buffers = {"r1/clahe": ink(), "r0/original": ink(seed=11)}
        kwargs = dict(buffers=buffers,
                      recognize=fake_recognize(default=("tesseract_rec", "GHI")),
                      reverify=fake_reverify({"rec-000": "verified",
                                              "rec-001": "unresolved"}))
        a = recover(rec, ver, RecoveryOptions(), **dict(kwargs))
        b = recover(rec, ver, RecoveryOptions(), **dict(kwargs))
        self.assertEqual(a.to_dict(), b.to_dict())
        states = [c.state for c in a.missing_text_report.recovery_candidates]
        self.assertEqual(states, ["verified", "review_required"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class CliTests(unittest.TestCase):

    def _write(self, d, name, obj):
        p = Path(d) / name
        p.write_text(json.dumps(obj), encoding="utf-8")
        return str(p)

    def test_recover_replay_cli_end_to_end(self):
        from tools.aero_recover import main
        rec = rec_payload(regions=[region_row("r0", "unreadable")])
        ver = ver_payload([ver_row("r9", "r0", "paddle_rec", "", "unresolved")])
        with tempfile.TemporaryDirectory() as d:
            rp = self._write(d, "rec.json", rec)
            vp = self._write(d, "ver.json", ver)
            op = str(Path(d) / "out.json")
            rc = main(["recover-replay", vp, "--recognition", rp, "--out", op])
            self.assertEqual(rc, 0)
            payload = json.loads(Path(op).read_text(encoding="utf-8"))
            self.assertIn(payload["state"], ("success", "partial"))
            self.assertIn("recover-replay", payload["replay_note"])
            self.assertEqual(payload["report"]["llm_calls_used"], 0)
            # sig-000: unreadable r0 + sig-001: unresolved r0 → 2 gap
            self.assertEqual(len(payload["missing_text_report"]["region_gaps"]), 2)

    def test_recover_replay_cli_failed_upstream_rc1(self):
        from tools.aero_recover import main
        rec = rec_payload(regions=[], candidates=[], state="failed")
        ver = ver_payload([])
        with tempfile.TemporaryDirectory() as d:
            rp = self._write(d, "rec.json", rec)
            vp = self._write(d, "ver.json", ver)
            op = str(Path(d) / "out.json")
            rc = main(["recover-replay", vp, "--recognition", rp, "--out", op])
            self.assertEqual(rc, 1)
            payload = json.loads(Path(op).read_text(encoding="utf-8"))
            self.assertEqual(payload["state"], "failed")

    def test_load_gap_hints_list_and_dict(self):
        from tools.aero_recover import _load_gap_hints
        with tempfile.TemporaryDirectory() as d:
            lp = self._write(d, "hints_list.json",
                             [{"expected_text": True, "box": [1, 2, 3, 4]}])
            dp = self._write(d, "hints_dict.json",
                             {"hints": [{"expected_text": None}]})
            self.assertEqual(len(_load_gap_hints(SimpleNamespace(hints=lp))), 1)
            loaded = _load_gap_hints(SimpleNamespace(hints=dp))
            self.assertIsNone(loaded[0]["expected_text"])
            self.assertEqual(_load_gap_hints(SimpleNamespace(hints=None)), ())


if __name__ == "__main__":
    unittest.main()