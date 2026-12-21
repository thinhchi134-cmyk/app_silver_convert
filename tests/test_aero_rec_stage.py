"""Tests Phase 07 — rec stage với fake adapters (MOCK, không model thật).

Bao phủ yêu cầu spec Phase 07 §12:
- primary success và fallback;
- conflicting outputs và confidence isolation (ranking không dùng raw score);
- missing buffers và engine errors;
- cache identity và inference budgets (hard/advisory);
- raw text và evidence preservation;
- policy ladder adaptive; upstream states.
REAL paddle inference nằm ở tests/test_aero_paddle_rec_integration.py.
"""
import unittest

import numpy as np

from core.aero.recognizers.inference_cache import InferenceCache
from core.aero.imaging.preprocessing import (
    PreprocessingExecutionReport,
    PreprocessingResult,
    PreprocessingVariant,
)
from core.aero.recognizers.rec_adapters import BaseRecAdapter, RecInferenceError
from core.aero.recognizers.recognition import (
    POLICY_ADAPTIVE,
    POLICY_BOUNDED_COMPARE,
    POLICY_PRIMARY_ONLY,
    RecognitionBudget,
    RecognitionOptions,
)
from core.aero.recognizers.rec_stage import recognize_regions
from core.aero.types import ProcessingState


class FakeRecConfig:
    def __init__(self, tag):
        self._tag = tag

    def config_hash(self):
        return f"cfg-{self._tag}"

    def to_dict(self):
        return {"tag": self._tag}


class FakeRec(BaseRecAdapter):
    """Adapter giả định kịch bản theo variant key: 'ok'/'empty'/'err'."""

    name = "fake_rec"

    def __init__(self, tag, plan=None, available=True, conf=0.9):
        super().__init__(FakeRecConfig(tag))
        self.tag = tag
        self.name = f"fake_{tag}"          # instance name khớp khóa pool
        self.plan = plan or {}          # variant key -> ("ok"|"empty"|"err", text?)
        self._available = available
        self._default_conf = conf
        self.calls = []
        self.inits = 0
        self.closed = False
        self.init_seconds = 0.01

    def available(self):
        return {"available": self._available,
                "reason": None if self._available else "fake unavailable"}

    def initialize(self):
        from core.aero.recognizers.recognition import RecModelCard
        self.inits += 1
        self._card = RecModelCard(
            engine=self.name, model_name=f"fake-{self.tag}", framework="fake",
            checkpoint_sha256=f"sha-{self.tag}", score_available=True, calibrated=False)
        return self._card

    def run_batch(self, inputs):
        from core.aero.recognizers.rec_adapters import RecRawResult
        out = []
        for item in inputs:
            self.calls.append(item.key)
            action = self.plan.get(item.key, ("ok", None))
            kind = action[0]
            if kind == "err":
                raise RecInferenceError("fake_failure", f"lỗi giả {self.tag} trên {item.key}",
                                        {"tag": self.tag})
            text = action[1] if len(action) > 1 and action[1] is not None else f"OK-{self.tag}"
            if kind == "empty":
                text = ""
            conf = action[2] if len(action) > 2 else self._default_conf
            out.append(RecRawResult(key=item.key, text=text, confidence=conf,
                                    input_size=(item.array.shape[1], item.array.shape[0]),
                                    seconds=0.001))
        return out

    def close(self):
        self.closed = True
        self._card = None


def variant(region, op, sha=None):
    vid = f"{region}/{op}"
    return PreprocessingVariant(vid, region, op, {"config_hash": "x"}, (16, 32),
                                sha or f"pixel-{vid}", [], [], None)


def buffer_for(v):
    return np.full((v.size[1], v.size[0], 3), 200, np.uint8)


def preprocess_result(variants, state="success", sha="a" * 64, retain=True):
    buffers = {v.variant_id: buffer_for(v) for v in variants} if retain else {}
    return PreprocessingResult(
        provenance={"image_sha256": sha, "frame_id": 0},
        regions={}, variants=list(variants), decisions=[],
        report=PreprocessingExecutionReport(state, "verified", len(variants), 0, 0, ()),
        buffers=buffers)


def options(policy=POLICY_PRIMARY_ONLY, primary="fake_a", fallbacks=(), **kw):
    return RecognitionOptions(policy=policy, primary_engine=primary,
                              fallback_engines=tuple(fallbacks), **kw)


class PrimaryOnlyTests(unittest.TestCase):

    def test_primary_success_preserves_raw_text(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        raw = "  Alpha\tbeta  "
        adapter = FakeRec("a", plan={v.variant_id: ("ok", raw, 0.87)})
        result = recognize_regions(pre, options(), adapters={"fake_a": adapter})
        self.assertEqual(result.state, ProcessingState.SUCCESS.value)
        self.assertEqual(len(result.candidates), 1)
        c = result.candidates[0]
        self.assertEqual(c.text, raw)                     # nguyên văn, không strip
        self.assertEqual(c.confidence_raw, 0.87)
        self.assertIsNone(c.confidence_calibrated)
        self.assertFalse(c.from_cache)
        self.assertEqual(c.variant_ref, v.variant_id)
        self.assertEqual(c.model_card_version["engine"], "fake_a")
        self.assertEqual(result.regions[0].status, "recognized")
        self.assertFalse(result.regions[0].review_required)
        self.assertEqual(adapter.calls, [v.variant_id])
        self.assertEqual(result.report.policy, POLICY_PRIMARY_ONLY)

    def test_upstream_partial_warns_but_runs(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v], state="partial")
        result = recognize_regions(pre, options(), adapters={"fake_a": FakeRec("a")})
        self.assertEqual(result.state, ProcessingState.SUCCESS.value)
        self.assertIn("upstream_partial", [e.code for e in result.events])

    def test_upstream_not_applicable(self):
        pre = preprocess_result([], state="not_applicable")
        result = recognize_regions(pre, options(), adapters={"fake_a": FakeRec("a")})
        self.assertEqual(result.state, ProcessingState.NOT_APPLICABLE.value)

    def test_upstream_failed(self):
        pre = preprocess_result([variant("original:a", "original")], state="failed")
        result = recognize_regions(pre, options(), adapters={"fake_a": FakeRec("a")})
        self.assertEqual(result.state, ProcessingState.FAILED.value)

    def test_early_returns_have_serializable_report(self):
        # Regression (18/12/2026, benchmark sanity-20): early-return từng trả
        # report=None → RecognitionResult.to_dict() crash. Mọi state path phải
        # serialize được và report zero-initialized.
        cases = [
            (preprocess_result([], state="not_applicable"), options(),
             ProcessingState.NOT_APPLICABLE.value),
            (preprocess_result([variant("original:a", "original")], state="failed"),
             options(), ProcessingState.FAILED.value),
            (preprocess_result([variant("original:a", "original")], retain=False),
             options(), ProcessingState.FAILED.value),
            (preprocess_result([variant("original:a", "original")]),
             options(primary="missing_engine"), ProcessingState.FAILED.value),
        ]
        for pre, opts, expected in cases:
            with self.subTest(state=expected, policy=opts.policy):
                result = recognize_regions(pre, opts, adapters={"fake_a": FakeRec("a")})
                self.assertEqual(result.state, expected)
                payload = result.to_dict()          # không được crash
                self.assertIsNotNone(payload["report"])
                self.assertEqual(payload["report"]["state"], expected)
                self.assertEqual(payload["report"]["engines"], [])
                self.assertEqual(payload["report"]["infer_seconds"],
                                 round(payload["report"]["infer_seconds"], 6))


class FallbackTests(unittest.TestCase):
    def test_supported_letters_require_consistent_words_and_no_digits(self):
        from core.aero.recognizers.rec_stage import _letter_consensus
        from types import SimpleNamespace
        def choose(*texts):
            return _letter_consensus([
                SimpleNamespace(rec_id=i, engine=i // 2, text=s)
                for i, s in enumerate(texts)])
        self.assertEqual(choose("KHUNG NHM", "KHUNG NHÔM", "'KHUNG NHÔM."), 1)
        self.assertEqual(choose("RAY NHM DƯÓI", "RAY NHM DUÓI", "RAY NHÔM DƯỚI"), 2)
        self.assertIsNone(choose("A2", "AB2", "AB2."))
        self.assertIsNone(choose("KHUNG NHM", "KHUNG NHÔM", "KHUNG NAM"))

    def test_literal_agreement_wins_even_when_first_read_is_confident(self):
        v0 = variant("original:a", "original")
        v1 = variant("original:a", "upscale")
        a = FakeRec("a", plan={v0.variant_id: ("ok", "NHOM", 0.99),
                                v1.variant_id: ("ok", "NHÔM")})
        b = FakeRec("b", plan={v0.variant_id: ("ok", "NHÔM")})
        result = recognize_regions(
            preprocess_result([v0, v1]),
            options(POLICY_ADAPTIVE, "fake_a", ("fake_b",), corroborate_letters=True),
            adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(len(result.candidates), 3)
        self.assertEqual(result.regions[0].consensus_id, result.candidates[1].rec_id)

    def test_primary_error_falls_back(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a", plan={v.variant_id: ("err",)})
        b = FakeRec("b")
        result = recognize_regions(
            pre, options(POLICY_ADAPTIVE, "fake_a", ("fake_b",)),
            adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.candidates[0].engine, "fake_b")
        self.assertEqual(result.state, ProcessingState.SUCCESS.value)
        self.assertTrue(any(e.code.startswith("inference_failed:fake_a")
                            for e in result.events))
        self.assertEqual(a.calls, [v.variant_id])   # primary đã được thử
        self.assertEqual(b.calls, [v.variant_id])

    def test_adaptive_stops_on_good_primary(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a")
        b = FakeRec("b")
        result = recognize_regions(
            pre, options(POLICY_ADAPTIVE, "fake_a", ("fake_b",)),
            adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(len(a.calls), 1)
        self.assertEqual(b.calls, [])               # không chạy engine bổ sung
        self.assertEqual(result.candidates[0].engine, "fake_a")

    def test_empty_primary_retries_variant_then_stops(self):
        v0 = variant("original:a", "original")
        v1 = variant("original:a", "upscale")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a", plan={v0.variant_id: ("empty",), v1.variant_id: ("ok", "RETRY")})
        b = FakeRec("b")
        result = recognize_regions(
            pre, options(POLICY_ADAPTIVE, "fake_a", ("fake_b",), variant_retry_limit=1),
            adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.candidates[0].variant_ref, v1.variant_id)
        self.assertEqual(result.candidates[0].text, "RETRY")
        self.assertEqual(b.calls, [])               # fallback không cần thiết
        self.assertEqual(result.state, ProcessingState.SUCCESS.value)

    def test_retry_below_confidence_escalates(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a", plan={v.variant_id: ("ok", "YEU", 0.2)})
        b = FakeRec("b")
        result = recognize_regions(
            pre, options(POLICY_ADAPTIVE, "fake_a", ("fake_b",),
                         retry_below_confidence=0.5),
            adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(b.calls, [v.variant_id])   # confidence yếu ⇒ fallback chạy
        engines = {c.engine for c in result.candidates}
        self.assertEqual(engines, {"fake_a", "fake_b"})

    def test_all_engines_error_unreadable_not_fabricated(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a", plan={v.variant_id: ("err",)})
        b = FakeRec("b", plan={v.variant_id: ("err",)})
        result = recognize_regions(
            pre, options(POLICY_ADAPTIVE, "fake_a", ("fake_b",)),
            adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(result.state, ProcessingState.PARTIAL.value)
        self.assertEqual(result.candidates, ())
        s = result.regions[0]
        self.assertEqual(s.status, "unreadable")
        self.assertTrue(s.review_required)
        self.assertIn("no_candidate", s.reasons)
        self.assertEqual(sum(r.startswith("engine_failed:") for r in s.reasons), 2)
        self.assertEqual(result.report.regions_unreadable, 1)


class ConfidenceIsolationTests(unittest.TestCase):
    """Bất biến spec Phase 07 §1/§12: không so raw confidence cross-engine."""

    def _run(self, conf_a, conf_b):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a", plan={v.variant_id: ("ok", "ĐƯỜNG HUYỆN", conf_a)})
        b = FakeRec("b", plan={v.variant_id: ("ok", "DUONG HUYEN", conf_b)})
        return recognize_regions(
            pre, options(POLICY_BOUNDED_COMPARE, "fake_a", ("fake_b",)),
            adapters={"fake_a": a, "fake_b": b})

    def test_agreement_ignores_case_and_marks(self):
        result = self._run(0.99, 0.10)
        cands = result.candidates
        self.assertEqual(len(cands), 2)
        # fold("ĐƯỜNG HUYỆN") == fold("DUONG HUYEN") ⇒ cùng agreement group
        g = cands[0].agreement_group
        self.assertIsNotNone(g)
        self.assertEqual(g, cands[1].agreement_group)
        self.assertEqual(result.regions[0].agreement_groups[g],
                         tuple(c.rec_id for c in cands))
        self.assertEqual(cands[0].alignment["vs_best"], 0.0)
        self.assertEqual(cands[0].alignment["method"], "edit_distance_folded")

    def test_ranking_independent_of_confidence(self):
        # primary (pool order 0) thắng consensus DÙ score thấp hơn fallback
        low_primary = self._run(0.10, 0.99)
        high_primary = self._run(0.99, 0.10)
        first_a = low_primary.candidates[0].rec_id
        self.assertEqual(low_primary.regions[0].consensus_id, first_a)
        self.assertEqual(high_primary.regions[0].consensus_id, first_a)
        for r in (low_primary, high_primary):
            for c in r.candidates:
                self.assertIsNone(c.confidence_calibrated)
        # agreement group bằng nhau dù đổi score
        self.assertEqual(
            {c.agreement_group for c in low_primary.candidates},
            {c.agreement_group for c in high_primary.candidates})

    def test_conflicting_texts_form_separate_groups(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a", plan={v.variant_id: ("ok", "KT-1", 0.9)})
        b = FakeRec("b", plan={v.variant_id: ("ok", "KM-2", 0.8)})
        result = recognize_regions(
            pre, options(POLICY_BOUNDED_COMPARE, "fake_a", ("fake_b",)),
            adapters={"fake_a": a, "fake_b": b})
        self.assertIsNone(result.candidates[0].agreement_group)
        self.assertIsNone(result.candidates[1].agreement_group)
        self.assertEqual(result.report.agreement_groups, 0)
        self.assertEqual(result.regions[0].status, "recognized")


class MissingBufferTests(unittest.TestCase):

    def test_region_without_buffer_is_no_buffer(self):
        v1 = variant("original:a", "original")
        v2 = variant("original:b", "original")
        pre = preprocess_result([v1, v2])
        pre.buffers.pop(v2.variant_id)               # thiếu buffer region b
        result = recognize_regions(pre, options(), adapters={"fake_a": FakeRec("a")})
        self.assertEqual(result.state, ProcessingState.PARTIAL.value)
        by_region = {s.region: s for s in result.regions}
        self.assertEqual(by_region["original:a"].status, "recognized")
        b = by_region["original:b"]
        self.assertEqual(b.status, "no_buffer")
        self.assertTrue(b.review_required)
        self.assertEqual(result.report.regions_no_buffer, 1)

    def test_no_buffers_at_all_fails(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v], retain=False)
        result = recognize_regions(pre, options(), adapters={"fake_a": FakeRec("a")})
        self.assertEqual(result.state, ProcessingState.FAILED.value)
        self.assertIn("buffers_not_retained", [e.code for e in result.events])


class EngineAvailabilityTests(unittest.TestCase):

    def test_unavailable_engine_reduced_with_event(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a", available=False)
        b = FakeRec("b")
        result = recognize_regions(
            pre, options(POLICY_BOUNDED_COMPARE, "fake_a", ("fake_b",)),
            adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(result.state, ProcessingState.SUCCESS.value)
        self.assertIn("engine_unavailable:fake_a", [e.code for e in result.events])
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.candidates[0].engine, "fake_b")
        self.assertEqual(a.inits, 0)                 # không init engine unavailable

    def test_all_engines_unavailable_failed(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        result = recognize_regions(
            pre, options(POLICY_ADAPTIVE, "fake_a", ("fake_b",)),
            adapters={"fake_a": FakeRec("a", available=False),
                      "fake_b": FakeRec("b", available=False)})
        self.assertEqual(result.state, ProcessingState.FAILED.value)
        self.assertIn("no_engine_available", [e.code for e in result.events])

    def test_injected_adapters_not_closed_by_stage(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a")
        recognize_regions(pre, options(), adapters={"fake_a": a})
        self.assertFalse(a.closed)                   # caller owns


class CacheIdentityTests(unittest.TestCase):

    def test_second_run_hits_cache_without_engine(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a")
        cache = InferenceCache()
        r1 = recognize_regions(pre, options(), cache=cache, adapters={"fake_a": a})
        self.assertFalse(r1.candidates[0].from_cache)
        r2 = recognize_regions(pre, options(), cache=cache, adapters={"fake_a": a})
        self.assertTrue(r2.candidates[0].from_cache)
        self.assertEqual(len(a.calls), 1)            # engine chỉ gọi một lần
        self.assertEqual(r2.candidates[0].text, r1.candidates[0].text)

    def test_different_engine_does_not_reuse(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a")
        b = FakeRec("b")
        cache = InferenceCache()
        recognize_regions(pre, options(POLICY_BOUNDED_COMPARE, "fake_a", ("fake_b",)),
                          cache=cache, adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(len(a.calls), 1)
        self.assertEqual(len(b.calls), 1)            # engine khác ⇒ khóa khác
        r = recognize_regions(pre, options(POLICY_BOUNDED_COMPARE, "fake_a", ("fake_b",)),
                              cache=cache, adapters={"fake_a": a, "fake_b": b})
        self.assertTrue(all(c.from_cache for c in r.candidates))
        self.assertEqual(len(a.calls), 1)            # lần 2 toàn hit

    def test_same_pixels_different_region_still_keyed_by_content(self):
        # Hai region có CÙNG nội dung pixel (sha giống) ⇒ chia sẻ cache đúng
        # dedup thiết kế; khác region nhưng cùng content_identity + engine.
        v1 = variant("original:a", "original", sha="same-pixels")
        v2 = variant("original:b", "original", sha="same-pixels")
        pre = preprocess_result([v1, v2])
        a = FakeRec("a")
        cache = InferenceCache()
        result = recognize_regions(pre, options(), cache=cache, adapters={"fake_a": a})
        self.assertEqual(len(a.calls), 1)            # dedup theo nội dung pixel
        self.assertEqual(sum(c.from_cache for c in result.candidates), 1)

    def test_config_change_invalidates_cache(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a1 = FakeRec("a")
        a2 = FakeRec("a")
        a2.config = FakeRecConfig("khac")            # config_hash khác
        cache = InferenceCache()
        recognize_regions(pre, options(), cache=cache, adapters={"fake_a": a1})
        r = recognize_regions(pre, options(), cache=cache, adapters={"fake_a": a2})
        self.assertFalse(r.candidates[0].from_cache)


class BudgetTests(unittest.TestCase):

    def test_max_regions_hard_cut(self):
        variants = [variant(f"original:r{i}", "original") for i in range(3)]
        pre = preprocess_result(variants)
        a = FakeRec("a")
        result = recognize_regions(pre, options(), RecognitionBudget(max_regions=2),
                                   adapters={"fake_a": a})
        self.assertEqual(result.state, ProcessingState.PARTIAL.value)
        self.assertEqual(len(a.calls), 2)
        self.assertEqual(result.regions[2].status, "budget_skipped")
        self.assertIn("max_regions", result.report.limiting_budgets)
        self.assertEqual(result.report.budget_status, "within")

    def test_max_inference_calls_hard_stop(self):
        variants = [variant(f"original:r{i}", "original") for i in range(3)]
        pre = preprocess_result(variants)
        a = FakeRec("a")
        result = recognize_regions(pre, options(),
                                   RecognitionBudget(max_inference_calls=1),
                                   adapters={"fake_a": a})
        self.assertEqual(result.state, ProcessingState.PARTIAL.value)
        self.assertEqual(len(a.calls), 1)
        self.assertEqual(result.report.budget_status, "exhausted")
        self.assertIn("max_inference_calls", result.report.limiting_budgets)
        self.assertEqual([s.status for s in result.regions[1:]],
                         ["budget_skipped", "budget_skipped"])

    def test_max_engine_calls_per_region_truncates_ladder(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a")
        b = FakeRec("b")
        result = recognize_regions(
            pre, options(POLICY_BOUNDED_COMPARE, "fake_a", ("fake_b",)),
            RecognitionBudget(max_engine_calls_per_region=1),
            adapters={"fake_a": a, "fake_b": b})
        self.assertEqual(len(a.calls), 1)
        self.assertEqual(b.calls, [])                # rung thứ hai bị cắt
        self.assertIn("max_engine_calls_per_region", result.report.limiting_budgets)
        self.assertEqual(len(result.candidates), 1)

    def test_advisory_time_budget_records_without_cut(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        result = recognize_regions(
            pre, options(), RecognitionBudget(inference_time_budget_seconds=0.0),
            adapters={"fake_a": FakeRec("a")})
        self.assertEqual(result.state, ProcessingState.SUCCESS.value)
        self.assertIn("inference_time_budget_seconds", result.report.limiting_budgets)
        self.assertTrue(any(e.code == "budget_time_exceeded" for e in result.events))

    def test_cache_hits_do_not_consume_call_budget(self):
        v = variant("original:a", "original")
        pre = preprocess_result([v])
        a = FakeRec("a")
        cache = InferenceCache()
        recognize_regions(pre, options(), cache=cache, adapters={"fake_a": a})
        result = recognize_regions(pre, options(),
                                   RecognitionBudget(max_inference_calls=1),
                                   cache=cache, adapters={"fake_a": a})
        self.assertEqual(result.state, ProcessingState.SUCCESS.value)
        self.assertTrue(result.candidates[0].from_cache)



class DeskewFirstTests(unittest.TestCase):
    """C38: rectify-first ladder — original nghiêng đo được không được chặn
    rung deskew (escalation adaptive dừng ở rung đầu chấp nhận được)."""

    def _quality(self, angle):
        from core.aero.imaging.preprocessing import RegionQualityMetrics
        return RegionQualityMetrics(
            laplacian_variance=None, contrast=200.0, noise_mad=None,
            impulse_fraction=0.0, polarity="dark_on_light", illumination=0.0,
            orientation_deg=angle, scale_px=100.0, perspective=0.0,
            saturation=0.0, blank=False)

    def _variant(self, region, op, angle=None):
        vid = f"{region}/{op}"
        return PreprocessingVariant(vid, region, op, {"config_hash": "x"},
                                    (16, 32), f"pixel-{vid}", [], [],
                                    self._quality(angle) if angle is not None else None)

    def test_tilted_original_deskew_wins_first_rung(self):
        v0 = self._variant("original:a", "original", angle=8.0)
        v1 = self._variant("original:a", "deskew")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a", plan={v0.variant_id: ("ok", "GARBAGE", 0.3),
                               v1.variant_id: ("ok", "GOOD", 0.9)})
        result = recognize_regions(pre, options(POLICY_ADAPTIVE),
                                   adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v1.variant_id)
        self.assertEqual(result.candidates[0].text, "GOOD")
        self.assertEqual(result.candidates[0].variant_ref, v1.variant_id)

    def test_straight_original_stays_first(self):
        v0 = self._variant("original:a", "original", angle=0.5)
        v1 = self._variant("original:a", "deskew")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a")
        recognize_regions(pre, options(POLICY_ADAPTIVE), adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v0.variant_id)

    def test_threshold_respected(self):
        v0 = self._variant("original:a", "original", angle=1.5)
        v1 = self._variant("original:a", "deskew")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a")
        recognize_regions(pre, options(POLICY_ADAPTIVE), adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v0.variant_id)   # 1.5° < ngưỡng 2.0°

    def test_disabled_keeps_original_first(self):
        v0 = self._variant("original:a", "original", angle=8.0)
        v1 = self._variant("original:a", "deskew")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a")
        recognize_regions(pre,
                          options(POLICY_ADAPTIVE, deskew_first_angle_deg=None),
                          adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v0.variant_id)

    def test_quality_none_safe(self):
        v0 = self._variant("original:a", "original")   # quality=None
        v1 = self._variant("original:a", "deskew")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a")
        recognize_regions(pre, options(POLICY_ADAPTIVE), adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v0.variant_id)


class SmallTextFirstTests(unittest.TestCase):
    """C40: small-text-first ladder — original chữ nhỏ (scale_px dưới ngưỡng)
    đọc ra garbage KHÔNG rỗng vẫn acceptable=True nên chặn rung upscale;
    ladder phải đặt variant upscale/context có buffer lên đầu (cùng lỗi cấu
    trúc C38, trục chiều cao thay vì nghiêng)."""

    def _quality(self, scale):
        from core.aero.imaging.preprocessing import RegionQualityMetrics
        return RegionQualityMetrics(
            laplacian_variance=None, contrast=200.0, noise_mad=None,
            impulse_fraction=0.0, polarity="dark_on_light", illumination=0.0,
            orientation_deg=0.0, scale_px=scale, perspective=0.0,
            saturation=0.0, blank=False)

    def _variant(self, region, op, scale=None):
        vid = f"{region}/{op}"
        return PreprocessingVariant(vid, region, op, {"config_hash": "x"},
                                    (16, 32), f"pixel-{vid}", [], [],
                                    self._quality(scale) if scale is not None else None)

    def test_small_original_upscale_wins_first_rung(self):
        v0 = self._variant("original:a", "original", scale=11.0)
        v1 = self._variant("original:a", "upscale")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a", plan={v0.variant_id: ("ok", "LOCK NGIPA", 0.4),
                               v1.variant_id: ("ok", "LƯỚI NHỰA", 0.8)})
        result = recognize_regions(pre, options(POLICY_ADAPTIVE,
                                               upscale_first_height_px=24.0),
                                   adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v1.variant_id)
        self.assertEqual(result.candidates[0].text, "LƯỚI NHỰA")
        self.assertEqual(result.candidates[0].variant_ref, v1.variant_id)

    def test_tall_original_stays_first(self):
        v0 = self._variant("original:a", "original", scale=40.0)
        v1 = self._variant("original:a", "upscale")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a")
        recognize_regions(pre, options(POLICY_ADAPTIVE, upscale_first_height_px=24.0), adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v0.variant_id)   # 40px >= ngưỡng 24px

    def test_threshold_respected(self):
        v0 = self._variant("original:a", "original", scale=24.0)
        v1 = self._variant("original:a", "upscale")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a")
        recognize_regions(pre, options(POLICY_ADAPTIVE, upscale_first_height_px=24.0), adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v0.variant_id)   # 24px không < ngưỡng 24px

    def test_disabled_keeps_original_first(self):
        v0 = self._variant("original:a", "original", scale=11.0)
        v1 = self._variant("original:a", "upscale")
        pre = preprocess_result([v0, v1])
        a = FakeRec("a")
        recognize_regions(pre,
                          options(POLICY_ADAPTIVE, upscale_first_height_px=None),
                          adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v0.variant_id)

    def test_no_upscale_variant_falls_back_to_original(self):
        v0 = self._variant("original:a", "original", scale=11.0)
        v1 = self._variant("original:a", "deskew")   # không phải upscale/context
        pre = preprocess_result([v0, v1])
        a = FakeRec("a")
        recognize_regions(pre, options(POLICY_ADAPTIVE, upscale_first_height_px=24.0), adapters={"fake_a": a})
        self.assertEqual(a.calls[0], v0.variant_id)


class RegionOrderTests(unittest.TestCase):

    def test_region_order_is_variant_insertion_order(self):
        keys = ["original:c", "original:a", "original:b"]
        variants = [variant(k, "original") for k in keys]
        pre = preprocess_result(variants)
        result = recognize_regions(pre, options(), adapters={"fake_a": FakeRec("a")})
        self.assertEqual([s.region for s in result.regions], keys)


if __name__ == "__main__":
    unittest.main()
