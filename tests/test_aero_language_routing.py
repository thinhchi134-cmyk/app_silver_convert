"""Tests language routing (policy operator 18/12: vi -> probe engine có dấu,
còn lại -> non-vi engine) — fake adapters, không model thật.

Bao phủ: detect_language thuần; rec_stage áp routing sau consensus (consensus
chuyển sang candidate routed, first-pass giữ trong candidates + routed_from);
digit mismatch guard; adapter thiếu ⇒ giữ consensus + event; budget hết ⇒
routing không chạy; tắt routing ⇒ hành vi cũ; controller đưa text first-pass
vào alternatives của row.
"""
import unittest

import numpy as np

from core.aero.controller import ControllerOptions, run_ocr
from core.aero.recognizers.langdetect import detect_language
from core.aero.recognizers.rec_stage import recognize_regions
from core.aero.recognizers.recognition import (
    POLICY_PRIMARY_ONLY,
    RecognitionBudget,
    RecognitionOptions,
)
from tests.test_aero_rec_stage import FakeRec, preprocess_result, variant


def _opts(primary="fake_a", **kw):
    base = dict(policy=POLICY_PRIMARY_ONLY, primary_engine=primary,
                fallback_engines=(), language_routing=True,
                routing_probe_engine="fake_vi", routing_nonvi_engine="fake_en")
    base.update(kw)
    return RecognitionOptions(**base)


class DetectLanguageTests(unittest.TestCase):
    def test_word_views_preserve_vowel_shape_and_require_alignment(self):
        from core.aero.recognizers.rec_stage import _tone_base, _word_views
        self.assertEqual(_tone_base("MUỐI"), _tone_base("MUỖI"))
        self.assertNotEqual(_tone_base("MUỐI"), _tone_base("MUOI"))
        image = np.full((30, 120, 3), 255, dtype=np.uint8)
        image[4:25, 10:50] = image[4:25, 65:110] = 0
        self.assertEqual([i for i, _ in _word_views(image, "NHÀ PHỐ", "NHÀ PHÔ")], [1])
        self.assertFalse(list(_word_views(image, "NHÀ PHỐ", "NHÀ")))

    def test_diacritics_vie(self):
        self.assertEqual(detect_language("Cửa lưới chống muỗi"), "vie")

    def test_doc_vie(self):
        self.assertEqual(detect_language("đọc ray"), "vie")

    def test_plain_phrase_vie(self):
        self.assertEqual(detect_language("MAT BANG"), "vie")

    def test_english(self):
        self.assertEqual(detect_language("ground floor plan"), "eng")

    def test_digits_none(self):
        self.assertIsNone(detect_language("1870"))

    def test_empty_none(self):
        self.assertIsNone(detect_language(""))

    def test_no_diacritics_viet_none_limitation(self):
        # Limitation đã ghi: text Việt không dấu không suy ra được vie
        self.assertIsNone(detect_language("CA S SOI LUOI"))


class RoutingStageTests(unittest.TestCase):
    def setUp(self):
        self.v1 = variant("r1", "original")
        self.prep = preprocess_result([self.v1])
        self.budget = RecognitionBudget()

    def _run(self, plan_a, plan_vi, plan_en, adapters=None, options=None,
             budget=None):
        plan_a = plan_a or {"r1/original": ("ok", "CA S SOI LUOI")}
        plan_vi = plan_vi or {"r1/original": ("ok", "Cửa sổ lưới chống muỗi")}
        plan_en = plan_en or {"r1/original": ("ok", "ground floor plan")}
        adapters = adapters if adapters is not None else {
            "fake_a": FakeRec("a", plan_a),
            "fake_vi": FakeRec("vi", plan_vi),
            "fake_en": FakeRec("en", plan_en),
        }
        return recognize_regions(self.prep, options or _opts(),
                                 budget or self.budget, adapters=adapters)

    def test_lean_stops_on_agreement_and_respects_call_cap(self):
        plan = {"r1/original": ("ok", "THANH KÉO")}
        same = self._run(plan, plan, None, options=_opts(lean=True))
        self.assertEqual([c.engine for c in same.candidates], ["fake_a", "fake_vi"])
        split = self._run(plan, None, plan, options=_opts(lean=True))
        self.assertEqual([c.engine for c in split.candidates], ["fake_a", "fake_vi", "fake_en"])
        capped = self._run(plan, None, plan, options=_opts(lean=True),
                           budget=RecognitionBudget(max_engine_calls_per_region=1))
        self.assertEqual(len(capped.candidates), 1)

    def test_lean_routes_dimensions_without_vietnamese_probe(self):
        plan = {"r1/original": ("ok", "6300")}
        result = self._run(plan, None, plan, options=_opts(lean=True))
        self.assertEqual([c.engine for c in result.candidates], ["fake_a", "fake_en"])

    def test_search_skips_numbers_but_confirms_codes(self):
        from core.aero.decision.engine import DecisionOptions, decide_regions
        # V4 search-oriented: số thuần ⇒ deferred; mã chữ+số có ≥2 engine độc
        # lập đồng thuận literal ⇒ verified (không còn trạng thái accepted).
        for value, count, state in [("1880", 1, "deferred"), ("1.880,5", 1, "deferred"),
                                    ("HD100", 2, "verified"), ("Đ12", 2, "verified")]:
            with self.subTest(value=value):
                plan = {"r1/original": ("ok", value)}
                result = self._run(plan, None, plan, options=_opts(lean=True, search_text_only=True))
                self.assertEqual(len(result.candidates), count)
                decision = decide_regions(result, None, options=DecisionOptions(lean=True, search_text_only=True))
                self.assertEqual(decision.decisions[0].state, state)
                self.assertFalse(decision.unresolved)

    def test_lean_preserves_conflicting_dimensions(self):
        from core.aero.decision.engine import DecisionOptions, decide_regions
        result = self._run({"r1/original": ("ok", "6300", .99)}, None,
                           {"r1/original": ("ok", "8300", .90)}, options=_opts(lean=True))
        self.assertEqual({c.text for c in result.candidates}, {"6300", "8300"})
        decision = decide_regions(result, None, options=DecisionOptions(lean=True))
        self.assertIsNone(decision.decisions[0].selected_text)

    def test_app_keeps_first_read_for_digit_change_or_below_minimum(self):
        for text, score in [("Nhà 12", 0.99), ("Nhà 10", 0.72)]:
            with self.subTest(text=text):
                result = self._run({"r1/original": ("ok", "NHA 10", 0.96)},
                                   {"r1/original": ("ok", text, score)}, None,
                                   options=_opts(corroborate_letters=True, output_minimum=0.85))
                selected = result.regions[0].consensus_id
                self.assertEqual(next(c.text for c in result.candidates if c.rec_id == selected), "NHA 10")

    def test_padded_read_requires_agreement(self):
        self.prep = preprocess_result([variant("r1", op) for op in
                                       ("original", "context", "context_thin")])
        for second, expected in [("NHÀ PHỐ", "NHÀ PHỐ"), ("CỬA GỖ", "CA S SOI LUOI")]:
            result = self._run(None, {"r1/original": ("ok", "NHÀ MÁY", .6),
                                      "r1/context": ("ok", "NHÀ PHỐ", .94),
                                      "r1/context_thin": ("ok", second, .9)}, None,
                               options=_opts(corroborate_letters=True, output_minimum=.85))
            winner = result.regions[0].consensus_id
            self.assertEqual(next(c.text for c in result.candidates if c.rec_id == winner), expected)

    def test_vi_region_uses_probe_text(self):
        res = self._run(None, None, None)
        by_id = {c.rec_id: c for c in res.candidates}
        rs = res.regions[0]
        cons = by_id[rs.consensus_id]
        self.assertEqual(cons.text, "Cửa sổ lưới chống muỗi")
        self.assertEqual(cons.engine, "fake_vi")
        self.assertEqual(cons.language_hint, "vie")
        self.assertEqual(len(rs.routed_from), 1)
        self.assertIn(cons.rec_id, [c.rec_id for c in res.candidates])
        # first-pass vẫn còn trong candidates (evidence preserved)
        texts = [c.text for c in res.candidates]
        self.assertIn("CA S SOI LUOI", texts)
        self.assertTrue(any(e.code == "language_routed" for e in res.events))

    def test_nonvi_region_uses_nonvi_engine(self):
        res = self._run(None, {"r1/original": ("ok", "OK no diacritics")}, None)
        by_id = {c.rec_id: c for c in res.candidates}
        rs = res.regions[0]
        cons = by_id[rs.consensus_id]
        self.assertEqual(cons.engine, "fake_en")
        self.assertEqual(cons.text, "ground floor plan")
        self.assertIsNone(cons.language_hint)

    def test_routing_disabled_keeps_primary(self):
        res = self._run(None, None, None,
                        options=_opts(language_routing=False))
        by_id = {c.rec_id: c for c in res.candidates}
        cons = by_id[res.regions[0].consensus_id]
        self.assertEqual(cons.engine, "fake_a")
        self.assertEqual(res.regions[0].routed_from, ())

    def test_missing_probe_keeps_consensus_and_events(self):
        adapters = {"fake_a": FakeRec("a"), "fake_en": FakeRec("en")}
        res = self._run(None, None, None, adapters=adapters)
        by_id = {c.rec_id: c for c in res.candidates}
        cons = by_id[res.regions[0].consensus_id]
        self.assertEqual(cons.engine, "fake_a")
        self.assertTrue(any(e.code == "language_routing_unavailable"
                            for e in res.events))

    def test_digit_mismatch_flagged(self):
        res = self._run({"r1/original": ("ok", "Hotline 0907673791")},
                        {"r1/original": ("ok", "Số 0007673791")}, None)
        rs = res.regions[0]
        self.assertIn("digit_mismatch_routed_firstpass", rs.reasons)
        self.assertTrue(any(e.code == "language_routing_digit_mismatch"
                            for e in res.events))

    def test_digit_mismatch_keeps_firstpass_consensus(self):
        # C41 digit-safe: probe sai chữ số ⇒ KHÔNG phát hành text probe kể cả
        # khi corroborate_letters OFF — chữ số là vùng không mơ hồ; consensus
        # giữ first-pass, routed chỉ còn candidate + cờ guard.
        res = self._run({"r1/original": ("ok", "Hotline 0907673791")},
                        {"r1/original": ("ok", "Số 0007673791")}, None)
        rs = res.regions[0]
        selected = next(c.text for c in res.candidates
                        if c.rec_id == rs.consensus_id)
        self.assertEqual(selected, "Hotline 0907673791")
        self.assertIn("digit_mismatch_routed_firstpass", rs.reasons)

    def test_word_mismatch_flagged(self):
        # Khác cấp từ (skeleton lệch) ⇒ guard word; khác DẤU thuần ⇒ KHÔNG flag
        res = self._run({"r1/original": ("ok", "Cửa đó lưới")},
                        {"r1/original": ("ok", "Cửa số lưới")}, None)
        rs = res.regions[0]
        self.assertIn("word_mismatch_routed_firstpass", rs.reasons)
        self.assertTrue(any(e.code == "language_routing_word_mismatch"
                            for e in res.events))

    def test_diacritic_only_difference_not_flagged(self):
        res = self._run({"r1/original": ("ok", "Cửa đó lưới")},
                        {"r1/original": ("ok", "Cửa đỏ lưới")}, None)
        rs = res.regions[0]
        self.assertNotIn("word_mismatch_routed_firstpass", rs.reasons)

    def test_budget_exhausted_routing_skipped(self):
        budget = RecognitionBudget(max_inference_calls=1)
        res = self._run(None, None, None, budget=budget)
        by_id = {c.rec_id: c for c in res.candidates}
        cons = by_id[res.regions[0].consensus_id]
        self.assertEqual(cons.engine, "fake_a")
        self.assertEqual(res.regions[0].routed_from, ())

    def test_probe_empty_falls_to_nonvi(self):
        res = self._run(None, {"r1/original": ("empty",)}, None)
        by_id = {c.rec_id: c for c in res.candidates}
        cons = by_id[res.regions[0].consensus_id]
        self.assertEqual(cons.engine, "fake_en")


class RoutingRowAlternativesTests(unittest.TestCase):
    def test_first_pass_text_in_row_alternatives(self):
        v1 = variant("r1", "original")
        prep = preprocess_result([v1])
        adapters = {
            "fake_a": FakeRec("a", {"r1/original": ("ok", "CA S SOI LUOI")}),
            "fake_vi": FakeRec("vi", {"r1/original": ("ok", "Cửa sổ lưới")}),
            "fake_en": FakeRec("en", {"r1/original": ("ok", "x")}),
        }
        result = run_ocr(
            "unused.jpg",
            options=ControllerOptions(run_verify=False, run_recovery=False,
                                      run_layout=False),
            recognition_options=_opts(),
            prepared=prep,
            adapters=adapters,
        )
        self.assertEqual(len(result.rows), 1)
        row = result.rows[0]
        self.assertEqual(row["text"], "Cửa sổ lưới")
        self.assertEqual(row["engine"], "fake_vi")
        gates = [a.get("gate") for a in row["alternatives"]]
        self.assertIn("language_routing", gates)
        alt = next(a for a in row["alternatives"]
                   if a.get("gate") == "language_routing")
        self.assertEqual(alt["before"], "CA S SOI LUOI")
        self.assertEqual(alt["proposed_text"], "Cửa sổ lưới")


if __name__ == "__main__":
    unittest.main()
