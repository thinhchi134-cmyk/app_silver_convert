"""Tests AERO V3 — Final Decision Engine (core/aero/decision/).

Bao phủ master prompt §8 (Final Decision Engine), §9 (cross-region), §10
(scoring), §14.4 (unresolved) và tích hợp controller/compat/export:
- alignment: lớp ký tự dễ nhầm là tín hiệu, không phải bảng thay thế;
- numeric/text/technical arbiter: chỉ giải khi đủ bằng chứng;
- scoring: term thiếu bị loại + chuẩn hóa trọng số, không bịa confidence;
- decide_regions: verified re-read mạnh nhất; tie ⇒ conflict; không sửa text;
- run_ocr: stage DECIDED trong state machine, row review_required khi
  conflict/unresolved, alternatives bảo toàn consensus cũ;
- RowMapper + export_aero_unresolved: không mất dữ liệu chưa phân xử được.

MOCK hoàn toàn — không engine, không pixel, không GT.
"""
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace

from core.aero.decision.alignment import (
    DIFF_CONFUSABLE,
    DIFF_DIACRITICS,
    DIFF_IDENTICAL,
    DIFF_STRUCTURAL,
    char_diff,
    confusable,
    has_vietnamese_marks,
    word_diff,
)
from core.aero.decision.crossregion import cross_region_support
from core.aero.decision.engine import (
    CLASS_ENGLISH,
    CLASS_MIXED,
    CLASS_NUMERIC,
    CLASS_TECHNICAL,
    CLASS_VIETNAMESE,
    DecisionOptions,
    GroupInfo,
    classify_region,
    decide_regions,
)
from core.aero.decision.numeric import numeric_like
from core.aero.decision.scoring import DecisionWeights, final_score
from core.aero.decision.technical import protected_signature


# ---------------------------------------------------------------------------
# Helpers — fake candidates/regions cùng shape RecognitionResult (dict)
# ---------------------------------------------------------------------------

def cand(rec_id, region, engine, text, variant=None, conf=0.9):
    return {"rec_id": rec_id, "region": region, "engine": engine,
            "text": text, "confidence_raw": conf, "agreement_group": None,
            "variant_ref": variant or f"{region}/original"}


def recognized(candidates, state="success", sha="sha-test"):
    regions = []
    seen = {}
    for c in candidates:
        rk = c["region"]
        if rk not in seen:
            seen[rk] = c["rec_id"]
            regions.append({"region": rk, "status": "recognized",
                            "consensus_id": c["rec_id"],
                            "candidate_ids": (c["rec_id"],),
                            "review_required": False})
    return {"state": state, "image_sha256": sha, "frame_id": 0,
            "candidates": candidates, "regions": regions,
            "report": {"regions_total": len(regions),
                       "candidates": len(candidates)}}


def verified(*pairs):
    return {"state": "success", "verifications": [
        {"rec_id": rid, "region": "r", "engine": "e", "before": "t",
         "status": st, "text_type": "text", "flags": (), "proposals": (),
         "evidence": (), "protected": ()} for rid, st in pairs]}


def group(index, text, engines=(), variants=(), verified=False, unresolved=False,
          rec_ids=None):
    return GroupInfo(index=index, text=text,
                     rec_ids=tuple(rec_ids or (f"r{index}",)),
                     engines=frozenset(engines), variant_refs=frozenset(variants),
                     verified=verified, unresolved=unresolved)


# ---------------------------------------------------------------------------
# alignment (master prompt §8.1/§8.2)
# ---------------------------------------------------------------------------

class AlignmentTests(unittest.TestCase):
    def test_confusable_pairs_are_evidence_only(self):
        for a, b in [("0", "O"), ("0", "D"), ("1", "I"), ("1", "l"),
                     ("2", "Z"), ("5", "S"), ("6", "8"), ("8", "B"), ("9", "8")]:
            self.assertTrue(confusable(a, b), f"{a}↔{b} phải cùng lớp dễ nhầm")
        self.assertFalse(confusable("3", "8"))
        self.assertFalse(confusable("A", "0"))

    def test_char_diff_kinds(self):
        self.assertEqual(char_diff("8100", "8100")["kind"], DIFF_IDENTICAL)
        d = char_diff("MẶT BẰNG TĂNG", "MẶT BẰNG TẦNG")
        self.assertEqual(d["kind"], DIFF_DIACRITICS)
        d = char_diff("8100", "B100")
        self.assertEqual(d["kind"], DIFF_CONFUSABLE)
        d = char_diff("6300", "630O0")
        self.assertEqual(d["kind"], DIFF_STRUCTURAL)

    def test_word_diff_diacritics_vs_structural(self):
        d = word_diff("MẶT BẰNG TĂNG 14", "MẶT BẰNG TẦNG 14")
        self.assertEqual(d["kind"], DIFF_DIACRITICS)
        self.assertFalse(d["structural"])
        d = word_diff("MẶT BẰNG TẦNG 14", "MẶT CẮT A-A 14")
        self.assertEqual(d["kind"], DIFF_STRUCTURAL)
        self.assertTrue(d["structural"])

    def test_vietnamese_marks(self):
        self.assertTrue(has_vietnamese_marks("MẶT BẰNG TẦNG"))
        self.assertTrue(has_vietnamese_marks("đường"))
        self.assertFalse(has_vietnamese_marks("KHOAN"))


# ---------------------------------------------------------------------------
# classification + numeric_like
# ---------------------------------------------------------------------------

class ClassificationTests(unittest.TestCase):
    def test_numeric_like(self):
        for text in ["8100", "6300", "+48.700", "1/100", "3.5"]:
            self.assertTrue(numeric_like(text), text)
        for text in ["D12.01-300x600", "HELLO", "", "TL 1/25", "Ø16a200"]:
            self.assertFalse(numeric_like(text), text)

    def test_classify(self):
        self.assertEqual(classify_region("8100"), CLASS_NUMERIC)
        self.assertEqual(classify_region("+48.700"), CLASS_TECHNICAL)  # cao độ
        self.assertEqual(classify_region("MẶT BẰNG TẦNG 14"), CLASS_VIETNAMESE)
        self.assertEqual(classify_region("PHÒNG NGỦ"), CLASS_VIETNAMESE)
        self.assertEqual(classify_region("D12.01-300x600"), CLASS_TECHNICAL)
        self.assertEqual(classify_region("TL 1/25"), CLASS_TECHNICAL)
        self.assertEqual(classify_region("Ø16a200"), CLASS_TECHNICAL)
        self.assertEqual(classify_region("Hello world"), CLASS_ENGLISH)
        self.assertEqual(classify_region("ACONS 2026"), CLASS_MIXED)


# ---------------------------------------------------------------------------
# scoring (master prompt §10)
# ---------------------------------------------------------------------------

class ScoringTests(unittest.TestCase):
    def test_missing_terms_renormalized_not_fabricated(self):
        terms = {"visual_evidence": None, "independent_engine_agreement": 1.0,
                 "preprocessing_stability": None, "character_alignment": 0.5,
                 "geometry_quality": 1.0, "calibrated_confidence": None,
                 "contextual_consistency": None}
        score, used, missing = final_score(terms)
        self.assertIn("calibrated_confidence", missing)
        self.assertIn("visual_evidence", missing)
        self.assertEqual(set(used), {"independent_engine_agreement",
                                     "character_alignment", "geometry_quality"})
        expected = (0.25 * 1.0 + 0.10 * 0.5 + 0.10 * 1.0) / 0.45
        self.assertAlmostEqual(score, expected)

    def test_no_evidence_no_score(self):
        score, used, missing = final_score({"calibrated_confidence": None})
        self.assertIsNone(score)
        self.assertEqual(used, {})

    def test_invalid_values_rejected(self):
        for bad in [float("nan"), float("inf"), 1.5, -0.1, "x"]:
            score, used, _ = final_score({"visual_evidence": bad})
            self.assertIsNone(score)
            self.assertEqual(used, {})

    def test_weights_are_initial_not_calibrated(self):
        w = DecisionWeights()
        self.assertEqual(w.as_dict()["calibrated_confidence"], 0.10)


# ---------------------------------------------------------------------------
# arbiters (master prompt §8.1–§8.3)
# ---------------------------------------------------------------------------

class NumericArbiterTests(unittest.TestCase):
    def test_confusable_resolved_by_engine_agreement(self):
        from core.aero.decision import numeric
        rep = group(0, "6300", engines=("paddle_rec", "tesseract_rec"))
        other = group(1, "8300", engines=("paddle_rec",))
        eligible, outcome, reason, _ = numeric.eligible_groups([rep, other], rep)
        self.assertEqual(outcome, "resolve")
        self.assertEqual(eligible, [0])
        self.assertEqual(reason, "numeric_confusable_engine_agreement")

    def test_no_agreement_is_unresolved(self):
        from core.aero.decision import numeric
        rep = group(0, "6300", engines=("paddle_rec",))
        other = group(1, "8300", engines=("tesseract_rec",))
        eligible, outcome, reason, _ = numeric.eligible_groups([rep, other], rep)
        self.assertEqual(outcome, "unresolved")
        self.assertEqual(eligible, [])
        self.assertEqual(reason, "numeric_insufficient_engine_agreement")

    def test_structure_conflict_needs_image_evidence(self):
        from core.aero.decision import numeric
        rep = group(0, "6300", engines=("paddle_rec", "tesseract_rec"))
        other = group(1, "63000", engines=("paddle_rec", "vietocr_rec"))
        # Khác độ dài ⇒ engine agreement KHÔNG giải được — conflict
        eligible, outcome, reason, _ = numeric.eligible_groups([rep, other], rep)
        self.assertEqual(outcome, "conflict")
        self.assertEqual(eligible, [])
        self.assertEqual(reason, "numeric_structure_conflict")
        # Chỉ verified re-read giải được — và chỉ chọn phía có evidence ảnh
        other_v = group(1, "63000", engines=("paddle_rec",), verified=True)
        eligible, outcome, reason, _ = numeric.eligible_groups([rep, other_v], rep)
        self.assertEqual(outcome, "resolve")
        self.assertEqual(eligible, [1])


class TextArbiterTests(unittest.TestCase):
    def test_diacritic_conflict_resolved_by_engine_agreement(self):
        from core.aero.decision import text as text_mod
        rep = group(0, "MẶT BẰNG TẦNG 14",
                    engines=("paddle_rec", "vietocr_rec"))
        other = group(1, "MẶT BẰNG TĂNG 14", engines=("tesseract_rec",))
        eligible, outcome, reason, _ = text_mod.eligible_groups([rep, other], rep)
        self.assertEqual(outcome, "resolve")
        self.assertEqual(eligible, [0])
        self.assertIn("diacritic", reason)

    def test_different_words_conflict(self):
        from core.aero.decision import text as text_mod
        rep = group(0, "MẶT BẰNG TẦNG 14", engines=("paddle_rec", "vietocr_rec"))
        other = group(1, "MẶT CẮT A-A 14", engines=("tesseract_rec",))
        eligible, outcome, reason, _ = text_mod.eligible_groups([rep, other], rep)
        self.assertEqual(outcome, "conflict")
        self.assertEqual(reason, "text_word_conflict")


class TechnicalArbiterTests(unittest.TestCase):
    def test_protected_values_must_match(self):
        sig_a = protected_signature("D12.01-300x600")
        sig_b = protected_signature("012.01-300x600")
        self.assertNotEqual(sig_a, sig_b)   # 0↔D đổi protected ⇒ conflict, không tự sửa
        self.assertEqual(protected_signature("300x600"),
                         protected_signature("300x600"))

    def test_stability_required_for_ambiguous_code(self):
        from core.aero.decision import technical
        # Khác biệt confusable I↔l NGOÀI protected value (cùng digits "1","100")
        rep = group(0, "NII 1/100", engines=("paddle_rec", "tesseract_rec"),
                    variants=("v1",))
        other = group(1, "NIl 1/100", engines=("paddle_rec", "vietocr_rec"),
                      variants=("v1",))
        self.assertEqual(protected_signature("NII 1/100"),
                         protected_signature("NIl 1/100"))
        eligible, outcome, reason, _ = technical.eligible_groups(
            [rep, other], rep, technical_require_stability=True)
        # không nhóm nào ổn định qua ≥2 variant ⇒ chưa đủ bằng chứng cho mã
        self.assertEqual(eligible, [])
        self.assertEqual(outcome, "unresolved")
        other_stable = group(1, "NIl 1/100",
                             engines=("paddle_rec", "vietocr_rec"),
                             variants=("v1", "v2"))
        eligible, outcome, reason, _ = technical.eligible_groups(
            [rep, other_stable], rep, technical_require_stability=True)
        self.assertEqual(outcome, "resolve")
        self.assertEqual(eligible, [1])


# ---------------------------------------------------------------------------
# cross-region (master prompt §9) — bằng chứng bổ trợ, không sao chép
# ---------------------------------------------------------------------------

class CrossRegionTests(unittest.TestCase):
    def test_support_for_repeated_labels(self):
        texts = {"r1": "KHUNG NHÔM", "r2": "KHUNG NHÔM", "r3": "CỬA NHÔM"}
        bboxes = {"r1": [0, 0, 100, 20], "r2": [0, 50, 100, 70],
                  "r3": [0, 100, 100, 120]}
        out = cross_region_support(texts, bboxes)
        self.assertEqual(out["r1"]["support"], 1.0)
        self.assertEqual(out["r1"]["supporting"], ("r2",))
        self.assertIsNone(out["r3"]["support"])   # fold khác ⇒ không có bằng chứng

    def test_no_text_transfer_between_regions(self):
        # r1/r2 hình học tương đương nhưng text khác ⇒ chỉ NOTE, không sửa gì
        texts = {"r1": "D12.01", "r2": "D12.02"}
        bboxes = {"r1": [0, 0, 80, 20], "r2": [0, 50, 80, 70]}
        out = cross_region_support(texts, bboxes)
        self.assertIsNone(out["r1"]["support"])
        self.assertIn("similar_geometry_different_text", out["r1"]["notes"])

    def test_height_mismatch_no_support(self):
        texts = {"r1": "3940", "r2": "3940"}
        bboxes = {"r1": [0, 0, 40, 20], "r2": [0, 50, 40, 200]}
        out = cross_region_support(texts, bboxes)
        self.assertEqual(out["r1"]["support"], 0.0)


# ---------------------------------------------------------------------------
# decide_regions — integration không engine
# ---------------------------------------------------------------------------

class DecideRegionsTests(unittest.TestCase):
    def test_single_candidate_single_engine_is_unresolved(self):
        # R4: một lượt đọc của một engine, không verified re-read ⇒ CHƯA đủ
        # bằng chứng — không auto-accept chỉ vì "có một ứng viên".
        rec = recognized([cand("rec-1", "r1", "paddle_rec", "8100")])
        out = decide_regions(rec)
        self.assertEqual(out.state, "success")
        d = out.decisions[0]
        self.assertEqual(d.state, "unresolved")
        self.assertEqual(d.reason, "insufficient_evidence_single_candidate")
        self.assertIsNone(d.selected_rec_id)
        self.assertEqual(out.unresolved[0]["reread_attempted"], False)
        self.assertIn("single_candidate_not_evidence",
                      [e.code for e in out.events])

    def test_single_group_multi_engine_accepted(self):
        # R4: ≥ min_distinct_engines engine độc lập cùng đọc một phía ⇒
        # accepted (đồng thuận engine là bằng chứng).
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "8100"),
            cand("rec-2", "r1", "tesseract_rec", "8100",
                 variant="r1/tesseract")])
        out = decide_regions(rec)
        d = out.decisions[0]
        self.assertEqual(d.state, "accepted")
        self.assertEqual(d.reason, "single_group_engine_agreement")
        self.assertEqual(d.selected_text, "8100")
        self.assertEqual(d.selected_rec_id, "rec-1")
        self.assertEqual(out.unresolved, ())

    def test_single_group_phase08_unresolved_not_accepted(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "8100"),
            cand("rec-2", "r1", "tesseract_rec", "8100",
                 variant="r1/tesseract")])
        out = decide_regions(rec, verified(("rec-1", "unresolved")))
        d = out.decisions[0]
        self.assertEqual(d.state, "unresolved")
        self.assertEqual(d.reason, "single_reading_phase08_unresolved")

    def test_verified_reread_wins(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")])
        out = decide_regions(rec, verified(("rec-2", "verified")))
        d = out.decisions[0]
        self.assertEqual(d.state, "verified")
        self.assertEqual(d.selected_rec_id, "rec-2")
        self.assertEqual(d.selected_text, "8300")

    def test_multiple_verified_conflict_not_both(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")])
        out = decide_regions(rec, verified(("rec-1", "verified"),
                                           ("rec-2", "verified")))
        d = out.decisions[0]
        self.assertEqual(d.state, "conflict")
        self.assertIsNone(d.selected_rec_id)
        self.assertEqual(d.reason, "multiple_verified_conflict")
        self.assertEqual(len(out.unresolved), 1)

    def test_numeric_conflict_resolved_by_engine_agreement(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "paddle_rec", "8300", variant="r1/upscale"),
            cand("rec-3", "r1", "tesseract_rec", "6300",
                 variant="r1/tesseract")])
        out = decide_regions(rec)
        d = out.decisions[0]
        self.assertEqual(d.state, "accepted")
        self.assertEqual(d.selected_text, "6300")
        self.assertEqual(d.classification, CLASS_NUMERIC)
        self.assertEqual(out.unresolved, ())

    def test_numeric_conflict_without_evidence_is_unresolved(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")])
        out = decide_regions(rec)
        d = out.decisions[0]
        self.assertEqual(d.state, "unresolved")
        self.assertIsNone(d.selected_rec_id)
        entry = out.unresolved[0]
        self.assertEqual(entry["region"], "r1")
        self.assertEqual([c["text"] for c in entry["candidates"]],
                         ["6300", "8300"])
        self.assertEqual(entry["reason"], "numeric_insufficient_engine_agreement")

    def test_technical_code_never_auto_corrected(self):
        # 012.01 ↔ D12.01: protected value khác nhau ⇒ conflict, không tự đổi 0→D
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "012.01-300x600"),
            cand("rec-2", "r1", "tesseract_rec", "D12.01-300x600",
                 variant="r1/tesseract")])
        out = decide_regions(rec)
        d = out.decisions[0]
        self.assertEqual(d.classification, CLASS_TECHNICAL)
        self.assertIn(d.state, ("conflict", "unresolved"))
        self.assertIsNone(d.selected_rec_id)
        texts = {c["text"] for c in out.unresolved[0]["candidates"]}
        self.assertEqual(texts, {"012.01-300x600", "D12.01-300x600"})

    def test_vietnamese_diacritic_conflict(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "MẶT BẰNG TĂNG 14"),
            cand("rec-2", "r1", "paddle_rec", "MẶT BẰNG TẦNG 14",
                 variant="r1/upscale"),
            cand("rec-3", "r1", "vietocr_rec", "MẶT BẰNG TẦNG 14",
                 variant="r1/vietocr")])
        out = decide_regions(rec)
        d = out.decisions[0]
        self.assertEqual(d.classification, CLASS_VIETNAMESE)
        self.assertEqual(d.state, "accepted")
        self.assertEqual(d.selected_text, "MẶT BẰNG TẦNG 14")

    def test_no_region_not_applicable(self):
        out = decide_regions(recognized([]))
        self.assertEqual(out.state, "not_applicable")

    def test_unreadable_region_skipped_empty_candidates_unresolved(self):
        rec = recognized([cand("rec-1", "r1", "paddle_rec", "")])
        rec["regions"][0]["status"] = "unreadable"
        rec["regions"].append({"region": "r2", "status": "recognized",
                               "consensus_id": "rec-2", "candidate_ids": (),
                               "review_required": False})
        rec["candidates"].append(cand("rec-2", "r2", "paddle_rec", "   "))
        out = decide_regions(rec)
        self.assertEqual(len(out.decisions), 1)
        self.assertEqual(out.decisions[0].state, "unresolved")
        self.assertEqual(out.decisions[0].reason, "no_nonempty_candidate")

    def test_deterministic(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")])
        a = decide_regions(rec).to_dict()
        b = decide_regions(rec).to_dict()
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_text_never_modified(self):
        texts = ["6300", "8300", "MẶT BẰNG TẦNG 14", "D12.01-300x600"]
        rec = recognized([cand(f"rec-{i}", f"r{i}", "paddle_rec", t)
                          for i, t in enumerate(texts, 1)])
        before = json.dumps(rec, sort_keys=True)
        decide_regions(rec)
        self.assertEqual(json.dumps(rec, sort_keys=True), before)

    def test_cross_region_support_feeds_context_term(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "8100"),
            cand("rec-1b", "r1", "tesseract_rec", "8100",
                 variant="r1/tesseract"),
            cand("rec-2", "r2", "paddle_rec", "8100"),
            cand("rec-2b", "r2", "tesseract_rec", "8100",
                 variant="r2/tesseract")])
        bboxes = {"r1": [0, 0, 60, 20], "r2": [0, 60, 60, 80]}
        out = decide_regions(rec, region_bboxes=bboxes)
        self.assertEqual(len(out.decisions), 2)
        for d in out.decisions:
            self.assertEqual(d.state, "accepted")
            self.assertEqual(d.groups[0].support, 1.0)
            self.assertIn("contextual_consistency",
                          d.score["used"] if d.score else {})

    def test_options_disable_cross_region(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "8100"),
            cand("rec-2", "r1", "tesseract_rec", "8100",
                 variant="r1/tesseract")])
        out = decide_regions(rec, region_bboxes={"r1": [0, 0, 60, 20]},
                             options=DecisionOptions(enable_cross_region=False))
        self.assertEqual(out.decisions[0].state, "accepted")
        self.assertNotIn("contextual_consistency",
                         out.decisions[0].score["used"])


# ---------------------------------------------------------------------------
# R1 — grouping: gom region chồng lấn + cùng text trước khi phân xử
# ---------------------------------------------------------------------------

class GroupingTests(unittest.TestCase):
    def test_overlapping_same_text_merged_into_one_decision(self):
        # 2 region detection cho CÙNG một vùng chữ vật lý (overlap 0.75,
        # cùng text) ⇒ MỘT phân xử, ứng viên của cả hai region được bảo toàn.
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r2", "tesseract_rec", "6300",
                 variant="r2/tesseract")])
        out = decide_regions(rec, region_bboxes={"r1": [0, 0, 100, 30],
                                                 "r2": [10, 5, 110, 35]})
        self.assertEqual(len(out.decisions), 1)
        d = out.decisions[0]
        self.assertEqual(d.region, "r1")   # primary = region key nhỏ nhất
        self.assertEqual({c["rec_id"] for c in d.candidates},
                         {"rec-1", "rec-2"})
        self.assertEqual(out.report["clusters"], {"r1": ["r1", "r2"]})
        notes = [n for n in d.notes if "cluster" in n]
        self.assertTrue(notes)

    def test_same_text_different_position_never_merged(self):
        # Chữ giống nhau ở VỊ TRÍ KHÁC nhau (không chồng lấn) ⇒ giữ cả hai.
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "8100"),
            cand("rec-2", "r2", "tesseract_rec", "8100",
                 variant="r2/tesseract")])
        out = decide_regions(rec, region_bboxes={"r1": [0, 0, 60, 20],
                                                 "r2": [0, 100, 60, 120]})
        self.assertEqual(len(out.decisions), 2)
        self.assertEqual(out.report["clusters"], {})

    def test_overlapping_different_text_not_merged_with_note(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r2", "tesseract_rec", "MẶT BẰNG",
                 variant="r2/tesseract")])
        out = decide_regions(rec, region_bboxes={"r1": [0, 0, 100, 30],
                                                 "r2": [10, 5, 110, 35]})
        self.assertEqual(len(out.decisions), 2)
        notes = out.report["grouping"]["notes"]
        self.assertTrue(any(n["kind"] == "overlapping_different_text"
                            for n in notes))

    def test_grouping_disabled_keeps_per_region(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r2", "tesseract_rec", "6300",
                 variant="r2/tesseract")])
        out = decide_regions(rec, region_bboxes={"r1": [0, 0, 100, 30],
                                                 "r2": [10, 5, 110, 35]},
                             options=DecisionOptions(enable_grouping=False))
        self.assertEqual(len(out.decisions), 2)


# ---------------------------------------------------------------------------
# R3 — disputed positions + reread tracking
# ---------------------------------------------------------------------------

class DisputedRereadTests(unittest.TestCase):
    def test_conflict_records_disputed_characters(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")])
        out = decide_regions(rec)
        d = out.decisions[0]
        self.assertIn(d.state, ("conflict", "unresolved"))
        self.assertTrue(d.disputed)
        disp = d.disputed[0]
        self.assertEqual(disp["text"], "8300")
        self.assertEqual(disp["vs_representative"], "6300")
        # Vị trí tranh chấp: index 0 (6↔8 — lớp confusable).
        pos = disp["char_positions"][0]
        self.assertEqual(pos[0], 0)
        self.assertEqual({pos[1], pos[2]}, {"6", "8"})
        entry = out.unresolved[0]
        self.assertEqual(entry["disputed"], [dict(disp)])

    def test_reread_attempted_false_without_reread_evidence(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")])
        out = decide_regions(rec)
        self.assertEqual(out.unresolved[0]["reread_attempted"], False)
        self.assertIn("conflict_without_reread", [e.code for e in out.events])

    def test_reread_attempted_true_with_reread_evidence(self):
        rec = recognized([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")])
        ver = verified(("rec-1", "unresolved"), ("rec-2", "unresolved"))
        ver["verifications"][1]["evidence"] = (
            {"kind": "reread_crop", "ref": "crop-1", "source": "image"},)
        out = decide_regions(rec, ver)
        self.assertEqual(out.unresolved[0]["reread_attempted"], True)
        self.assertNotIn("conflict_without_reread",
                         [e.code for e in out.events])


# ---------------------------------------------------------------------------
# R5 — recovery candidates đi qua decision engine
# ---------------------------------------------------------------------------

class RecoveryDecisionTests(unittest.TestCase):
    def test_recovery_verified_in_real_region_marks_group_verified(self):
        rec = recognized([cand("rec-1", "r1", "paddle_rec", "6300")])
        out = decide_regions(rec, recovery=[
            {"rec_id": "rec-r1", "region": "r1", "text": "6300",
             "state": "verified", "engine": "recovery_engine"}])
        d = out.decisions[0]
        self.assertEqual(d.state, "verified")
        # Recovery KHÔNG được tính là engine độc lập.
        self.assertEqual(d.groups[0].engines, frozenset({"paddle_rec"}))
        self.assertTrue(any(c["source"] == "recovery" for c in d.candidates))
        self.assertEqual(out.report["recovery"]["candidates"], 1)

    def test_recovery_only_region_gets_synthetic_decision(self):
        rec = recognized([cand("rec-1", "r1", "paddle_rec", "6300")])
        out = decide_regions(rec, recovery=[
            {"rec_id": "rec-r9", "region": None, "text": "THANH KÉO",
             "state": "verified", "engine": None}])
        by_region = {d.region: d for d in out.decisions}
        self.assertIn("recovery:rec-r9", by_region)
        d = by_region["recovery:rec-r9"]
        self.assertEqual(d.state, "verified")
        self.assertEqual(d.selected_text, "THANH KÉO")
        self.assertEqual(d.selected_rec_id, "rec-r9")
        self.assertEqual(out.report["recovery"]["synthetic_regions"], 1)

    def test_recovery_inferred_alone_is_not_enough_evidence(self):
        rec = recognized([cand("rec-1", "r1", "paddle_rec", "6300")])
        out = decide_regions(rec, recovery=[
            {"rec_id": "rec-r1", "region": None, "text": "MÃ I",
             "state": "inferred", "engine": None}])
        d = [x for x in out.decisions if x.region == "recovery:rec-r1"][0]
        self.assertEqual(d.state, "unresolved")
        self.assertEqual(d.reason, "insufficient_evidence_single_candidate")
        self.assertEqual(out.unresolved[-1]["region"], "recovery:rec-r1")

    def test_recovery_state_not_injected_as_old_verified(self):
        # state "inferred" của recovery không được ghi đè thành verified.
        rec = recognized([cand("rec-1", "r1", "paddle_rec", "6300")])
        out = decide_regions(rec, recovery=[
            {"rec_id": "rec-r1", "region": "r1", "text": "8300",
             "state": "inferred", "engine": None}])
        d = out.decisions[0]
        # 2 nhóm: "6300" (1 engine) + "8300" (recovery, không engine độc lập)
        self.assertIn(d.state, ("conflict", "unresolved"))
        self.assertIsNone(d.selected_rec_id)


# ---------------------------------------------------------------------------
# controller integration — stage DECIDED + row states
# ---------------------------------------------------------------------------

class ControllerDecisionIntegrationTests(unittest.TestCase):
    def _prepared(self):
        return {
            "regions": {"r1": {"crop": [0, 0, 100, 30], "parts": [], "box": None,
                               "clipped": False, "status": "accepted"}},
            "buffers": {}, "provenance": {"image_sha256": "sha-test",
                                          "source_size": (400, 300), "frame_id": 0},
            "report": {"state": "success", "pixels": 3000, "regions": 1},
        }

    def _run(self, candidates, verifications=None, prepared=None, **kw):
        from core.aero.controller import run_ocr
        rec = recognized(candidates)
        return run_ocr(
            "dummy.png", prepared=prepared or self._prepared(),
            recognize_fn=lambda *a, **k: rec,
            verify_fn=(lambda *a, **k: verifications) if verifications
            else (lambda *a, **k: None),
            recover_fn=lambda *a, **k: {
                "state": "success", "signals": (),
                "missing_text_report": {"region_gaps": (),
                                        "recovery_candidates": ()},
                "report": {"state": "success"}, "events": ()},
            **kw)

    def _prepared_two(self):
        p = self._prepared()
        p["regions"]["r2"] = {"crop": [10, 5, 110, 35], "parts": [],
                              "box": None, "clipped": False,
                              "status": "accepted"}
        return p

    def test_decision_stage_in_chain_and_report(self):
        res = self._run([cand("rec-1", "r1", "paddle_rec", "8100")])
        chain = [(t["from"], t["to"]) for t in res.transitions]
        self.assertIn(("RECOVERING", "DECIDED"), chain)
        self.assertIn("decision", res.report["stages"])
        self.assertIsNotNone(res.decision)
        self.assertEqual(res.rows[0]["text"], "8100")
        # R4: một lượt đọc đơn lẻ ⇒ row review_required, không phát hành final.
        self.assertEqual(res.rows[0]["state"], "review_required")

    def test_conflict_row_marked_review_required_with_evidence(self):
        res = self._run([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")])
        row = res.rows[0]
        self.assertEqual(row["state"], "review_required")
        self.assertIn("decision_unresolved", row["flags"])
        decision = row["provenance"]["decision"]
        self.assertEqual(decision["reason"],
                         "numeric_insufficient_engine_agreement")
        self.assertEqual([c["text"] for c in decision["candidates"]],
                         ["6300", "8300"])
        # R6: ứng viên mang confidence + disputed + reread_attempted.
        self.assertEqual(decision["candidates"][0]["confidence"], 0.9)
        self.assertTrue(decision["disputed"])
        self.assertEqual(res.unresolved[0]["reread_attempted"], False)
        self.assertEqual(len(res.unresolved), 1)
        self.assertEqual(res.unresolved[0]["bbox"], [0, 0, 100, 30])

    def test_accepted_row_state_observed_with_decision_flag(self):
        # R2: accepted ⇒ row "observed" (phát hành final), flag decision_accepted.
        res = self._run([
            cand("rec-1", "r1", "paddle_rec", "8100"),
            cand("rec-2", "r1", "tesseract_rec", "8100",
                 variant="r1/tesseract")])
        row = res.rows[0]
        self.assertEqual(row["state"], "observed")
        self.assertIn("decision_accepted", row["flags"])
        self.assertEqual(row["provenance"]["decision"]["state"], "accepted")
        self.assertEqual(res.unresolved, ())

    def test_verified_row_state_from_decision(self):
        res = self._run(
            [cand("rec-1", "r1", "paddle_rec", "6300"),
             cand("rec-2", "r1", "tesseract_rec", "8300",
                  variant="r1/tesseract")],
            verifications=verified(("rec-2", "verified")))
        row = res.rows[0]
        self.assertEqual(row["state"], "verified")
        self.assertIn("decision_verified", row["flags"])

    def test_cluster_member_region_suppressed_single_row(self):
        # R1: 2 region chồng lấn + cùng text ⇒ MỘT row (primary), thành viên
        # không phát hành row; thông tin member vào provenance.cluster_members.
        res = self._run([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r2", "tesseract_rec", "6300",
                 variant="r2/tesseract")], prepared=self._prepared_two())
        self.assertEqual(len(res.rows), 1)
        row = res.rows[0]
        self.assertEqual(row["region"], "r1")
        self.assertEqual(row["state"], "observed")
        members = row["provenance"]["cluster_members"]
        self.assertEqual([m["region"] for m in members], ["r2"])
        self.assertIn("region_cluster_merged", [e.code for e in res.events])

    def test_recovery_rows_via_decision(self):
        # R5: recovery verified được decision CHỌN ⇒ row verified;
        # recovery inferred đơn lẻ ⇒ review_required (không mất, không final).
        from core.aero.controller import run_ocr
        rec = recognized([cand("rec-1", "r1", "paddle_rec", "6300")])
        res = run_ocr(
            "dummy.png", prepared=self._prepared(),
            recognize_fn=lambda *a, **k: rec,
            verify_fn=lambda *a, **k: None,
            recover_fn=lambda *a, **k: {
                "state": "success", "signals": (),
                "missing_text_report": {"region_gaps": (),
                                        "recovery_candidates": [
                                            {"candidate_id": "rc-1",
                                             "region": None, "text": "THANH KÉO",
                                             "state": "verified",
                                             "engine": "recovery_engine",
                                             "signal_id": "sig-1",
                                             "method": "m", "grounding": {},
                                             "evidence": (),
                                             "confidence_note": None},
                                            {"candidate_id": "rc-2",
                                             "region": None, "text": "MÃ I",
                                             "state": "inferred",
                                             "engine": None,
                                             "signal_id": "sig-2",
                                             "method": "m", "grounding": {},
                                             "evidence": (),
                                             "confidence_note": None}]},
                "report": {"state": "success"}, "events": ()})
        by_text = {r["text"]: r for r in res.rows}
        self.assertEqual(by_text["THANH KÉO"]["state"], "verified")
        self.assertIn("decision_selected", by_text["THANH KÉO"]["flags"])
        self.assertEqual(by_text["MÃ I"]["state"], "review_required")
        self.assertIn("decision_unresolved", by_text["MÃ I"]["flags"])
        rec_report = res.report["stages"]["decision"].get("recovery")
        self.assertEqual(rec_report["candidates"], 2)
        self.assertEqual(rec_report["synthetic_regions"], 2)

    def test_verified_selection_replaces_consensus_with_alternative_preserved(self):
        res = self._run(
            [cand("rec-1", "r1", "paddle_rec", "6300"),
             cand("rec-2", "r1", "tesseract_rec", "8300",
                  variant="r1/tesseract")],
            verifications=verified(("rec-2", "verified")))
        row = res.rows[0]
        self.assertEqual(row["text"], "8300")
        self.assertEqual(row["state"], "verified")
        self.assertEqual(row["provenance"]["rec_id"], "rec-2")
        gates = [a["gate"] for a in row["alternatives"]]
        self.assertIn("decision_engine", gates)
        alt = next(a for a in row["alternatives"]
                   if a["gate"] == "decision_engine")
        self.assertEqual(alt["before"], "6300")
        self.assertEqual(alt["proposed_text"], "8300")

    def test_run_decision_false_keeps_legacy_behavior(self):
        from core.aero.controller import ControllerOptions
        res = self._run([
            cand("rec-1", "r1", "paddle_rec", "6300"),
            cand("rec-2", "r1", "tesseract_rec", "8300",
                 variant="r1/tesseract")],
            options=ControllerOptions(run_decision=False))
        chain = [(t["from"], t["to"]) for t in res.transitions]
        self.assertNotIn("DECIDED", [t["to"] for t in res.transitions])
        self.assertEqual(res.report["stages"]["decision"]["state"], "skipped")
        # Không có decision ⇒ hành vi cũ: consensus row observed
        self.assertEqual(res.rows[0]["text"], "6300")
        self.assertEqual(res.rows[0]["state"], "observed")
        self.assertEqual(res.rows[0]["provenance"].get("decision"), None)


# ---------------------------------------------------------------------------
# compat RowMapper — decision đi vào provenance.aero
# ---------------------------------------------------------------------------

class RowMapperDecisionTests(unittest.TestCase):
    def test_unresolved_decision_carried_to_aero_provenance(self):
        from core.aero.compat import RowMapper
        rows = [{
            "text": "6300", "state": "review_required", "engine": "paddle_rec",
            "confidence_raw": 0.9, "bbox": (1.0, 2.0, 3.0, 4.0),
            "agreement_group": None, "alternatives": (),
            "provenance": {"source": "recognition", "rec_id": "rec-1",
                           "decision": {"classification": "numeric",
                                        "reason": "numeric_conflict",
                                        "candidates": [{"rec_id": "rec-1",
                                                        "engine": "paddle_rec",
                                                        "text": "6300"},
                                                       {"rec_id": "rec-2",
                                                        "engine": "tesseract_rec",
                                                        "text": "8300"}]}},
            "flags": ["decision_conflict"],
        }]
        result = SimpleNamespace(rows=rows, state="success")
        mapped, dropped = RowMapper.map(result, minimum=0.0, no_marks=False)
        self.assertEqual(dropped, 0)
        aero = mapped[0]["provenance"]["aero"]
        self.assertEqual(aero["state"], "review_required")
        self.assertEqual(aero["unresolved"]["reason"], "numeric_conflict")
        self.assertEqual([c["text"] for c in aero["unresolved"]["candidates"]],
                         ["6300", "8300"])

    def test_accepted_row_has_no_unresolved_key(self):
        from core.aero.compat import RowMapper
        rows = [{"text": "8100", "state": "observed", "engine": "paddle_rec",
                 "confidence_raw": 0.9, "bbox": None, "agreement_group": None,
                 "alternatives": (),
                 "provenance": {"source": "recognition", "rec_id": "rec-1"},
                 "flags": []}]
        mapped, _ = RowMapper.map(SimpleNamespace(rows=rows, state="success"),
                                  minimum=0.0, no_marks=False)
        self.assertNotIn("unresolved", mapped[0]["provenance"]["aero"])
        self.assertNotIn("decision", mapped[0]["provenance"]["aero"])


if __name__ == "__main__":
    unittest.main()

class LeanDecisionTests(unittest.TestCase):
    def test_word_consensus_and_ambiguous_engines(self):
        from core.aero.decision.text import independent_consensus
        a = group(0, "THANH KÉO", ("a",))
        b = group(1, "THANH KẾO", ("b",))
        c = group(2, "'THANH KÉO", ("c",))
        self.assertIs(independent_consensus([a, b, c], 2), a)
        self.assertIsNone(independent_consensus([a, b], 2))
        self.assertIsNone(independent_consensus([a, b, group(2, "'THANH KÉO", ("b",))], 2))
        self.assertIsNone(independent_consensus([group(0, "6300", ("a", "b")),
                                                 group(1, "8300", ("c",))], 2))

    def test_lean_majority_only_selects_existing_text(self):
        from core.aero.decision.engine import decide_regions, DecisionOptions
        result = decide_regions(recognized([
            cand("1", "r", "a", "RAY NHM"),
            cand("2", "r", "b", "RAY NHÔM"),
            cand("3", "r", "c", "RAY NHÔM"),
        ]), None, options=DecisionOptions(lean=True))
        self.assertEqual(result.decisions[0].selected_text, "RAY NHÔM")
        self.assertEqual(result.decisions[0].state, "accepted")

    def test_search_word_support_requires_complete_reading(self):
        from core.aero.decision.text import search_label_consensus
        a = group(0, "RAY NHM DƯÓI", ("a",))
        b = group(1, "TRAY NHÔM DƯỚI", ("b",))
        c = group(2, "RAY NHÔM DƯỚI", ("c",))
        self.assertIs(search_label_consensus([a, b, c], 2), c)
        self.assertIsNone(search_label_consensus([a, b, group(2, "RAY NHÔM TRÊN", ("c",))], 2))
        self.assertIsNone(search_label_consensus([a, b, group(2, "HD100 DƯỚI", ("c",))], 2))
        self.assertIsNone(search_label_consensus([a, b, group(2, c.text, ("a",))], 2))
