"""Tests Phase 07 — recognition contracts: cache key, budget, options, calibration."""
import json
import unittest

from core.aero.recognizers.recognition import (
    POLICY_ADAPTIVE,
    POLICY_BOUNDED_COMPARE,
    POLICY_PRIMARY_ONLY,
    RANKING_FORMULA,
    RECOGNITION_BUDGET_ENFORCEMENT,
    RawRecText,
    RecCandidate,
    RecModelCard,
    RecognitionBudget,
    RecognitionOptions,
    collect_calibration_pairs,
    rec_cache_key,
)


def _card(**over):
    base = dict(engine="paddle_rec", model_name="latin_PP-OCRv5_mobile_rec",
                framework="paddleocr", checkpoint_sha256="s" * 64)
    base.update(over)
    return RecModelCard(**base)


def _candidate(**over):
    base = dict(rec_id="r1", region="original:a", engine="paddle_rec",
                model_card_version=_card().to_dict(), text="ĐƯỜNG",
                confidence_raw=0.9, confidence_calibrated=None,
                alignment={"vs_best": None, "method": "edit_distance_folded"},
                agreement_group=None, variant_ref="original:a/original",
                language_hint=None)
    base.update(over)
    return RecCandidate(**base)


class CacheKeyTests(unittest.TestCase):
    """rec_cache_key đủ 6 chiều danh tính — khác một chiều ⇒ khác khóa."""

    BASE = dict(image_sha256="a" * 64, frame_id=0, content_identity="rec-v1:x",
                engine_key="e" * 32, config_hash="c" * 32, device="cpu")

    def test_same_inputs_same_key(self):
        self.assertEqual(rec_cache_key(**self.BASE), rec_cache_key(**self.BASE))

    def test_every_dimension_changes_key(self):
        base = rec_cache_key(**self.BASE)
        variants = {
            "image_sha256": "b" * 64,
            "frame_id": 1,
            "content_identity": "rec-v1:y",
            "engine_key": "f" * 32,
            "config_hash": "d" * 32,
            "device": "gpu:0",
        }
        for field, value in variants.items():
            changed = dict(self.BASE, **{field: value})
            self.assertNotEqual(base, rec_cache_key(**changed),
                                f"đổi {field} phải đổi khóa")


class BudgetTests(unittest.TestCase):

    def test_enforcement_classification(self):
        self.assertEqual(RECOGNITION_BUDGET_ENFORCEMENT["max_regions"], "hard")
        self.assertEqual(RECOGNITION_BUDGET_ENFORCEMENT["max_inference_calls"], "hard")
        self.assertEqual(RECOGNITION_BUDGET_ENFORCEMENT["max_engine_calls_per_region"], "hard")
        self.assertEqual(
            RECOGNITION_BUDGET_ENFORCEMENT["inference_time_budget_seconds"], "advisory")

    def test_to_dict_includes_enforcement(self):
        d = RecognitionBudget(max_regions=3).to_dict()
        self.assertEqual(d["max_regions"], 3)
        self.assertIn("enforcement", d)


class OptionsTests(unittest.TestCase):

    def test_defaults_are_conservative(self):
        o = RecognitionOptions()
        self.assertEqual(o.policy, POLICY_PRIMARY_ONLY)
        self.assertIsNone(o.retry_below_confidence)   # không bịa threshold
        self.assertEqual(o.agreement_threshold, 0.0)  # skeleton khớp tuyệt đối

    def test_invalid_policy_rejected(self):
        with self.assertRaises(ValueError):
            RecognitionOptions(policy="everything_at_once")

    def test_invalid_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            RecognitionOptions(retry_below_confidence=1.5)
        with self.assertRaises(ValueError):
            RecognitionOptions(variant_retry_limit=-1)

    def test_all_benchmark_policies_valid(self):
        for p in (POLICY_PRIMARY_ONLY, POLICY_ADAPTIVE, POLICY_BOUNDED_COMPARE):
            self.assertEqual(RecognitionOptions(policy=p).policy, p)

    def test_ranking_formula_is_neutral(self):
        self.assertIn("confidence_raw KHÔNG dùng", RANKING_FORMULA)


class CandidateContractTests(unittest.TestCase):

    def test_calibrated_always_none_and_json_safe(self):
        c = _candidate()
        self.assertIsNone(c.confidence_calibrated)
        payload = json.loads(json.dumps(c.to_dict(), allow_nan=False))
        self.assertIsNone(payload["confidence_calibrated"])
        self.assertEqual(payload["text"], "ĐƯỜNG")   # raw text nguyên văn

    def test_model_card_not_calibrated(self):
        self.assertFalse(_card().calibrated)
        self.assertIsNotNone(_card().identity_key())
        self.assertNotEqual(_card(model_name="PP-OCRv5_server_rec").identity_key(),
                            _card().identity_key())


class CalibrationCollectionTests(unittest.TestCase):

    def test_missing_gt(self):
        out = collect_calibration_pairs([_candidate()], None, verified=True)
        self.assertEqual(out["pairs"], [])
        self.assertEqual(out["reason"], "missing_ground_truth")

    def test_unverified_gt_blocked(self):
        out = collect_calibration_pairs([_candidate()], "ĐƯỜNG", verified=False)
        self.assertEqual(out["pairs"], [])
        self.assertEqual(out["reason"], "unverified_ground_truth")
        self.assertTrue(out["provisional"])

    def test_verified_gt_provisional_pairs(self):
        out = collect_calibration_pairs(
            [_candidate(text="ĐƯỜNG", confidence_raw=0.9),
             _candidate(text="SAI", confidence_raw=0.1)],
            "ĐƯỜNG", verified=True)
        self.assertEqual(len(out["pairs"]), 2)
        self.assertTrue(out["provisional"])
        self.assertTrue(out["pairs"][0]["correct"])
        self.assertFalse(out["pairs"][1]["correct"])


class RawRecTextTests(unittest.TestCase):

    def test_payload_fields(self):
        r = RawRecText(text="x", confidence=None, input_size=(4, 2), seconds=0.1)
        self.assertEqual(r.warnings, ())
        self.assertIsNone(r.confidence)


if __name__ == "__main__":
    unittest.main()