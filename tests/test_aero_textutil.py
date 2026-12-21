"""Tests Phase 07 — textutil: fold nhất quán legacy + CER/WER correctness.

Yêu cầu spec Phase 07 §12: "test port từ tests legacy về normalizer nhất quán
— khắc phục D1". Đối chiếu folded_distance với core.processing.correction_rules
.distance trên mẫu ngẫu nhiên (test được phép import legacy; core/aero thì không).
"""
import random
import unittest

from core.aero.recognizers.textutil import (
    cer, edit_distance, fold, folded_distance, gt_metrics, skeleton_distance, wer,
)
from core.processing.correction_rules import distance as legacy_distance

VIET_ALPHABET = list("aăâđêôơưAĂÂĐÊÔƠƯbcdfghjklmnpqrstvwxyz"
                     "0123456789 .,-/()ạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ")


def _random_text(rng, n):
    return "".join(rng.choice(VIET_ALPHABET) for _ in range(n))


class FoldConsistencyTests(unittest.TestCase):
    """fold/folded_distance PHẢI nhất quán với correction_rules.distance (D1)."""

    def test_fold_strips_marks_and_maps_d_upper(self):
        self.assertEqual(fold("ĐườngHierarchy"), "DuongHierarchy")
        self.assertEqual(fold("HOÀNG EXT"), "HOANG EXT")
        # 'đ' thường không có phân rã chuẩn — legacy giữ nguyên ký tự, còn
        # các ký tự khác vẫn bỏ dấu: "đường" → "đuong"
        self.assertEqual(fold("đường"), "đuong")

    def test_folded_distance_matches_legacy_on_random_samples(self):
        rng = random.Random(20261218)
        for _ in range(400):
            a = _random_text(rng, rng.randint(0, 18))
            b = _random_text(rng, rng.randint(0, 18))
            self.assertEqual(folded_distance(a, b), legacy_distance(a, b),
                             f"mismatch cho {a!r} vs {b!r}")

    def test_folded_distance_legacy_cost_semantics(self):
        # ngữ nghĩa legacy: cùng skeleton khác dấu ⇒ 0.25/ký tự khác dấu (KHÁC 0)
        # "ĐƯỜNG" vs "DUONG": 3 ký tự có dấu (Đ, Ư, Ờ) ⇒ 3 × 0.25
        self.assertEqual(folded_distance("ĐƯỜNG", "DUONG"), 0.75)
        self.assertEqual(folded_distance("abc", "abd"), 1.0)
        self.assertEqual(folded_distance("abc", "abc"), 0.0)
        self.assertEqual(folded_distance("te", "té"), 0.25)
        # skeleton metric về 0 khi cùng skeleton — dùng cho agreement Phase 07
        self.assertEqual(skeleton_distance("ĐƯỜNG", "DUONG"), 0)
        self.assertEqual(skeleton_distance("TỔNG", "TONG"), 0)

    def test_skeleton_distance_zero_iff_same_skeleton(self):
        # metric agreement Phase 07: cùng skeleton ⇒ 0
        self.assertEqual(skeleton_distance("ĐƯỜNG", "DUONG"), 0)
        self.assertEqual(skeleton_distance("TỔNG", "TONG"), 0)
        self.assertEqual(skeleton_distance("kitten", "sitting"), 3)
        # fold giữ case nên khác case ⇒ khác skeleton
        self.assertEqual(skeleton_distance("Tổng", "TONG"), 3)
        self.assertEqual(fold("Tổng"), "Tong")


class EditDistanceTests(unittest.TestCase):

    def test_unit_costs(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("abc", ""), 3)
        self.assertEqual(edit_distance(["a", "b"], ["a", "c"]), 1)

    def test_cer(self):
        self.assertAlmostEqual(cer("kitten", "sitting")["value"], 3 / 7)
        self.assertIsNone(cer("abc", "")["value"])
        self.assertEqual(cer("abc", "")["reason"], "empty_reference")

    def test_wer(self):
        self.assertAlmostEqual(wer("the cat sat", "the dog sat")["value"], 1 / 3)
        self.assertAlmostEqual(wer("the cat sat", "the cat sat")["value"], 0.0)
        self.assertIsNone(wer("anything", "")["value"])
        self.assertEqual(wer("anything", "")["reason"], "empty_reference")


class GroundTruthGatingTests(unittest.TestCase):
    """CER/WER CHỈ khi GT verified — không có verified ⇒ None + reason."""

    def test_unverified_gt_returns_none(self):
        out = gt_metrics("kitten", "sitting", verified=False)
        self.assertIsNone(out["cer"])
        self.assertIsNone(out["wer"])
        self.assertEqual(out["reason"], "unverified_ground_truth")

    def test_missing_gt_returns_none(self):
        out = gt_metrics("kitten", None, verified=True)
        self.assertIsNone(out["cer"])
        self.assertEqual(out["reason"], "missing_ground_truth")

    def test_verified_gt_computes(self):
        out = gt_metrics("kitten", "sitting", verified=True)
        self.assertAlmostEqual(out["cer"], 3 / 7)
        self.assertAlmostEqual(out["wer"], 1.0)


if __name__ == "__main__":
    unittest.main()