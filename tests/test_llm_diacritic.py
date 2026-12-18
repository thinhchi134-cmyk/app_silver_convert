import tempfile
import unittest
from pathlib import Path

from PIL import Image

from core.ai.ocr_diacritic import (DiacriticFixer, check_diacritic, check_fill,
                                   crop_b64, fix_image, fold, subsequence)


class GateTests(unittest.TestCase):
    def test_fold_strips_marks(self):
        self.assertEqual(fold("đường"), "duong")
        self.assertEqual(fold("Việt"), "viet")

    def test_subsequence(self):
        self.assertTrue(subsequence("vit", "viet"))
        self.assertFalse(subsequence("viet", "vit"))

    def test_diacritic_pass_accepts_marks_only(self):
        self.assertEqual(check_diacritic("LUOI NHUA", "LƯỚI NHUA"), "")
        self.assertEqual(check_diacritic("duong", "đường"), "")

    def test_diacritic_pass_rejects_skeleton_change(self):
        self.assertNotEqual(check_diacritic("Tru", "Trời"), "")
        self.assertNotEqual(check_diacritic("duong", "dung"), "")

    def test_diacritic_pass_rejects_digit_and_word_change(self):
        self.assertNotEqual(check_diacritic("405 đ/m2", "450 đ/m2"), "")
        self.assertNotEqual(check_diacritic("cua so 1", "cửa sổ lớn"), "")

    def test_fill_pass_accepts_insertions(self):
        self.assertEqual(check_fill("vit nht", "việt nhật"), "")
        self.assertEqual(check_fill("Cửa đóng m", "Cửa đóng mở"), "")

    def test_fill_pass_rejects_deletion_reorder_and_count(self):
        self.assertNotEqual(check_fill("đóng cửa", "đo cua"), "")
        self.assertNotEqual(check_fill("nho qua", "hon qua"), "")
        self.assertNotEqual(check_fill("vit nht", "việt nam nhật"), "")
        self.assertNotEqual(check_fill("Cửa đóng m", "Cửa đóng mở cửa"), "")

    def test_fill_pass_rejects_mark_only_change(self):
        # Đổi dấu không thêm chữ là việc của lượt gán dấu, không phải lượt tìm khuyết.
        self.assertNotEqual(check_fill("Cửa sổ 4 cảnh :", "Cửa sổ 4 cánh :"), "")
        self.assertNotEqual(check_fill("WC PN LỚN", "WC PN LÓN"), "")


class StubFixer(DiacriticFixer):
    def __init__(self, readings, diacritic_items=None, inspect_items=None):
        self.vision = True
        self._readings = list(readings)
        self._diacritic = diacritic_items or {}
        self._inspect = inspect_items or set()
        self.roles = []

    def ask(self, role, data, *, image=None):
        self.roles.append(role)
        if role == "read_region":
            return {"text": self._readings.pop(0)} if self._readings else {}
        if role == "diacritics":
            return {"items": [{"id": i, "text": t} for i, t in self._diacritic.items()]}
        if role == "inspect":
            return {"items": sorted(self._inspect)}
        return {}

    def _audit(self, role, state, **info):
        pass


class PassTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.image = Path(self.tmp.name) / "crop.png"
        Image.new("RGB", (200, 100), "white").save(self.image)
        self.box = (10, 10, 100, 40)

    def tearDown(self):
        self.tmp.cleanup()

    def test_crop_b64_within_bounds(self):
        self.assertTrue(crop_b64(self.image, self.box))
        self.assertEqual(crop_b64(self.image, (500, 500, 600, 600)), "")

    def test_diacritic_pass_applies_gated_fixes(self):
        rows = [{"content": "LUOI NHUA", "provenance": {"coordinate_space": "image_pixels",
                                                        "bbox": list(self.box)}},
                {"content": "Tru", "provenance": {"coordinate_space": "image_pixels",
                                                  "bbox": list(self.box)}}]
        fixer = StubFixer([], diacritic_items={0: "LƯỚI NHUA", 1: "Trời"})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "LƯỚI NHUA")
        self.assertEqual(rows[1]["content"], "Tru")  # skeleton đổi: cổng từ chối
        self.assertEqual(stats["dau"], 1)

    def test_missing_pass_fills_only_with_vlm_agreement(self):
        rows = [{"content": "vit nht Vijaco", "provenance": {"coordinate_space": "image_pixels",
                                                             "bbox": list(self.box)}},
                {"content": "cua dong m", "provenance": {"coordinate_space": "image_pixels",
                                                         "bbox": list(self.box)}}]
        fixer = StubFixer(["việt nhật Vijaco", "Cửa đóng mở cửa sổ"], inspect_items={0, 1})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "việt nhật Vijaco")
        # VLM đọc thừa một từ: không đủ bằng chứng từng từ, giữ nguyên văn.
        self.assertEqual(rows[1]["content"], "cua dong m")
        self.assertEqual(stats["khuyet"], 1)

    def test_missing_pass_fills_words_per_word(self):
        rows = [{"content": "Vit Nht lưói sợi", "provenance": {"coordinate_space": "image_pixels",
                                                               "bbox": list(self.box)}}]
        # 'lưói'→'lưới' không phải bản nối thắm (o↔ơ): giữ nguyên; hai từ kia vá.
        fixer = StubFixer(["Việt Nhật lưới sợi"], inspect_items={0})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "Việt Nhật lưói sợi")
        self.assertEqual(stats["khuyet"], 1)

    def test_missing_pass_flags_mark_only_conflict(self):
        rows = [{"content": "TƯỜNG GẠCH ĐÁ",
                 "provenance": {"coordinate_space": "image_pixels", "bbox": list(self.box),
                                "confidence": 0.7}}]
        fixer = StubFixer(["TƯỜNG GÁCH ĐÁ"])
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "TƯỜNG GẠCH ĐÁ")
        self.assertEqual(stats.get("khuyet", 0), 0)
        self.assertEqual(stats.get("conflict", 0), 1)
        meta = rows[0]["provenance"]
        self.assertEqual(meta["llm_mark_conflict"], ["GẠCH→GÁCH"])
        self.assertTrue(meta["needs_review"])

    def test_terms_surface_veto_suppresses_noise_conflict(self):
        # CUỐN khớp nguyên văn TERMS: lá phiếu VLM đề xuất CUÓN là nhiễu, không gắn cờ.
        rows = [{"content": "LƯỚI CHÓNG MUỖI TỰ CUỐN",
                 "provenance": {"coordinate_space": "image_pixels", "bbox": list(self.box),
                                "confidence": 0.7}}]
        fixer = StubFixer(["LƯỚI CHÓNG MUỖI TỰ CUÓN"])
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "LƯỚI CHÓNG MUỖI TỰ CUỐN")
        self.assertEqual(stats.get("conflict", 0), 0)
        self.assertNotIn("llm_mark_conflict", rows[0]["provenance"])

    def test_missing_pass_flags_mark_only_residual_on_filled_line(self):
        # Dòng hỗn hợp: vá NHỰA xong thì residual LUÓI phải lên cờ, không nằm im.
        rows = [{"content": "LUÓI NHA sợi",
                 "provenance": {"coordinate_space": "image_pixels", "bbox": list(self.box)}}]
        fixer = StubFixer(["LƯỚI NHỰA sợi"], inspect_items={0})
        rows, stats = fix_image(fixer, self.image, rows)
        # Mark-only residual không bị vá (đèn an toàn: đoán dấu đè phiếu), chỉ lên cờ.
        self.assertEqual(rows[0]["content"], "LUÓI NHỰA sợi")
        self.assertEqual(stats["khuyet"], 1)
        self.assertEqual(rows[0]["provenance"]["llm_mark_conflict"], ["LUÓI→LƯỚI"])

    def test_conflict_skips_numeric_and_garbage_reads(self):
        rows = [{"content": "2460", "provenance": {"coordinate_space": "image_pixels",
                                                   "bbox": list(self.box), "confidence": 0.7}},
                {"content": "THANH NHÔM ĐỨNG", "provenance": {"coordinate_space": "image_pixels",
                                                              "bbox": list(self.box),
                                                              "confidence": 0.7}}]
        fixer = StubFixer(["240", "ĐỨC MINH THANH"])
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(stats.get("conflict", 0), 0)
        self.assertNotIn("llm_mark_conflict", rows[0]["provenance"])
        self.assertNotIn("llm_mark_conflict", rows[1]["provenance"])

    def test_conflict_flags_plausible_mark_pair(self):
        rows = [{"content": "Cửa sổ 4 cảnh :", "provenance": {"coordinate_space": "image_pixels",
                                                              "bbox": list(self.box),
                                                              "confidence": 0.7}}]
        fixer = StubFixer(["Cửa sổ 4 cánh :"])
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "Cửa sổ 4 cảnh :")
        self.assertEqual(rows[0]["provenance"]["llm_mark_conflict"], ["cảnh→cánh"])

    def test_missing_pass_rejects_conflicting_reading(self):
        rows = [{"content": "vit nht", "provenance": {"coordinate_space": "image_pixels",
                                                      "bbox": list(self.box)}}]
        fixer = StubFixer(["vit nam"], inspect_items={0})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "vit nht")
        self.assertEqual(stats.get("khuyet", 0), 0)

    def test_missing_pass_requires_bbox(self):
        rows = [{"content": "vit nht", "provenance": {}}]
        fixer = StubFixer(["việt nhật"], inspect_items={0})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "vit nht")
        self.assertEqual(stats.get("khuyet", 0), 0)
        self.assertNotIn("read_region", fixer.roles)

    def test_diacritic_pass_protects_marked_words(self):
        rows = [{"content": "LƯỚI CHÓNG MUỖI TỰ CUÓN",
                 "provenance": {"coordinate_space": "image_pixels", "bbox": list(self.box)}}]
        fixer = StubFixer([], diacritic_items={0: "LƯỚI CHỐNG MUỐI TỰ CUỐN"})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "LƯỚI CHÓNG MUỖI TỰ CUÓN")
        self.assertEqual(stats.get("dau", 0), 0)

    def test_diacritic_pass_restores_unmarked_words(self):
        rows = [{"content": "LUOI NHUA",
                 "provenance": {"coordinate_space": "image_pixels", "bbox": list(self.box)}}]
        fixer = StubFixer([], diacritic_items={0: "LƯỚI NHỰA"})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "LƯỚI NHỰA")
        self.assertEqual(stats["dau"], 1)

    def test_missing_pass_reads_duplicate_content_once(self):
        box = list(self.box)
        rows = [{"content": "vit nht", "provenance": {"coordinate_space": "image_pixels", "bbox": box}},
                {"content": "vit nht", "provenance": {"coordinate_space": "image_pixels", "bbox": box}}]
        fixer = StubFixer(["việt nhật"], inspect_items={0, 1})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "việt nhật")
        self.assertEqual(rows[1]["content"], "việt nhật")
        self.assertEqual(fixer.roles.count("read_region"), 1)

    def test_missing_pass_demotes_fill_when_engines_disagree_on_marks(self):
        rows = [{"content": "BQ LÒ XO CÓN",
                 "provenance": {"coordinate_space": "image_pixels", "bbox": list(self.box),
                                "ensemble_candidates": [{"engine": "mobile", "text": "BỘ LÒ XO CUÓN"}]}}]
        # ensemble đọc CUÓN cùng skeleton với bản vá CUỐN: phiếu zoom 2x phải xác nhận,
        # mà zoom đọc theo ensemble → giáng xuống cờ review.
        fixer = StubFixer(["BQ LÒ XO CUỐN", "BQ LÒ XO CUÓN"], inspect_items={0})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "BQ LÒ XO CÓN")
        self.assertEqual(stats.get("khuyet", 0), 0)
        self.assertEqual(rows[0]["provenance"]["llm_mark_conflict"], ["CÓN→CUỐN"])

    def test_missing_pass_accepts_fill_when_zoom_confirms(self):
        rows = [{"content": "BQ LÒ XO CÓN",
                 "provenance": {"coordinate_space": "image_pixels", "bbox": list(self.box),
                                "ensemble_candidates": [{"engine": "mobile", "text": "BỘ LÒ XO CUÓN"}]}}]
        fixer = StubFixer(["BQ LÒ XO CUỐN", "BQ LÒ XO CUỐN"], inspect_items={0})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "BQ LÒ XO CUỐN")
        self.assertEqual(stats["khuyet"], 1)
        # Zoom xác nhận nhưng ensemble mâu thuẫn: giữ chữ và vẫn gắn cờ review.
        self.assertEqual(stats.get("conflict", 0), 1)
        self.assertEqual(rows[0]["provenance"]["llm_mark_conflict"], ["CÓN→CUỐN"])
        self.assertTrue(rows[0]["provenance"]["needs_review"])

    def test_missing_pass_skips_fill_at_image_edge(self):
        # bbox sát mép trái: chữ cụt trang, nội dung ngoài mép bất khả tri → không vá.
        rows = [{"content": "0x1.5",
                 "provenance": {"coordinate_space": "image_pixels", "bbox": [0, 10, 100, 40],
                                "confidence": 0.7}}]
        fixer = StubFixer(["10x1.5"], inspect_items={0})
        rows, stats = fix_image(fixer, self.image, rows)
        self.assertEqual(rows[0]["content"], "0x1.5")
        self.assertEqual(stats.get("khuyet", 0), 0)
        self.assertNotIn("read_region", fixer.roles)


if __name__ == "__main__":
    unittest.main()