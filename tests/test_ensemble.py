import unittest

from PIL import Image

from core.ocr.ensemble import merge_line, review_ensemble


class MergeLineTests(unittest.TestCase):
    def test_tesseract_fragments_restore_accents(self):
        original = "KHÁCH SAN CAO CP DABACO"
        candidates = [("mobile", original, .94),
                      ("server", "KHACH SAN CAO CAP DABACO", .87),
                      ("tesseract", "SẠN cập", .9)]
        merged, info = merge_line(original, candidates)
        self.assertEqual(merged, "KHÁCH SẠN CAO CẤP DABACO")
        self.assertEqual(info["merge"], "accepted")

    def test_digits_and_punctuation_are_protected(self):
        original = "CỐT 123"
        candidates = [("mobile", original, .9),
                      ("server", "COT 123", .9),
                      ("tesseract", "CỐT 456", .9)]
        merged, _info = merge_line(original, candidates)
        self.assertEqual(merged, original)

    def test_single_reader_is_rejected(self):
        original = "TP ĐOÀN DABACO VIT NAM"
        merged, info = merge_line(original, [("mobile", original, .95)])
        self.assertEqual(merged, original)
        self.assertEqual(info["merge"], "no_candidates")

    def test_dictionary_fixes_word_all_engines_miss(self):
        original = "Nhà thâu"
        candidates = [("mobile", original, .9),
                      ("server", "Nha tha", .8),
                      ("tesseract", "Nhà thâu", .9)]
        merged, info = merge_line(original, candidates)
        self.assertEqual(merged, "Nhà thầu")
        self.assertIn("dictionary", info["support"])

    def test_original_loses_preference_when_skeleton_diverges(self):
        original = "TP ĐON DABACO VIT NAM"
        candidates = [("mobile", "TP ĐOÀN DABACO VIT NAM", .95),
                      ("server", "TAP DOAN DABACO VIET NAM", .94),
                      ("tesseract", "TẬP VIỆT", .83)]
        merged, info = merge_line(original, candidates)
        self.assertEqual(merged, "TẬP ĐOÀN DABACO VIỆT NAM")
        self.assertEqual(info["merge"], "accepted")

    def test_trailing_bleed_word_is_aligned_by_prefix(self):
        original = "KHÁCH SAN CAO CP DABACO"
        candidates = [("mobile", original + " CÓNG", .93),
                      ("server", "KHACH SAN CAO CAP DABACO CONG", .87)]
        _merged, info = merge_line(original, candidates)
        self.assertNotEqual(info["merge"], "rejected_shape")

    def test_middle_insertion_candidate_is_rejected(self):
        original = "CÔNG TY CỔ PHẦN"
        candidates = [("mobile", "THÊM CÔNG TY CỔ PHẦN", .9),
                      ("server", "CONG TY CO PHAN", .85)]
        _merged, info = merge_line(original, candidates)
        self.assertEqual(info["merge"], "rejected_shape")

    def test_uncorroborated_tesseract_fragment_cannot_override(self):
        # Fragment "vấn" chỉ thắng ô có engine khác corroboration ("VN" <- server
        # đọc VAN); ô "VÀ" kế bên không được corroboration thì giữ nguyên văn,
        # tránh hiện tượng "VẤN VẤN" trên biển hiệu thật.
        original = "CÔNG TY C PHÁN TU VN VÀ THI CNG"
        candidates = [("mobile", original, .93),
                      ("server", "CONG TY CO PHAN TU VAN VA THI CONG", .87),
                      ("tesseract", "vấn vấn", .9)]
        merged, info = merge_line(original, candidates)
        # Fragment thắng đúng ô "VN" (corroborated), "VÀ" giữ nguyên; từ điển vá
        # dấu cùng skeleton PHÁN->PHẦN, TU->TƯ (hành vi từ điển đã kiểm chứng).
        self.assertEqual(merged, "CÔNG TY C PHẦN TƯ VẤN VÀ THI CNG")
        self.assertEqual(info["merge"], "accepted")

    def test_dictionary_cannot_override_engine_voted_words(self):
        # "có" thắng phiếu Tesseract; từ điển không được đổi thành "cổ"
        # (regression batch 30 ảnh, 17/12/2026).
        original = "Cửa đi có khóa 1 cánh :"
        candidates = [("mobile", "Ca đi có khóa 1 cánh :", .96),
                      ("server", "Cùa di có khóa 1 cánh", .9),
                      ("tesseract", "Cửa đi có khóa 1 cánh :", .93)]
        merged, _info = merge_line(original, candidates)
        self.assertEqual(merged, original)

    def test_dictionary_tu_patches_only_unmarked_raw(self):
        # TƯ trùng skeleton với từ/tự phổ biến: chỉ vá khi từ gốc không dấu.
        from core.ocr.ensemble import _dictionary_fix
        self.assertEqual(_dictionary_fix("TU"), "TƯ")
        self.assertEqual(_dictionary_fix("TỪ"), "TỪ")
        self.assertEqual(_dictionary_fix("TỰ CUÓN"), "TỰ CUÓN")

    def test_single_engine_skeleton_cannot_outrank_original(self):
        # Server đọc một mình "Cura" cho "Cửa": skeleton một engine không được
        # đẩy nguyên văn xuống cuối (regression "Cura sổ 1 cánh", batch 30 ảnh).
        original = "Cửa sổ 1 cánh"
        candidates = [("mobile", "Ca s 1 cánh", .97),
                      ("server", "Cura so 1 cánh", .84)]
        merged, _info = merge_line(original, candidates)
        self.assertEqual(merged, original)

    def test_dictionary_still_fixes_base_won_word(self):
        # Fix tốt cần giữ (candidates thật từ batch 30 ảnh): LUÓI thắng phiếu
        # nguyên văn -> từ điển vá LƯỚI; NHUA do 2 engine cross-engine thắng.
        original = "LUÓI NHA"
        candidates = [("mobile", "LUÓI NHUA", .93),
                      ("server", "LUOI NHUA", .87),
                      ("tesseract", "'LƯỚI NHỰA.", .85)]
        merged, info = merge_line(original, candidates)
        self.assertEqual(merged, "LƯỚI NHUA")
        self.assertIn("dictionary", info["support"])


class ReviewEnsembleTests(unittest.TestCase):
    def test_accepts_merged_region_and_flags_small_one(self):
        image = Image.new("RGB", (400, 400), "white")
        rows = [
            {"content": "KHÁCH SAN CAO CP DABACO",
             "provenance": {"stage": "ocr", "bbox": (10, 10, 310, 50), "model": "mobile"}},
            {"content": "tiny",
             "provenance": {"stage": "ocr", "bbox": (10, 100, 60, 112), "model": "mobile"}},
        ]
        readers = [
            ("mobile", lambda crop: [("KHÁCH SAN CAO CP DABACO", .94)]),
            ("server", lambda crop: [("KHACH SAN CAO CAP DABACO", .87)]),
            ("tesseract", lambda crop: [("SẠN cập", .9)]),
        ]
        rows = review_ensemble(image, rows, readers)
        self.assertEqual(rows[0]["content"], "KHÁCH SẠN CAO CẤP DABACO")
        self.assertEqual(rows[0]["provenance"]["ensemble_before"], "KHÁCH SAN CAO CP DABACO")
        self.assertEqual(rows[0]["provenance"]["model"], "mobile+ensemble")
        self.assertTrue(rows[1]["provenance"]["needs_review"])
        self.assertEqual(rows[1]["provenance"]["small_text_retry"]["height_px"], 12)
        self.assertEqual(rows[1]["content"], "tiny")
        self.assertNotIn("small_text_retry", rows[0]["provenance"])


if __name__ == "__main__":
    unittest.main()
