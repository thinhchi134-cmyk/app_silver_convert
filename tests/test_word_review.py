import unittest
from core.ocr.ocr_router import Reading
from core.ocr.word_review import merge, reading_order


def vote(text):
    return Reading(text, .96, (0, 0, 200, 32))


class WordReview(unittest.TestCase):
    def test_address_preserves_codes(self):
        self.assertEqual(merge("Khu Vit 12", [vote("Khu Việt 12")]*2), "Khu Việt 12")
        self.assertEqual(merge("Khu Vit 12", [vote("Khu Việt 13")]*3), "Khu Vit 12")
        self.assertEqual(merge("Vit-12", [vote("Việt-12")]*3), "Vit-12")

    def test_no_single_vote_or_conflict(self):
        source = "Khu Vit"
        self.assertEqual(merge(source, [vote("Khu Việt")]), source)
        self.assertEqual(merge(source, [vote("Khu Việt")]*2+[vote(source)]), source)
        self.assertEqual(merge("TP", [vote("TẬP")]*3), "TP")

    def test_separate_rows_and_different_heights(self):
        def row(box):
            return {"content": "Test", "provenance": {"bbox": box}}
        left = row((10, 20, 90, 58))
        right = row((100, 5, 160, 60))
        next_line = row((0, 65, 105, 90))
        self.assertEqual(reading_order([right,left,next_line]), [left,right,next_line])

    def test_same_page_evidence(self):
        self.assertEqual(merge("Ca s 2", [vote("Cửa số 2")]*3, [("Cửa","sổ")]*2), "Cửa sổ 2")
