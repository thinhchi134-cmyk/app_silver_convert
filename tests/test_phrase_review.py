import unittest
from core.processing.text_correction import _context_repair


class PhraseReviewTests(unittest.TestCase):
    def test_other_projects(self):
        for text, correct in [
            ("Bản vẽ kt cấu", "Bản vẽ kết cấu"),
            ("Hệ thng thông gió", "Hệ thống thông gió"),
            ("Bảo tr định kỳ", "Bảo trì định kỳ"),
        ]:
            self.assertEqual(_context_repair(text, "ocr"), correct)
            self.assertEqual(_context_repair(correct, "ocr"), correct)

    def test_preserve(self):
        for text in ["Hồ sơ D12.01-300×600", "Cửa số 5", "Giá 480.000 đ/m2",
                     "Mã KT-01", "Bản vẽ kt cấu-12", "Sơn Hà", "Địa chỉ abc@example.com"]:
            self.assertEqual(_context_repair(text, "ocr"), text)
        self.assertEqual(_context_repair("Hệ thng", "pdf_text"), "Hệ thng")
