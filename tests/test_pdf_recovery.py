import unittest
from unittest.mock import Mock

from core.readers.pdf_reader import _ocr_candidate, _merge_native


class PdfRecovery(unittest.TestCase):
    def test_image_retry_and_date(self):
        engine = Mock()
        engine.pdf_page.return_value = []
        engine.pdf_image_retry.return_value = [{"content": "Biên bản nghiệm thu công trình 26/12/2013"}]
        rows, error = _ocr_candidate(engine, Mock(), 2, "hidden", [])
        self.assertIsNone(error)
        self.assertTrue(rows[0]["provenance"]["needs_review"])
        self.assertEqual(rows[0]["page_number"], 2)

    def test_fragmented_amounts(self):
        engine = Mock()
        engine.pdf_page.return_value = [{"content":"? 3"} for _ in range(12)]
        engine.pdf_image_retry.return_value = []
        rows, error = _ocr_candidate(engine, Mock(), 1, "hidden", [])
        self.assertIsNone(rows)
        self.assertIn("Fragmented",error)

    def test_keep_separate_label(self):
        import pymupdf
        with pymupdf.open() as doc:
            page = doc.new_page()
            items = [{"content": text, "provenance":{"bbox":box,"coordinate_space":"pdf_pixels_216dpi"}}
                     for text,box in [("wrong",(0,0,60,30)),("other",(150,150,300,180))]]
            result = _merge_native(page, ([((0,0,20,10),"LABEL")],5,0),items)
            self.assertEqual([x["content"] for x in result],["LABEL","other"])
