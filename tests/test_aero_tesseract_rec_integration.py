"""Integration tests Phase 07 — TesseractRecAdapter với Tesseract THẬT.

Skip tự động nếu không tìm thấy binary hoặc thiếu traineddata (vie/eng).
REAL inference; mock tests nằm ở tests/test_aero_rec_stage.py.

Chạy: python -m unittest tests.test_aero_tesseract_rec_integration
"""
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.aero.recognizers.rec_adapters import RecInput
from core.aero.recognizers.rec_tesseract import TesseractRecAdapter, TesseractRecConfig, find_tesseract


def _line_image(text="ACONS 2026", w=480, h=64):
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=32)
    d.text((12, 12), text, fill="black", font=font)
    return np.ascontiguousarray(np.asarray(img))


@unittest.skipUnless(find_tesseract() is not None, "không có tesseract binary")
class TesseractRecAdapterRealTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.adapter = TesseractRecAdapter(TesseractRecConfig())
        probe = cls.adapter.available()
        if not probe["available"]:
            raise unittest.SkipTest(f"tesseract không khả dụng: {probe['reason']}")
        cls.card = cls.adapter.initialize()

    @classmethod
    def tearDownClass(cls):
        cls.adapter.close()

    def test_model_card(self):
        self.assertEqual(self.card.engine, "tesseract_rec")
        self.assertIn("vie", self.card.languages)
        self.assertIsNone(self.card.checkpoint_sha256)  # traineddata không hash
        self.assertFalse(self.card.calibrated)

    def test_single_recognition(self):
        raw = self.adapter.recognize(RecInput(key="line-1", array=_line_image()))
        self.assertIsInstance(raw.text, str)
        self.assertIn("ACONS", raw.text.upper())
        self.assertIsNotNone(raw.confidence)
        self.assertTrue(0.0 <= raw.confidence <= 1.0)

    def test_raw_text_preserved(self):
        # minimum=0.0 mặc định: không lọc im lặng (khác legacy 0.65)
        raw = self.adapter.recognize(RecInput(key="k", array=_line_image("1234567890")))
        self.assertIsInstance(raw.text, str)

    def test_close_idempotent(self):
        adapter = TesseractRecAdapter()
        adapter.close()
        adapter.close()


if __name__ == "__main__":
    unittest.main()