import os
import unittest
from unittest import mock

import core.ocr.ocr_router as router
from core.ocr.paddle_engine import PADDLE_RECOGNIZER

_OCR_ENV_KEYS = ("SILVER_OCR_NO_MARKS", "SILVER_OCR_ENSEMBLE", "SILVER_OCR_REGIONS", "SILVER_HYBRID_OCR")


class _FakePaddle:
    def __init__(self, device="cpu", rec_name=PADDLE_RECOGNIZER):
        self.name = rec_name


class _FakeTesseract:
    def __init__(self, path, languages="vie+eng"):
        self.name = f"tesseract/{languages}"
        self.languages = languages
        self.minimum = .85


class NoMarksWiringTests(unittest.TestCase):
    def _open(self, *args, env=None, **kwargs):
        with mock.patch.object(router, "PaddleReader", _FakePaddle), \
             mock.patch("core.ocr.tesseract_engine.TesseractReader", _FakeTesseract), \
             mock.patch.dict(os.environ, {}, clear=False):
            for key in _OCR_ENV_KEYS:
                os.environ.pop(key, None)
            for key, value in (env or {}).items():
                os.environ[key] = value
            return router.open_ocr(*args, **kwargs)

    def test_default_keeps_mobile_and_tesseract(self):
        ocr = self._open("paddle", .85, "cpu", tesseract_path="C:/tesseract.exe")
        self.assertEqual(ocr.readers[0].name, PADDLE_RECOGNIZER)
        self.assertIsNotNone(ocr.pdf_reader)
        self.assertIsNone(ocr.ensemble_readers)
        self.assertIsNone(ocr.hybrid)

    def test_no_marks_keeps_mobile_and_tesseract(self):
        ocr = self._open("paddle", .85, "cpu", tesseract_path="C:/tesseract.exe", no_marks=True)
        self.assertEqual(ocr.readers[0].name, PADDLE_RECOGNIZER)
        self.assertIsNotNone(ocr.pdf_reader)
        self.assertTrue(ocr.no_marks)
        self.assertIsNone(ocr.ensemble_readers)
        self.assertIsNone(ocr.hybrid)

    def test_no_marks_env_keeps_ensemble_and_hybrid(self):
        env = {"SILVER_OCR_NO_MARKS": "1", "SILVER_OCR_ENSEMBLE": "1",
               "SILVER_HYBRID_OCR": "1", "SILVER_OCR_REGIONS": "1"}
        with mock.patch("core.ocr.ensemble.ensemble_readers", return_value=["ensemble"]), \
                mock.patch.object(router, "find_spec", return_value=True):
            ocr = self._open("paddle", .85, "cpu", tesseract_path="C:/tesseract.exe", env=env)
        self.assertEqual(ocr.readers[0].name, PADDLE_RECOGNIZER)
        self.assertEqual(ocr.ensemble_readers, ["ensemble"])
        self.assertIsNotNone(ocr.hybrid)
        self.assertTrue(ocr.regions)  # vùng vẫn chọn được, độc lập với no_marks

    def test_no_marks_preserves_tesseract_mode(self):
        ocr = self._open("tesseract", .85, "cpu", tesseract_path="C:/tesseract.exe", no_marks=True)
        self.assertEqual(ocr.readers[0].name, "tesseract/vie+eng")
        self.assertIsNone(ocr.pdf_reader)

    def test_fold_only_after_detection(self):
        ocr = self._open("paddle", .85, no_marks=True)
        rows = [{"content": "ĐỘ DÀY 3,5 mm", "provenance": {"bbox": (1, 2, 3, 4)}}]
        self.assertEqual(ocr._export_rows(rows)[0]["content_no_marks"], "DO DAY 3,5 mm")
        self.assertEqual(rows[0]["content"], "ĐỘ DÀY 3,5 mm")
        self.assertEqual(rows[0]["provenance"]["bbox"], (1, 2, 3, 4))


if __name__ == "__main__":
    unittest.main()
