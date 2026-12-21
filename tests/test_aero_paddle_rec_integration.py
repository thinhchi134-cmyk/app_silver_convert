"""Integration tests Phase 07 — PaddleRecAdapter với Paddle THẬT.

Skip tự động nếu: không import được paddle/paddleocr, hoặc checkpoint
latin_PP-OCRv5_mobile_rec chưa cache (test này KHÔNG được download model).
Chạy thật trên .venv-gpu: ~10-20s (CPU init ~8s probe 18/12/2026 + predict).

Phân biệt rõ: file này = REAL inference; các file test_aero_recognition/
rec_adapters/rec_stage/textutil = MOCK/contract.

Chạy: .venv-gpu/Scripts/python.exe -m unittest tests.test_aero_paddle_rec_integration
"""
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.aero.recognizers.rec_adapters import RecInput, UnsupportedRecInputError
from core.aero.recognizers.recognition import RecognitionOptions
from core.aero.recognizers.rec_stage import recognize_regions

try:
    from core.aero.recognizers.rec_paddle import PaddleRecAdapter, PaddleRecConfig, _cache_root
    _PADDLE_OK = True
    _IMPORT_ERR = None
except Exception as exc:  # noqa: BLE001
    _PADDLE_OK = False
    _IMPORT_ERR = exc

_CHECKPOINT = (_cache_root() / "official_models" / "latin_PP-OCRv5_mobile_rec"
               if _PADDLE_OK else None)


def _line_image(text="ACONS 2026", w=480, h=64):
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=32)
    d.text((12, 12), text, fill="black", font=font)
    return np.asarray(img)


@unittest.skipUnless(_PADDLE_OK and _CHECKPOINT and _CHECKPOINT.is_dir(),
                     f"paddle/checkpoint không sẵn sàng: {_IMPORT_ERR or _CHECKPOINT}")
class PaddleRecAdapterRealTests(unittest.TestCase):
    """REAL inference — phân biệt rõ với mock ở các file test khác."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = PaddleRecAdapter(PaddleRecConfig(device="cpu"))
        cls.card = cls.adapter.initialize()

    @classmethod
    def tearDownClass(cls):
        cls.adapter.close()

    def test_model_card_fields(self):
        self.assertEqual(self.card.engine, "paddle_rec")
        self.assertEqual(self.card.model_name, "latin_PP-OCRv5_mobile_rec")
        self.assertEqual(self.card.framework, "paddleocr")
        self.assertIsNotNone(self.card.checkpoint_sha256)
        self.assertTrue(self.card.score_available)
        self.assertFalse(self.card.calibrated)      # chưa có calibration data

    def test_available_without_init_state(self):
        probe = PaddleRecAdapter(PaddleRecConfig(device="cpu")).available()
        self.assertTrue(probe["available"], probe)

    def test_single_recognition_schema(self):
        array = _line_image()
        raw = self.adapter.recognize(
            RecInput(key="line-1", array=np.ascontiguousarray(array)))
        self.assertEqual(raw.key, "line-1")
        self.assertIsInstance(raw.text, str)
        self.assertTrue(raw.text.strip(), "ảnh chữ rõ phải đọc ra text không rỗng")
        self.assertIsNotNone(raw.confidence)
        self.assertTrue(0.0 <= raw.confidence <= 1.0)
        self.assertEqual(raw.input_size, (array.shape[1], array.shape[0]))

    def test_batch_order_preserved(self):
        first = _line_image("ACONS 2026")
        second = _line_image("1234567890")
        results = self.adapter.recognize_batch([
            RecInput(key="a", array=np.ascontiguousarray(first)),
            RecInput(key="b", array=np.ascontiguousarray(second))])
        self.assertEqual([r.key for r in results], ["a", "b"])

    def test_pil_input_rejected_by_contract(self):
        # paddlex SILENTLY ignore PIL (probe) — contract refuse ngay từ đầu
        with self.assertRaises(UnsupportedRecInputError):
            RecInput(key="pil", array=Image.new("RGB", (8, 8)))

    def test_close_idempotent(self):
        adapter = PaddleRecAdapter(PaddleRecConfig(device="cpu"))
        adapter.close()
        adapter.close()


@unittest.skipUnless(_PADDLE_OK and _CHECKPOINT and _CHECKPOINT.is_dir(),
                     f"paddle/checkpoint không sẵn sàng: {_IMPORT_ERR or _CHECKPOINT}")
class PaddleRecStageRealTests(unittest.TestCase):
    """Stage thật (1 region, 1 ảnh tổng hợp) qua PreprocessingResult thật."""

    def test_stage_end_to_end_with_real_engine(self):
        from core.aero.imaging.preprocessing import (
            PreprocessingExecutionReport,
            PreprocessingResult,
            PreprocessingVariant,
        )
        array = np.ascontiguousarray(_line_image(" Ket Cau "))
        v = PreprocessingVariant("original:x/original", "original:x", "original",
                                 {}, array.shape[1::-1], "sha-x", [], [], None)
        pre = PreprocessingResult(
            provenance={"image_sha256": "b" * 64, "frame_id": 0},
            regions={}, variants=[v], decisions=[],
            report=PreprocessingExecutionReport("success", "verified", 1, 0, 0, ()),
            buffers={"original:x/original": array})
        adapter = PaddleRecAdapter(PaddleRecConfig(device="cpu"))
        result = recognize_regions(
            pre, RecognitionOptions(policy="primary_only", primary_engine="paddle_rec",
                                    fallback_engines=()),
            adapters={"paddle_rec": adapter})
        self.assertEqual(result.state, "success")
        self.assertEqual(len(result.candidates), 1)
        c = result.candidates[0]
        self.assertIsNone(c.confidence_calibrated)
        # Probe 18/12/2026: latin_PP-OCRv5_mobile_rec có thể trả text VIẾT HOA
        # ("KET CAU" cho input " Ket Cau ") — stage giữ NGUYÊN VĂN output engine.
        self.assertIn("ket cau", c.text.lower())
        self.assertEqual(c.model_card_version["engine"], "paddle_rec")
        self.assertEqual(result.regions[0].status, "recognized")
        self.assertEqual(result.report.engines[0]["model_name"],
                         "latin_PP-OCRv5_mobile_rec")
        adapter.close()


if __name__ == "__main__":
    unittest.main()