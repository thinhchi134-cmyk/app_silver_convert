"""Integration tests Phase 03 — PaddlePPDetAdapter + detect stage với Paddle THẬT.

Skip tự động nếu: không import được paddle/paddleocr, hoặc checkpoint
PP-OCRv5_server_det chưa cache (test này KHÔNG được download model).
Chạy thật trên .venv-gpu: ~5-10s (CPU init ~1s + predict).

Phân biệt rõ: file này = REAL inference; các file test_aero_detection/
detectors/detect_stage/residual = MOCK.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.aero.regions.detection import (
    RAW_ACCESS_ENGINE_FILTERED,
    DetectionBudget,
    DetectorConfig,
)
from core.aero.regions.detectors import DetectorInitError, DetectorInput
from core.aero.recognizers.inference_cache import InferenceCache

try:
    from core.aero.regions.det_paddle_ppocr import PaddlePPDetAdapter, SCORE_SEMANTICS, _cache_root
    _PADDLE_OK = True
    _IMPORT_ERR = None
except Exception as exc:  # noqa: BLE001
    _PADDLE_OK = False
    _IMPORT_ERR = exc

_CHECKPOINT = _cache_root() / "official_models" / "PP-OCRv5_server_det" if _PADDLE_OK else None


def _text_image(w=800, h=600, scale=1.0):
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=max(8, int(28 * scale)))
    y = int(h * 0.12)
    for line in ("ACONS Ket Cau 2026", "Moc cot 500x500 BTA", "1234567890"):
        d.text((int(w * 0.08), y), line, fill="black", font=font)
        y += int(h * 0.2)
    return img


@unittest.skipUnless(_PADDLE_OK and _CHECKPOINT and _CHECKPOINT.is_dir(),
                     f"paddle/checkpoint không sẵn sàng: {_IMPORT_ERR or _CHECKPOINT}")
class PaddleAdapterRealTests(unittest.TestCase):
    """REAL inference — phân biệt rõ với mock ở các file test khác."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = PaddlePPDetAdapter(DetectorConfig(device="cpu"))
        cls.adapter.initialize()

    @classmethod
    def tearDownClass(cls):
        cls.adapter.close()

    def test_identity_reports_real_framework(self):
        ident = self.adapter.identity
        self.assertEqual(ident.detector, "paddle_ppocr_det")
        self.assertEqual(ident.model_name, "PP-OCRv5_server_det")
        self.assertEqual(ident.raw_access, RAW_ACCESS_ENGINE_FILTERED)
        self.assertTrue(ident.score_available)
        # framework_version lấy từ paddleocr thật, không hardcode
        self.assertIsNotNone(ident.framework_version)

    def test_detect_synthetic_text_real(self):
        arr = np.array(_text_image())
        r = self.adapter.detect(DetectorInput(key="t", array=arr))
        self.assertGreaterEqual(len(r.polygons), 2, "engine thật phải thấy chữ tổng hợp")
        self.assertEqual(len(r.scores), len(r.polygons))
        w, h = r.input_size
        self.assertEqual((w, h), (800, 600))
        for poly, score in zip(r.polygons, r.scores):
            self.assertIsNotNone(score)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)
            for x, y in poly:
                self.assertGreaterEqual(x, -1.0)
                self.assertGreaterEqual(y, -1.0)
                self.assertLessEqual(x, w + 1.0)
                self.assertLessEqual(y, h + 1.0)

    def test_blank_image_no_error(self):
        r = self.adapter.detect(DetectorInput(
            key="blank", array=np.full((200, 200, 3), 255, np.uint8)))
        self.assertEqual(len(r.polygons), 0)
        self.assertEqual(len(r.scores), 0)

    def test_checkpoint_guard_no_download(self):
        ad = PaddlePPDetAdapter(DetectorConfig(model_name="AERO_FAKE_det_khong_ton_tai",
                                               device="cpu"))
        with self.assertRaises(DetectorInitError) as ctx:
            ad.initialize()
        self.assertEqual(ctx.exception.code, "checkpoint_not_cached")
        ad.close()


@unittest.skipUnless(_PADDLE_OK and _CHECKPOINT and _CHECKPOINT.is_dir(),
                     "paddle/checkpoint không sẵn sàng")
class PaddleStageRealTests(unittest.TestCase):
    """REAL engine qua detect stage — geometry + report + JSON."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.img_path = Path(self.tmp.name) / "text.png"
        _text_image(640, 480).save(self.img_path)
        self.adapter = PaddlePPDetAdapter(DetectorConfig(device="cpu"))

    def tearDown(self):
        self.adapter.close()

    def test_stage_real_success(self):
        from core.aero.regions.detect_stage import run_detection
        from core.aero.types import AeroConfig

        config = AeroConfig(tile_size=480, tile_overlap=96, context_enabled=False)
        res = run_detection(str(self.img_path), config=config,
                            detector_config=DetectorConfig(device="cpu"),
                            adapter=self.adapter, cache=InferenceCache(),
                            score_semantics=SCORE_SEMANTICS)
        self.assertEqual(res.state, "success", [e.message for e in res.events])
        r = res.report
        self.assertEqual(r.processed_tiles, r.planned_tiles)
        self.assertGreaterEqual(r.accepted_candidates, 3)
        self.assertIsNotNone(r.score_stats)
        self.assertEqual(r.device, "cpu")
        self.assertIsNone(r.gpu_memory_mb)     # CPU: không có GPU memory
        self.assertEqual(r.detector["model_name"], "PP-OCRv5_server_det")
        for c in res.candidates:
            self.assertEqual(c.score_semantics, SCORE_SEMANTICS)
            b = c.source_bbox
            self.assertLessEqual(b[2], 641.0)
            self.assertLessEqual(b[3], 481.0)
        json.loads(res.to_json())

    def test_stage_real_budget_partial(self):
        from core.aero.regions.detect_stage import run_detection
        from core.aero.types import AeroConfig

        config = AeroConfig(tile_size=480, tile_overlap=96, context_enabled=False)
        res = run_detection(str(self.img_path), config=config,
                            detector_config=DetectorConfig(device="cpu"),
                            adapter=self.adapter, cache=InferenceCache(),
                            budget=DetectionBudget(max_tiles_per_image=1))
        self.assertEqual(res.state, "partial")
        self.assertEqual(res.report.processed_tiles, 1)
        self.assertEqual(res.report.budget_status, "exhausted")


if __name__ == "__main__":
    unittest.main()