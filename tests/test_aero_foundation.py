"""Unit tests cho nền tảng AERO Phase 01: types/contracts, geometry, budgets,
evidence, metrics.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
Không cần OCR engine; metric test dùng ảnh tổng hợp numpy.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero.budgets import BudgetLedger  # noqa: E402
from core.aero.evidence import EvidenceRef, EvidenceStore  # noqa: E402
from core.aero.imaging.geometry import (  # noqa: E402
    CoordinateMapper,
    aspect_preserving_resize,
    normalized_size,
)
from core.aero.imaging.metrics import (  # noqa: E402
    GRAD_STRONG,
    METHOD_VERSIONS,
    brightness_stats,
    contrast_stats,
    gradient_stats,
    laplacian_variance,
    noise_estimate,
    region_grid,
    summarize_region_values,
    to_luminance,
)
from core.aero.types import (  # noqa: E402
    AeroConfig,
    AeroEvent,
    COORDINATE_CONVENTION,
    EventLevel,
    ImageProfile,
    ProcessingState,
    jsonable,
    sha256_file,
)


def stripes(w: int, h: int, period: int = 6) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w]
    return (((x // period) + (y // period)) % 2 * 255).astype(np.uint8)


class ConfigContractTests(unittest.TestCase):
    def test_defaults_are_safe(self):
        cfg = AeroConfig()
        self.assertFalse(cfg.enabled)
        self.assertFalse(cfg.persist_content)
        self.assertFalse(cfg.siglip_enabled)
        self.assertTrue(cfg.include_text_presence_hints)
        self.assertEqual(cfg.analysis_max_side, 1600)
        self.assertEqual(cfg.max_regions, 16)

    def test_config_roundtrip(self):
        cfg = AeroConfig(analysis_max_side=800, max_regions=4)
        self.assertEqual(AeroConfig.from_dict(cfg.to_dict()), cfg)

    def test_config_ignores_unknown_keys(self):
        cfg = AeroConfig.from_dict({"enabled": True, "khong_biet": 1})
        self.assertTrue(cfg.enabled)

    def test_profile_json_roundtrip(self):
        profile = ImageProfile(
            profile_version="test", state=ProcessingState.SUCCESS,
            events=(AeroEvent("s", EventLevel.WARNING, "c", "m", {"a": 1}),),
        )
        data = json.loads(profile.to_json())
        self.assertEqual(data["state"], "success")
        self.assertEqual(data["events"][0]["level"], "warning")
        self.assertEqual(data["coordinate_convention"], jsonable(COORDINATE_CONVENTION))

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x.bin"
            p.write_bytes(b"abc")
            self.assertEqual(
                sha256_file(p),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


class GeometryTests(unittest.TestCase):
    def test_normalized_size_swap(self):
        self.assertEqual(normalized_size(4, 6, 1), (4, 6))
        for o in (5, 6, 7, 8):
            self.assertEqual(normalized_size(4, 6, o), (6, 4), f"orientation {o}")

    def test_explicit_point_mappings(self):
        # source 4x6; expected theo bảng EXIF chuẩn
        cases = {
            1: ((1, 2), (1, 2)),
            2: ((1, 2), (2, 2)),          # w-1-x
            3: ((1, 2), (2, 3)),
            4: ((1, 2), (1, 3)),
            5: ((1, 2), (2, 1)),          # transpose
            6: ((1, 2), (3, 1)),          # h-1-y, x
            7: ((1, 2), (3, 2)),
            8: ((1, 2), (2, 2)),          # y, w-1-x
        }
        for o, (pt, expected) in cases.items():
            m = CoordinateMapper(4, 6, o)
            self.assertEqual(m.to_normalized(*pt), expected, f"orientation {o}")

    def test_roundtrip_all_orientations_all_points(self):
        for o in range(1, 9):
            m = CoordinateMapper(17, 23, o)
            for x in range(0, 17, 3):
                for y in range(0, 23, 5):
                    self.assertEqual(m.roundtrip(x, y), (x, y),
                                     f"orientation {o} point ({x},{y})")

    def test_invalid_orientation_rejected(self):
        with self.assertRaises(ValueError):
            CoordinateMapper(10, 10, 9)

    def test_box_and_polygon_maps_consistent(self):
        m = CoordinateMapper(10, 10, 6)
        box = (1, 2, 4, 7)
        nb = m.box_to_normalized(box)
        self.assertEqual(m.box_to_source(nb), box)
        poly = [(0, 0), (9, 0), (9, 9)]
        np_ = m.polygon_to_normalized(poly)
        self.assertEqual(m.polygon_to_source(np_), poly)

    def test_aspect_preserving_resize(self):
        self.assertEqual(aspect_preserving_resize(100, 50, 1000), (100, 50))
        self.assertEqual(aspect_preserving_resize(4000, 2000, 1600), (1600, 800))
        self.assertEqual(aspect_preserving_resize(200, 4000, 100), (5, 100))
        with self.assertRaises(ValueError):
            aspect_preserving_resize(0, 10, 100)


class BudgetLedgerTests(unittest.TestCase):
    def test_record_and_exceed(self):
        led = BudgetLedger(stage_time_budget_seconds=0.05)
        led.record("s1", 0.02)
        self.assertFalse(led.stage_exceeded("s1"))
        led.record("s1", 0.04)
        self.assertTrue(led.stage_exceeded("s1"))
        self.assertFalse(led.total_exceeded())  # không đặt ngân sách tổng

    def test_total_exceeded(self):
        led = BudgetLedger(total_time_budget_seconds=0.0)
        self.assertTrue(led.total_exceeded())

    def test_to_dict_json_safe(self):
        led = BudgetLedger()
        led.record("a", 0.1)
        json.dumps(led.to_dict())


class EvidenceStoreTests(unittest.TestCase):
    def test_metadata_only_snapshot(self):
        store = EvidenceStore()
        store.add(EvidenceRef("image_sha", "ab" * 32, {"bytes": 10}))
        snap = store.snapshot()
        self.assertFalse(snap["persist_content"])
        self.assertEqual(snap["refs"][0]["sha256"], "ab" * 32)
        json.dumps(snap)

    def test_persist_flag_recorded_but_no_write(self):
        store = EvidenceStore(persist_content=True)
        snap = store.snapshot()
        self.assertTrue(snap["persist_content"])  # store không tự ghi disk


class MetricsTests(unittest.TestCase):
    def test_laplacian_sharp_beats_smooth(self):
        sharp = to_luminance(stripes(120, 120).astype(np.float64))
        smooth = to_luminance(np.tile(np.linspace(0, 255, 120), (120, 1)).astype(np.float64))
        self.assertGreater(laplacian_variance(sharp), laplacian_variance(smooth) * 10)

    def test_measurements_unavailable_for_tiny_images(self):
        tiny = np.zeros((2, 2))
        self.assertIsNone(laplacian_variance(tiny))
        self.assertIsNone(noise_estimate(tiny))
        self.assertIsNone(gradient_stats(tiny))
        self.assertEqual(laplacian_variance(np.zeros((3, 3))), 0.0)

    def test_noise_clean_beats_noisy(self):
        rng = np.random.default_rng(42)
        base = to_luminance(stripes(120, 120, period=12).astype(np.float64))
        noisy = base + rng.normal(0, 25, base.shape)
        self.assertGreater(noise_estimate(noisy), noise_estimate(base))

    def test_brightness_and_contrast_direction(self):
        dark = to_luminance(np.full((50, 50), 30, dtype=np.float64))
        bright = to_luminance(np.full((50, 50), 220, dtype=np.float64))
        self.assertLess(brightness_stats(dark)["mean"], brightness_stats(bright)["mean"])
        low = np.full((50, 50), 128.0)
        high = np.tile(np.linspace(0, 255, 50), (50, 1))
        self.assertLess(contrast_stats(low)["std"], contrast_stats(high)["std"])

    def test_gradient_strong_is_convention_not_threshold(self):
        gray = to_luminance(stripes(60, 60).astype(np.float64))
        stats = gradient_stats(gray)
        self.assertEqual(stats["grad_strong_convention"], GRAD_STRONG)
        self.assertGreater(stats["strong_edge_fraction"], 0.0)

    def test_luminance_weights(self):
        arr = np.zeros((4, 4, 3), dtype=np.uint8)
        arr[..., 0], arr[..., 1], arr[..., 2] = 255, 0, 0
        self.assertAlmostEqual(float(to_luminance(arr)[0, 0]), 0.299 * 255, places=6)
        with self.assertRaises(ValueError):
            to_luminance(np.zeros((4, 4, 2), dtype=np.uint8))

    def test_region_grid_bounded_and_non_overlapping(self):
        cells = region_grid(300, 200, 3, 3, max_regions=4)
        self.assertEqual(len(cells), 4)
        areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in cells]
        self.assertLessEqual(sum(areas), 300 * 200)
        full = region_grid(300, 200, 3, 3, max_regions=100)
        self.assertEqual(len(full), 9)
        self.assertEqual(sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in full), 300 * 200)

    def test_summarize_handles_none(self):
        s = summarize_region_values([1.0, None, 3.0])
        self.assertEqual(s["n_measured"], 2)
        self.assertEqual(s["n_unavailable"], 1)
        self.assertEqual(summarize_region_values([None])["summary"], None)

    def test_method_versions_recorded(self):
        self.assertIn("blur", METHOD_VERSIONS)
        self.assertEqual(METHOD_VERSIONS["blur"], "discrete_laplacian_variance_v1")


if __name__ == "__main__":
    unittest.main()