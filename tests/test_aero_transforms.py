"""Unit tests cho TransformChain (Phase 02) — đại số affine, quy ước tọa độ,
EXIF nhất quán với CoordinateMapper Phase 01, serialization an toàn.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero.imaging.geometry import CoordinateMapper  # noqa: E402
from core.aero.imaging.transforms import (  # noqa: E402
    IDENTITY, TransformChain, compose, determinant, invert,
    resize_transform, scale_transform, translate_transform,
)


def random_nonsingular(rng) -> tuple:
    while True:
        m = tuple(float(rng.normal(0, 2)) for _ in range(6))
        if abs(determinant(m)) > 1e-6:
            return m


class TransformAlgebraTests(unittest.TestCase):
    def test_compose_inverse_roundtrip_random(self):
        rng = np.random.default_rng(11)
        for _ in range(50):
            m1 = random_nonsingular(rng)
            m2 = random_nonsingular(rng)
            c = compose(m1, m2)
            inv = invert(c)
            x, y = float(rng.normal()), float(rng.normal())
            fx = (c[0] * x + c[1] * y + c[4], c[2] * x + c[3] * y + c[5])
            bx = (inv[0] * fx[0] + inv[1] * fx[1] + inv[4],
                  inv[2] * fx[0] + inv[3] * fx[1] + inv[5])
            self.assertAlmostEqual(bx[0], x, places=9)
            self.assertAlmostEqual(bx[1], y, places=9)

    def test_compose_order_semantics(self):
        # steps áp dụng THEO THỨ TỰ: step "t" trước, step "s" sau
        t = translate_transform(10.0, 0.0)
        s = scale_transform(2.0, 2.0)
        c = compose(t, s)
        chain = TransformChain((("t", t), ("s", s)))
        self.assertEqual(chain.point(1.0, 1.0), (22.0, 2.0))  # x: (1+10)*2, y: 1*2
        # compose(m1, m2) = m2 ∘ m1 phải cho cùng kết quả
        self.assertEqual(chain.point(1.0, 1.0),
                         (c[0] * 1.0 + c[1] * 1.0 + c[4], c[2] * 1.0 + c[3] * 1.0 + c[5]))

    def test_invert_singular_raises(self):
        with self.assertRaises(ValueError):
            invert((1.0, 2.0, 2.0, 4.0, 0.0, 0.0))  # det = 0

    def test_invert_nonfinite_raises(self):
        with self.assertRaises(ValueError):
            invert((float("nan"), 0, 0, 1, 0, 0))

    def test_invalid_scale_translate_raise(self):
        with self.assertRaises(ValueError):
            scale_transform(0.0, 1.0)
        with self.assertRaises(ValueError):
            scale_transform(-1.0, 1.0)
        with self.assertRaises(ValueError):
            translate_transform(float("inf"), 0.0)

    def test_resize_effective_scale_from_actual_dims(self):
        m = resize_transform(1000, 800, 333, 266)
        self.assertAlmostEqual(m[0], 333 / 1000)
        self.assertAlmostEqual(m[3], 266 / 800)
        with self.assertRaises(ValueError):
            resize_transform(0, 10, 5, 5)

    def test_chain_singular_step_raises(self):
        with self.assertRaises(ValueError):
            TransformChain((("bad", (1.0, 2.0, 2.0, 4.0, 0.0, 0.0)),))

    def test_area_and_effective_scale(self):
        chain = TransformChain.resize(100, 100, 200, 200)
        self.assertAlmostEqual(chain.area_scale, 4.0)
        self.assertEqual(chain.effective_scale(), (2.0, 2.0))
        flip = TransformChain.exif_normalize(100, 100, 2)
        self.assertAlmostEqual(flip.area_scale, 1.0)

    def test_box_and_polygon_mapping(self):
        chain = TransformChain((("s", scale_transform(2.0, 3.0)),))
        self.assertEqual(chain.box((1.0, 1.0, 2.0, 2.0)), (2.0, 3.0, 4.0, 6.0))
        self.assertEqual(chain.polygon([(1, 1), (2, 0)]), [(2.0, 3.0), (4.0, 0.0)])
        self.assertEqual(chain.box_inverse((4.0, 6.0, 8.0, 12.0)), (2.0, 2.0, 4.0, 4.0))


class ExifConsistencyTests(unittest.TestCase):
    """EXIF continuous (pixel-edge) phải nhất quán với CoordinateMapper integer
    (Phase 01) tại tâm pixel: chain.point(cx, cy) == mapper tâm tương ứng."""

    def test_all_orientations_match_mapper_pixel_centers(self):
        rng = np.random.default_rng(23)
        w, h = 37, 53
        for o in range(1, 9):
            chain = TransformChain.exif_normalize(w, h, o)
            for _ in range(20):
                x = int(rng.integers(0, w))
                y = int(rng.integers(0, h))
                m = CoordinateMapper(w, h, o)
                nx, ny = m.to_normalized(x, y)
                # pixel tâm (x+0.5, y+0.5) → tâm pixel nguyên trong normalized
                cx, cy = chain.point(x + 0.5, y + 0.5)
                self.assertAlmostEqual(cx, nx + 0.5, places=12)
                self.assertAlmostEqual(cy, ny + 0.5, places=12)
                # inverse exact về lại nguồn
                bx, by = chain.point_inverse(cx, cy)
                self.assertAlmostEqual(bx, x + 0.5, places=12)
                self.assertAlmostEqual(by, y + 0.5, places=12)

    def test_orientation_size_swap(self):
        # 5..8 hoán đổi width/height (normalized_size Phase 01)
        for o in (5, 6, 7, 8):
            chain = TransformChain.exif_normalize(100, 40, o)
            pts = chain.polygon([(0.0, 0.0), (100.0, 40.0)])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            self.assertLessEqual(max(xs), 40.0 + 1e-9)   # width normalized = 40
            self.assertLessEqual(max(ys), 100.0 + 1e-9)  # height normalized = 100

    def test_invalid_orientation_raises(self):
        with self.assertRaises(ValueError):
            TransformChain.exif_normalize(10, 10, 9)

    def test_exif_matrices_integer_exact(self):
        chain = TransformChain.exif_normalize(99, 77, 6)
        fwd = chain.to_dict()["forward_matrix"]
        for v in fwd:
            self.assertTrue(float(v).is_integer())


class RasterConventionTests(unittest.TestCase):
    def test_export_box_raster_floor_ceil_superset(self):
        box = (0.3, 1.2, 4.7, 8.9)
        rx0, ry0, rx1, ry1 = TransformChain.export_box_raster(box)
        self.assertEqual((rx0, ry0, rx1, ry1), (0, 1, 5, 9))
        self.assertLessEqual(rx0, box[0])
        self.assertLessEqual(ry0, box[1])
        self.assertGreaterEqual(rx1, box[2])
        self.assertGreaterEqual(ry1, box[3])

    def test_overshoot_at_most_one_pixel_per_edge(self):
        rng = np.random.default_rng(31)
        for _ in range(200):
            box = tuple(float(rng.uniform(0, 50)) for _ in range(4))
            box = (box[0], box[1], box[0] + rng.uniform(0.1, 10), box[1] + rng.uniform(0.1, 10))
            rx0, ry0, rx1, ry1 = TransformChain.export_box_raster(box)
            self.assertLessEqual(rx0 - box[0], 1.0)
            self.assertLessEqual(ry0 - box[1], 1.0)
            self.assertLessEqual(box[2] - rx1 + 1.0, 1.0)  # ceil không vượt 1px
            self.assertLessEqual(box[3] - ry1 + 1.0, 1.0)
            self.assertGreater(rx1, rx0)
            self.assertGreater(ry1, ry0)

    def test_integer_box_roundtrip_exact(self):
        # box nguyên (đã rasterize) phải bất biến qua export_box_raster
        for box in [(0, 0, 2400, 2400), (13, 17, 100, 200)]:
            self.assertEqual(TransformChain.export_box_raster(box), box)

    def test_pixel_center_helper(self):
        self.assertEqual(TransformChain.pixel_center(3, 4), (3.5, 4.5))


class SerializationTests(unittest.TestCase):
    def test_roundtrip_to_from_dict(self):
        chain = TransformChain((
            ("resize", resize_transform(4321, 2870, 1600, 1062)),
            ("origin", translate_transform(-2160.5, -960.25)),
        ))
        data = chain.to_dict()
        back = TransformChain.from_dict(data)
        self.assertEqual(back.to_dict(), data)
        p = (123.456, 789.012)
        q = chain.point(*p)
        self.assertEqual(back.point(*p), q)
        self.assertEqual(chain.point_inverse(*q), back.point_inverse(*q))

    def test_from_dict_tampered_forward_matrix_raises(self):
        chain = TransformChain((("s", scale_transform(2.0, 2.0)),))
        data = chain.to_dict()
        data["forward_matrix"][0] = 3.0   # giả mạo
        with self.assertRaises(ValueError):
            TransformChain.from_dict(data)

    def test_from_dict_wrong_version_raises(self):
        chain = TransformChain((("s", scale_transform(2.0, 2.0)),))
        data = chain.to_dict()
        data["version"] = "aero-transform-99"
        with self.assertRaises(ValueError):
            TransformChain.from_dict(data)

    def test_identity_constants(self):
        chain = TransformChain.identity()
        self.assertEqual(chain.point(7.5, -3.25), (7.5, -3.25))
        self.assertAlmostEqual(chain.determinant, 1.0)
        self.assertEqual(IDENTITY, (1.0, 0.0, 0.0, 1.0, 0.0, 0.0))


class RandomizedContinuousRoundTripTests(unittest.TestCase):
    """Round-trip LIÊN TỤC (continuous): sai số float ~1e-12. Round-trip
    RASTERIZED (có export_box_raster) kiểm ở file resolution/coverage — hai
    phép round-trip được đo tách biệt, không gộp khái niệm."""

    def test_resize_then_crop_inverse_exact_within_float(self):
        rng = np.random.default_rng(47)
        for _ in range(30):
            w, h = int(rng.integers(500, 5000)), int(rng.integers(500, 5000))
            tw = max(1, int(w * rng.uniform(0.2, 1.5)))
            th = max(1, int(h * rng.uniform(0.2, 1.5)))
            chain = TransformChain((
                ("resize", resize_transform(w, h, tw, th)),
                ("origin", translate_transform(-float(rng.integers(0, tw)),
                                               -float(rng.integers(0, th)))),
            ))
            x, y = float(rng.uniform(0, w)), float(rng.uniform(0, h))
            rt = chain.point_inverse(*chain.point(x, y))
            self.assertAlmostEqual(rt[0], x, delta=1e-9)
            self.assertAlmostEqual(rt[1], y, delta=1e-9)

    def test_exif_resize_compose_inverse(self):
        rng = np.random.default_rng(53)
        w, h = 2048, 1536
        for o in range(1, 9):
            exif_matrix = TransformChain.exif_normalize(w, h, o).to_dict()["forward_matrix"]
            chain = TransformChain((
                ("exif", tuple(exif_matrix)),
                ("resize", resize_transform(w, h, 1024, 768)),
            ))
            x, y = float(rng.uniform(0, w)), float(rng.uniform(0, h))
            rt = chain.point_inverse(*chain.point(x, y))
            self.assertAlmostEqual(rt[0], x, delta=1e-9)
            self.assertAlmostEqual(rt[1], y, delta=1e-9)


if __name__ == "__main__":
    unittest.main()