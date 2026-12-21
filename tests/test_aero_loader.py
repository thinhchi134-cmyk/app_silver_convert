"""Unit tests cho core/aero/imaging/loader.py (Phase 01, Task 1/2).

Đối chiếu EXIF-orientation với chính PIL (ImageOps.exif_transpose) làm ground
truth; kiểm file-preservation (sha256 trước/sau), bomb guard không nâng limit,
multi-frame, mode chuẩn hóa, lỗi tường minh.
"""
import tempfile
import unittest
import warnings
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero.imaging.loader import load_image  # noqa: E402
from core.aero.types import AeroConfig, ProcessingState, sha256_file  # noqa: E402


def asymmetric_array(w: int = 6, h: int = 10) -> np.ndarray:
    """Ảnh bất đối xứng hai chiều: màu khác nhau theo cả hàng lẫn cột."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = np.tile((np.arange(w) * 40 % 256).astype(np.uint8), (h, 1))
    arr[..., 1] = ((np.arange(h) * 25 % 256).astype(np.uint8)[:, None]
                   * np.ones((1, w), np.uint8))
    arr[..., 2] = 128
    return arr


class LoaderBasicsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _save(self, img: Image.Image, name: str, fmt: str = "PNG", **kw) -> Path:
        path = self.tmp / name
        img.save(path, fmt, **kw)
        return path

    def test_missing_file_failed(self):
        outcome = load_image(self.tmp / "khong_ton_tai.jpg")
        self.assertEqual(outcome.state, ProcessingState.FAILED)
        self.assertEqual(outcome.events[0].code, "file_missing")

    def test_vector_emf_not_applicable_without_decoding(self):
        path = self.tmp / "fake.emf"
        path.write_bytes(b"not really an emf but extension decides scope")
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.NOT_APPLICABLE)
        self.assertIsNone(outcome.image)
        self.assertEqual(outcome.events[0].code, "vector_format_out_of_scope")
        self.assertIsNotNone(outcome.input.sha256)

    def test_corrupted_file_failed_explicitly(self):
        path = self.tmp / "hu_hai.jpg"
        path.write_bytes(b"\xff\xd8\xff\xe0" + b"garbage" * 20)
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.FAILED)
        self.assertEqual(outcome.events[-1].code, "image_unreadable")
        self.assertIsNone(outcome.image)

    def test_truncated_jpeg_failed_on_normalize(self):
        path = self.tmp / "cat_giat.jpg"
        data = np.asarray(Image.fromarray(asymmetric_array()).convert("RGB"))
        Image.fromarray(data).save(path, "JPEG")
        raw = path.read_bytes()
        path.write_bytes(raw[: len(raw) // 2])  # 잘 giữa
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.FAILED)

    def test_unsupported_extension_failed(self):
        path = self.tmp / "ghi_chu.txt"
        path.write_text("van ban thuong", encoding="utf-8")
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.FAILED)

    def test_file_preserved_after_load(self):
        path = self._save(Image.fromarray(asymmetric_array()), "giu_nguyen.png")
        before = sha256_file(path)
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertEqual(sha256_file(path), before)

    def test_rgb_passthrough_no_warning(self):
        path = self._save(Image.fromarray(asymmetric_array()), "rgb.png")
        outcome = load_image(path)
        self.assertEqual(outcome.evidence.source_mode, "RGB")
        self.assertEqual(outcome.evidence.normalized_mode, "RGB")
        self.assertEqual(outcome.evidence.warnings, ())

    def test_mode_l_converted_with_event(self):
        gray = Image.fromarray(asymmetric_array()[..., 0], "L")
        path = self._save(gray, "gray.png")
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertEqual(outcome.evidence.source_mode, "L")
        self.assertEqual(outcome.evidence.normalized_mode, "RGB")
        self.assertTrue(any(e.code == "mode_converted" for e in outcome.events))

    def test_rgba_white_composite_and_alpha_stats(self):
        arr = asymmetric_array()
        rgba = np.dstack([arr, np.full(arr.shape[:2], 255, np.uint8)])
        rgba[0:5, 0:3, 3] = 0      # vùng trong suốt
        rgba[5:8, 0:3, 3] = 128    # vùng bán trong suốt
        path = self._save(Image.fromarray(rgba, "RGBA"), "alpha.png")
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        tr = outcome.evidence.transparency
        self.assertEqual(tr["transparent_fraction"], round(15 / (10 * 6), 5))
        self.assertGreater(tr["semi_transparent_fraction"], 0)
        self.assertEqual(tuple(outcome.image.size), (6, 10))
        # pixel trong suốt -> trắng sau composite
        self.assertEqual(tuple(np.asarray(outcome.image)[0, 0]), (255, 255, 255))

    def test_palette_mode_converted(self):
        img = Image.fromarray(asymmetric_array()).convert("P", palette=Image.ADAPTIVE, colors=16)
        path = self._save(img, "palette.png")
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertEqual(outcome.evidence.normalized_mode, "RGB")

    def test_cmyk_converted_with_event(self):
        img = Image.fromarray(asymmetric_array()).convert("CMYK")
        path = self._save(img, "cmyk.tiff", "TIFF")
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertEqual(outcome.evidence.source_mode, "CMYK")
        self.assertTrue(any(e.code == "mode_converted" for e in outcome.events))

    def test_multiframe_tiff_warns_and_uses_frame0(self):
        frames = [Image.fromarray(asymmetric_array()) for _ in range(3)]
        path = self.tmp / "da_frame.tiff"
        frames[0].save(path, "TIFF", save_all=True, append_images=frames[1:])
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertEqual(outcome.evidence.n_frames, 3)
        multi = [e for e in outcome.events if e.code == "multi_frame_image"]
        self.assertEqual(len(multi), 1)
        self.assertEqual(multi[0].level.value, "warning")

    def test_extreme_aspect_ratio_ok(self):
        path = self._save(Image.fromarray(asymmetric_array(800, 4)), "keo.png")
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertEqual(outcome.evidence.source_size, (800, 4))

    def test_one_pixel_image_ok_measurements_none_later(self):
        path = self._save(Image.fromarray(np.full((1, 1, 3), 100, np.uint8)), "1px.png")
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertEqual(outcome.evidence.source_size, (1, 1))


class ExifOrientationTests(unittest.TestCase):
    """Đối chiếu toàn bộ 8 orientation với PIL ImageOps.exif_transpose."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_all_orientations_match_pil_ground_truth(self):
        base = Image.fromarray(asymmetric_array(6, 10))
        for o in range(1, 9):
            with self.subTest(orientation=o):
                path = self.tmp / f"o_{o}.jpg"
                exif = base.getexif()
                exif[274] = o
                base.save(path, "JPEG", exif=exif.tobytes())

                outcome = load_image(path)
                self.assertEqual(outcome.state, ProcessingState.SUCCESS)
                self.assertEqual(outcome.evidence.exif_orientation, o)

                stored = Image.open(path)
                stored.load()
                self.assertEqual(outcome.evidence.source_size, stored.size,
                                 "source_size phải là kích thước tệp GỐC trước EXIF")
                expected = ImageOps.exif_transpose(Image.open(path))
                expected.load()
                expected = np.asarray(expected.convert("RGB"))
                self.assertEqual(np.asarray(outcome.image.convert("RGB")).shape,
                                 expected.shape)
                self.assertTrue(
                    np.array_equal(np.asarray(outcome.image.convert("RGB")), expected),
                    f"pixel khác PIL exif_transpose ở orientation {o}")
                self.assertEqual(outcome.evidence.normalized_size,
                                 tuple(np.asarray(outcome.image).shape[1::-1]))

    def test_invalid_orientation_tag_falls_back_to_1(self):
        base = Image.fromarray(asymmetric_array(6, 10))
        path = self.tmp / "bad_orient.jpg"
        exif = base.getexif()
        exif[274] = 42
        base.save(path, "JPEG", exif=exif.tobytes())
        outcome = load_image(path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertEqual(outcome.evidence.exif_orientation, 1)
        self.assertTrue(any(e.code == "orientation_invalid" for e in outcome.events))


class BombGuardTests(unittest.TestCase):
    """Bomb guard: KHÔNG nâng limit; >2x limit -> FAILED; >limit -> warning."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.path = self.tmp / "lon.png"
        Image.fromarray(np.zeros((200, 200, 3), np.uint8)).save(self.path)  # 40000 px

    def _set_limit(self, value):
        original = Image.MAX_IMAGE_PIXELS
        self.addCleanup(lambda: setattr(Image, "MAX_IMAGE_PIXELS", original))
        Image.MAX_IMAGE_PIXELS = value

    def test_exceeds_double_limit_failed_without_raising(self):
        self._set_limit(10_000)  # 40000 > 2*10000
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            outcome = load_image(self.path)
        self.assertEqual(outcome.state, ProcessingState.FAILED)
        self.assertTrue(any(e.code == "decompression_bomb" for e in outcome.events))

    def test_exceeds_limit_warns_but_succeeds(self):
        self._set_limit(30_000)  # 30000 < 40000 <= 60000
        outcome = load_image(self.path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertTrue(any(e.code == "decompression_bomb_warning" for e in outcome.events))

    def test_limit_never_raised_by_loader(self):
        self._set_limit(10_000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            load_image(self.path)
        self.assertEqual(Image.MAX_IMAGE_PIXELS, 10_000)

    def test_normal_image_under_default_limit(self):
        # Pillow mặc định cảnh báo >89M px; ảnh nhỏ phải không có warning bomb
        outcome = load_image(self.path)
        self.assertEqual(outcome.state, ProcessingState.SUCCESS)
        self.assertFalse(any("bomb" in e.code for e in outcome.events))


if __name__ == "__main__":
    unittest.main()