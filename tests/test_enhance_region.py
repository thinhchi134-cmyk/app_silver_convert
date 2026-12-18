import unittest

from PIL import Image

from core.ocr.enhance_region import enhance, sharpen, text_scale


class EnhanceRegionTests(unittest.TestCase):
    def test_text_scale_uses_median_height(self):
        boxes = [(0, 0, 100, 20), (0, 30, 100, 50), (0, 60, 100, 90)]  # cao 20, 20, 30
        self.assertAlmostEqual(text_scale(boxes), 2.4)

    def test_text_scale_is_clamped(self):
        self.assertAlmostEqual(text_scale([(0, 0, 10, 10)]), 4.0)   # 48/10 = 4.8 -> 4
        self.assertAlmostEqual(text_scale([(0, 0, 100, 60)]), 1.0)  # 48/60 = 0.8 -> 1
        self.assertAlmostEqual(text_scale([]), 1.0)

    def test_enhance_upsizes_by_scale(self):
        crop = Image.new("RGB", (100, 40), "white")
        big, scale = enhance(crop, [(0, 0, 100, 20)])
        self.assertAlmostEqual(scale, 2.4)
        self.assertEqual(big.size, (240, 96))

    def test_enhance_without_boxes_keeps_size(self):
        crop = Image.new("RGB", (100, 40), "white")
        big, scale = enhance(crop)
        self.assertEqual(scale, 1.0)
        self.assertEqual(big.size, (100, 40))

    def test_sharpen_returns_rgb(self):
        gray = Image.new("L", (32, 32), 128)
        self.assertEqual(sharpen(gray).mode, "RGB")


if __name__ == "__main__":
    unittest.main()