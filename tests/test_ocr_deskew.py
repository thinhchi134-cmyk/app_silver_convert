import unittest

from PIL import Image

from core.ocr.deskew import rectify_line


class DeskewTests(unittest.TestCase):
    def test_uses_thickness_of_tilted_line(self):
        with Image.new("RGB", (480, 200), "white") as image:
            result, height, angle = rectify_line(image, [(20, 10), (420, 84), (417, 101), (17, 27)])
            self.assertEqual(height, 17)
            self.assertEqual(result.height, 17)
            self.assertGreater(angle, 10)
            self.assertIsNone(rectify_line(image, [(10, 10), (420, 10), (420, 27), (10, 27)]))
            self.assertIsNone(rectify_line(image, [(10, 10), (520, 84), (420, 27), (10, 27)]))
