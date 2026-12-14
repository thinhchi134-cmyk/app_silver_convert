import unittest
from unittest.mock import Mock

from PIL import Image
from core.ocr.line_review import review_lines, vertical_lines
from core.ocr.ocr_router import Reading


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tile = Image.new("L", (432, 578), 255)
        self.engine = Mock(languages="vie+eng", minimum=.65)
        self.box = (1, 1, 121, 21)

    def test_skip_dimensions_and_clean_text(self):
        rows = [Reading(t, .95, self.box) for t in ("RAY NHM 1870", "THANH KÉO", "1870")]
        self.assertEqual(review_lines(self.tile, rows, self.engine), {})
        self.engine.read.assert_not_called()

    def test_failure_retains_original(self):
        self.engine.read.side_effect = OSError("offline")
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(review_lines(self.tile, [Reading("RAY NHM TRN", .9, self.box)], self.engine), {})

    def test_margin_coordinates(self):
        self.engine.read.side_effect = [[], [Reading("THANH NHÔM ĐỨNG", .8, (846, 0, 1344, 70))]]
        self.assertEqual(list(vertical_lines(self.tile, self.engine, []))[0].box, (401, 130, 424, 296))
