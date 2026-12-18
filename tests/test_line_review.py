import unittest
from unittest.mock import Mock

from PIL import Image
from core.ocr.line_review import review_lines, vertical_lines
from core.ocr.ocr_router import Reading


class ReviewTests(unittest.TestCase):
    def test_unseen_accent_consensus(self):
        from core.ocr.content_review import accent_vote
        from PIL import ImageDraw
        sample = Image.new("L", (120, 60), 255)
        ImageDraw.Draw(sample).rectangle((10,10,100,45), outline=0, width=4)
        engine = Mock()
        engine.read.return_value = [Reading("CẦU", .96, self.box)]
        self.assertEqual(accent_vote(sample, "CAU", engine), ("CẦU", .96))
        self.assertEqual(engine.read.call_count, 3)
        self.assertIsNone(accent_vote(sample, "TAU", engine))
        engine.read.side_effect = [[Reading(t, .99, self.box)] for t in ("CẦU", "CẤU")]
        self.assertIsNone(accent_vote(sample, "CAU", engine))

    def test_drawing_numbers_require_consensus(self):
        from core.ocr.drawing import identify
        votes = [("965", .97)] * 3
        self.assertEqual(identify(votes, True)[0], "965")
        self.assertIsNone(identify(votes[:2], True))
        self.assertIsNone(identify(votes + [("985", .99)] * 3, True))
        self.assertIsNone(identify([("96.5", .99)] * 4, True))

    def test_drawing_terms_exclude_codes(self):
        from core.ocr.drawing import identify
        self.assertIsNone(identify([("KHUNG NHOM 2", .99)], False))
        self.assertEqual(identify([("KHUNG NHOM", .99)], False)[0], "KHUNG NHÔM")

    def test_retry_consensus_and_coordinates(self):
        from core.ocr.retry_small import recover
        reader = Mock()
        reader.read.side_effect = [
            [Reading("Nguyen Van Lnh", .86, (60, 30, 360, 90))], [],
            [Reading("Nguyen Van Linh", .81, (60, 30, 360, 90))],
            [Reading("Nguyen Van Linh", .82, (80, 40, 480, 120))], [], []]
        [(row, anchor)] = recover(Image.new("RGB", (432, 320)), reader, .85, [])
        self.assertEqual(row.box, (402, 20, 422, 120))
        self.assertEqual(row.text, "Nguyen Van Linh")
        self.assertEqual(anchor.confidence, .86)

    def test_no_vote_across_locations(self):
        from core.ocr.retry_small import recover
        reader = Mock()
        reader.read.side_effect = [[Reading("HELLO", .98, (60, 30, 360, 90))],
                                   [Reading("HELLO", .98, (60, 30, 360, 90))], [], [], [], []]
        self.assertEqual(recover(Image.new("RGB", (432, 320)), reader, .85, []), [])

    def test_vertical_number_disagreement(self):
        row = Reading("000T", .94, (10, 10, 30, 70))
        self.engine.read.side_effect = [[Reading(n, .98, self.box)] for n in ("1000", "1001")]
        self.assertEqual(review_lines(self.tile, [row], self.engine), {})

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
