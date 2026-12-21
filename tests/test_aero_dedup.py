import unittest

from core.aero.controller import _finalize_rows


def row(text, box, score=.95, state="review_required"):
    return dict(text=text, bbox=box, confidence_raw=score, state=state, provenance={})


class SpatialDedupTests(unittest.TestCase):
    def test_keep_separate_dimensions_and_first_reading_position(self):
        result = _finalize_rows([
            row("3940", [928, 150, 973, 180], .96),
            row("1600", [1194, 109, 1241, 139]),
            row("3940", [930, 155, 969, 178], .99),
            row("3940", [1112, 171, 1147, 195])])
        self.assertEqual([r["text"] for r in result], ["3940", "1600", "3940"])
        self.assertEqual(result[0]["confidence_raw"], .99)
        self.assertEqual(len(result[0]["provenance"]["duplicates"]), 1)
        self.assertEqual([r["order"] for r in result], [0, 1, 2])

    def test_nested_and_equivalent_scale(self):
        result = _finalize_rows([
            row("100", [1378, 169, 1402, 185], .999),
            row("8100", [1364, 166, 1406, 192], .99),
            row("TL 1⁄25", [2373, 2064, 2465, 2101]),
            row("TL1/25", [2378, 2065, 2459, 2101])])
        self.assertEqual([r["text"] for r in result], ["8100", "TL 1⁄25"])

    def test_conflicting_numbers_and_codes_remain(self):
        values = ["6300", "8300", "B100", "8100", "-100", "1.00", "D12.01", "D1201"]
        rows = [row(t, [0, 0, 50, 20]) for t in values]
        self.assertEqual([r["text"] for r in _finalize_rows(rows)], values)

    def test_minimum_before_verified_and_no_chaining(self):
        rows = [row("5400", [x, 0, x+20, 10], score, state)
                for x, score, state in [(0, .97, "review_required"), (5, .5, "verified"),
                                        (10, .96, "review_required")]]
        self.assertEqual([r["bbox"][0] for r in _finalize_rows(rows, .85)], [0, 10])

    def test_triple_vertical(self):
        rows = [row("220", box) for box in [[2108,897,2128,927], [2105,896,2130,928],
                                             [2111,902,2132,929]]]
        result = _finalize_rows(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["provenance"]["duplicates"]), 2)
