import unittest

from core.ocr.region_merge import merge_regions


def line(text, box, page=1, confidence=.9):
    return dict(content=text, page_number=page, provenance=dict(
        stage="ocr", bbox=box, coordinate_space="image_pixels", confidence=confidence))


class RegionMergeTests(unittest.TestCase):
    def test_unaccented_duplicate_with_tighter_box(self):
        wide = line("RAY NHÔM DƯỚI", (230, 550, 353, 570), confidence=.91)
        tight = line("RAY NHÔM DUÓI", (230, 553, 351, 570), confidence=.96)
        elsewhere = line(wide["content"], (230, 600, 353, 620))
        self.assertEqual(merge_regions([wide, tight, elsewhere], ignore_marks=True), [tight, elsewhere])

    def test_nested_fragments_and_repeated_title(self):
        full = line("MẶT BẰNG TẦNG 2", (20, 20, 200, 42))
        elsewhere = line(full["content"], (20, 100, 200, 122))
        same_box_other_page = line(full["content"], (20, 20, 200, 42), page=2)
        rows = [line("MẶT BẰNG", (20, 21, 104, 40)),
                line("MẶT BẰ", (20, 20, 80, 42)), full, elsewhere, same_box_other_page]
        self.assertEqual(merge_regions(rows), [full, elsewhere, same_box_other_page])

    def test_keeps_conflicting_numbers_and_other_baseline(self):
        rows = [line("TẦNG 2 1/20", (20, 20, 160, 40)),
                line("TẦNG 3 1/20", (20, 20, 160, 40)),
                line("TẦNG 2 1.20", (20, 20, 160, 40)),
                line("TẦNG 2", (20, 35, 100, 54))]
        self.assertEqual(merge_regions(rows), rows)
