import unittest
from types import SimpleNamespace

from PIL import Image

from core.ocr.regions import detect_blocks, group_boxes


class FakeReader:
    """Reader giả: trả box có sẵn, ghi lại kích thước ảnh nhận được."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.seen_sizes = []

    def read(self, image):
        self.seen_sizes.append(image.size)
        return [SimpleNamespace(box=box, confidence=.9, text="chữ") for box in self.boxes]


def line(x1, y1, x2, y2):
    return SimpleNamespace(box=(x1, y1, x2, y2), confidence=.9, text="chữ")


class RegionGroupingTests(unittest.TestCase):
    def test_stacked_lines_merge_into_one_block(self):
        image = Image.new("RGB", (800, 600))
        reader = FakeReader([(100, 100, 300, 120), (100, 130, 300, 150)])
        blocks = detect_blocks(image, reader)
        self.assertEqual(len(blocks), 1)
        block, lines = blocks[0]
        self.assertEqual(block, (60, 60, 340, 190))  # padding tối thiểu 40px mỗi phía
        self.assertEqual(len(lines), 2)

    def test_side_by_side_lines_stay_separate(self):
        image = Image.new("RGB", (800, 600))
        reader = FakeReader([(100, 100, 300, 120), (400, 100, 500, 120)])
        blocks = detect_blocks(image, reader)
        self.assertEqual(len(blocks), 2)

    def test_distant_blocks_are_sorted_by_y(self):
        image = Image.new("RGB", (800, 600))
        reader = FakeReader([(100, 400, 300, 420), (100, 100, 300, 120), (100, 130, 300, 150)])
        blocks = detect_blocks(image, reader)
        self.assertEqual([block[1] for block in blocks], [blocks[0][1], blocks[1][1]])
        self.assertLess(blocks[0][0][1], blocks[1][0][1])
        self.assertEqual(len(blocks[0][1]), 2)
        self.assertEqual(len(blocks[1][1]), 1)

    def test_noise_boxes_are_dropped(self):
        image = Image.new("RGB", (800, 600))
        reader = FakeReader([(0, 0, 50, 4), (0, 20, 50, 30)])
        blocks = detect_blocks(image, reader)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0][1]), 1)

    def test_no_boxes_falls_back_to_empty(self):
        image = Image.new("RGB", (800, 600))
        self.assertEqual(detect_blocks(image, FakeReader([])), [])

    def test_boxes_are_mapped_back_from_downscaled_scan(self):
        image = Image.new("RGB", (3200, 2400))
        reader = FakeReader([(100, 100, 300, 120)])  # tọa độ trên bản quét 1600x1200
        blocks = detect_blocks(image, reader)
        self.assertEqual(reader.seen_sizes, [(1600, 1200)])
        block, _lines = blocks[0]
        # box gốc = (200, 200, 600, 240); pad_x = 60 (15%), pad_y = 40 (min)
        self.assertEqual(block, (140, 160, 660, 280))

    def test_group_boxes_is_transitive(self):
        boxes = [(0, 0, 100, 20), (0, 25, 100, 45), (50, 60, 150, 80)]
        clusters = group_boxes(boxes)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(len(clusters[0]), 3)

    def test_overlapping_padded_blocks_are_merged(self):
        # Hai cụm không gộp nhau theo proximity, nhưng bbox padded của chúng chồng lấn.
        image = Image.new("RGB", (800, 600))
        reader = FakeReader([(100, 100, 300, 120), (310, 105, 450, 125)])
        blocks = detect_blocks(image, reader)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0][1]), 2)

    def test_overlaps_cascade_into_one_block(self):
        # A chạm B, B chạm C nhưng A không chạm C -> gộp lan thành một khối.
        image = Image.new("RGB", (800, 600))
        reader = FakeReader([(100, 100, 300, 120), (306, 105, 450, 125), (460, 110, 600, 130)])
        blocks = detect_blocks(image, reader)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(len(blocks[0][1]), 3)


if __name__ == "__main__":
    unittest.main()