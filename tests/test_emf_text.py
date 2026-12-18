import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
from core.ocr.emf_text import native_lines
from core.ocr.ocr_router import Reading
from core.ocr.vietnamese_retry import review


class ImageReviewTests(unittest.TestCase):
    def test_table_label_never_imports_amount(self):
        from core.ocr.content_review import table_labels
        row = {"content": "Ca đi 1 cánh :", "provenance": {"bbox": (0, 0, 130, 20)}}
        line = Reading("Cửa đi 1 cánh : 480.000 đ", .98, (1, 1, 300, 19))
        malformed = Reading("Cửa đi 1 cánh : 1480.000 đ", .98, line.box)
        self.assertEqual(table_labels([row], [malformed]), [row])
        self.assertEqual(table_labels([row], [line])[0]["content"], "Cửa đi 1 cánh :")
        wrong = Reading("Cửa đi 2 cánh : 480.000 đ", .98, line.box)
        self.assertEqual(table_labels([row], [wrong]), [row])

    def test_unicode_and_invalid_offsets(self):
        data = bytearray(88 + 80 + 20)
        struct.pack_into("<II", data, 0, 1, 88)
        data[40:44] = b" EMF"
        struct.pack_into("<I", data, 48, len(data))
        struct.pack_into("<II", data, 88, 84, 80)
        struct.pack_into("<II", data, 132, 2, 76)
        data[164:168] = "Độ".encode("utf-16-le")
        struct.pack_into("<II", data, 168, 14, 20)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "chart.emf"
            path.write_bytes(data)
            self.assertEqual(native_lines(path)[0]["content"], "Độ")
            for offset, value in [(140, 16), (136, 1000), (92, 0)]:
                broken = data.copy()
                struct.pack_into("<I", broken, offset, value)
                path.write_bytes(broken)
                self.assertEqual(native_lines(path), [])

    def test_recheck_cannot_change_digits(self):
        box = (0, 0, 160, 24)
        row = {"content": "Ca đi 1 cánh", "provenance": {"bbox": box}}
        engine = Mock(languages="vie")
        engine.read.return_value = [Reading("Cửa đi 2 cánh", .99, box)]
        self.assertEqual(review(Image.new("RGB", (160,24)), [row], engine, []), [row])
