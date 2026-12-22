"""Bộ lọc placement raster cho hybrid OCR (pdf_reader._hybrid_images).

Bối cảnh 22/12/2026: PDF Gantt chart thật nhét 365–694 mảnh raster li ti
(2x2–5x5pt) mỗi file; mỗi placement là một call OCR/VLM → lô 36 phút–2 giờ.
Các test khóa hành vi: lọc mảnh quá nhỏ, gộp mảnh gần nhau, cap call/trang.
"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pymupdf

from core.readers.pdf_reader import (
    HYBRID_MAX_CALLS_PER_PAGE,
    HYBRID_MIN_SIDE_PT,
    read,
)


def build_gantt_pdf(tmp, boxes):
    """PDF một trang: text native + các ảnh raster đặt tại `boxes` (x0,y0,x1,y1)."""
    path = Path(tmp) / "gantt.pdf"
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pix.clear_with(200)
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 20), "Tien do thiet ke 2015")
        for box in boxes:
            page.insert_image(box, pixmap=pix)
        doc.save(path)
    return path


class HybridPlacementFilterTests(unittest.TestCase):
    def test_tiny_placements_never_called(self):
        """120 icon 5x5pt phải bị lọc; chỉ banner 100x30pt được OCR."""
        with TemporaryDirectory() as tmp:
            tiny = [(50 + (i % 10) * 20, 100 + (i // 10) * 20,
                     55 + (i % 10) * 20, 105 + (i // 10) * 20) for i in range(120)]
            path = build_gantt_pdf(tmp, tiny + [(400, 100, 500, 130)])
            engine = Mock()
            engine.pdf_region.return_value = []
            read(path, ".pdf", engine)
            self.assertEqual(engine.pdf_region.call_count, 1)
            clip = engine.pdf_region.call_args.args[1]
            self.assertGreaterEqual(clip.width, 100 * 0.9)
            self.assertEqual(engine.pdf_region.call_count, 1)

    def test_nearby_placements_merged_into_one_call(self):
        """Hai ảnh 40x40pt cách nhau 2pt → gộp thành 1 vùng phủ cả hai."""
        with TemporaryDirectory() as tmp:
            path = build_gantt_pdf(tmp, [(100, 100, 140, 140), (142, 100, 182, 140)])
            engine = Mock()
            engine.pdf_region.return_value = []
            read(path, ".pdf", engine)
            self.assertEqual(engine.pdf_region.call_count, 1)
            clip = engine.pdf_region.call_args.args[1]
            self.assertLessEqual(clip.x0, 100)
            self.assertGreaterEqual(clip.x1, 182)

    def test_cap_limits_calls_per_page(self):
        """45 vùng trung bình trải đều → bị cap xuống HYBRID_MAX_CALLS_PER_PAGE."""
        self.assertGreater(HYBRID_MAX_CALLS_PER_PAGE, 0)
        with TemporaryDirectory() as tmp:
            boxes = [(40 + col * 55, 80 + row * 120,
                      70 + col * 55, 110 + row * 120)
                     for row in range(5) for col in range(9)]
            self.assertEqual(len(boxes), 45)
            path = build_gantt_pdf(tmp, boxes)
            engine = Mock()
            engine.pdf_region.return_value = []
            read(path, ".pdf", engine)
            self.assertEqual(engine.pdf_region.call_count, HYBRID_MAX_CALLS_PER_PAGE)

    def test_gantt_like_page_needs_no_ocr(self):
        """300 mảnh li ti như Gantt thật → 0 call OCR, vẫn SUCCESS với text native."""
        with TemporaryDirectory() as tmp:
            tiny = [(60 + (i % 20) * 15, 120 + (i // 20) * 15,
                     65 + (i % 20) * 15, 125 + (i // 20) * 15) for i in range(300)]
            path = build_gantt_pdf(tmp, tiny)
            engine = Mock()
            engine.pdf_region.return_value = []
            chunks, pages, detail, status, complete = read(path, ".pdf", engine)
            self.assertEqual(engine.pdf_region.call_count, 0)
            self.assertEqual(pages, 1)
            self.assertEqual(status, "SUCCESS")
            self.assertTrue(complete)
            self.assertNotIn("Hybrid", detail)
            self.assertTrue(any("Tien do" in c["content"] for c in chunks))

    def test_min_side_threshold_constant(self):
        self.assertEqual(HYBRID_MIN_SIDE_PT, 12.0)


if __name__ == "__main__":
    unittest.main()