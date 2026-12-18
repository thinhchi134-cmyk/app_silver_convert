import unittest
from unittest.mock import Mock, patch

from PIL import Image

from core.ocr.hybrid_review import HybridReview, _supports_change
from core.ocr.ocr_router import Reading


class HybridReviewTests(unittest.TestCase):
    def test_routes_and_preserves_bbox(self):
        box = (0, 0, 220, 25)
        tess = Mock()
        tess.read.return_value = [Reading("GROUND FLOOR PLAN", .99, box)]
        hybrid = HybridReview(tess)
        rows = [dict(content=text, provenance=dict(stage="ocr", bbox=box))
                for text in ("MAT BANG TANG 2", "GROUND FLOOR PLANN", "BAC NINH HOTEL")]
        with Image.new("RGB", (220, 60)) as image, \
                patch.object(hybrid, "_vietocr", return_value=("MẶT BẰNG TẦNG 2", .99)):
            result = hybrid.review(image, rows)
        self.assertEqual([r["content"] for r in result],
                         ["MẶT BẰNG TẦNG 2", "GROUND FLOOR PLAN", "BAC NINH HOTEL"])
        self.assertTrue(all(r["provenance"]["bbox"] == box for r in result))
        self.assertEqual(tess.read.call_args.kwargs["languages"], "eng")

    def test_protects_numbers_and_existing_accents(self):
        self.assertFalse(_supports_change("MAT BANG TANG 2", "MẶT BẰNG TẦNG 3", "vie"))
        self.assertFalse(_supports_change("BỘ LÒ XÓ CUỐN", "BỘ LÒ XO CUỐN", "vie"))
        self.assertFalse(_supports_change("GROUND FLOOR PLANE", "GROUND FLOOR PLAN", "eng"))
