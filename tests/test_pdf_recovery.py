import unittest
from unittest.mock import Mock

from core.readers.pdf_reader import _ocr_candidate, _merge_native


class PdfRecovery(unittest.TestCase):
    def test_ignore_only_isolated_webdings_at_matching_position(self):
        from core.readers.pdf_reader import _clean_webdings_icon

        def spans(font, text, x=10):
            span = dict(font=font, text=text, bbox=(x, 2, 20, 12))
            return {"blocks": [{"lines": [{"spans": [span]}]}]}

        raw = "\x01 Message"
        strict = "� Message"
        page = Mock()
        icon = spans("ABC+Webdings", "\x01")
        page.get_text.side_effect = [icon, spans("ABC+Webdings", "�")]
        self.assertEqual(_clean_webdings_icon(page, raw, strict), "  Message")
        for mismatch in [spans("Arial", "�"), spans("Webdings", "�", 11)]:
            page.get_text.side_effect = [icon, mismatch]
            self.assertEqual(_clean_webdings_icon(page, raw, strict), raw)
        self.assertEqual(_clean_webdings_icon(page, raw, strict + "�"), raw)

    def test_hybrid_keeps_native_and_other_images_after_failure(self):
        import pymupdf
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from core.readers.pdf_reader import read
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "two.pdf"
            with pymupdf.open() as doc:
                page = doc.new_page()
                page.insert_text((40, 40), "Header")
                pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
                pix.clear_with(255)
                for y in (100, 300):
                    page.insert_image((50, y, 150, y+100), pixmap=pix)
                doc.new_page().insert_text((40, 40), "Text only")
                doc.save(path)
            engine = Mock()
            engine.pdf_region.side_effect = [RuntimeError("failed crop"), [
                {"content": "A1", "page_number": 1, "provenance": {"bbox": (155, 910, 185, 935)}}]]
            rows, _, detail, status, _ = read(path, ".pdf", engine)
            self.assertEqual([r["content"].strip() for r in rows], ["Header", "A1", "Text only"])
            self.assertEqual(engine.pdf_region.call_count, 2)
            engine.pdf_page.assert_not_called()
            self.assertIn("failed crop", detail)
            self.assertEqual(status, "PARTIAL")
            native = read(path, ".pdf", None)
            self.assertEqual(len(native[0]), 2)
            self.assertEqual(native[3], "SUCCESS")

    def test_image_retry_and_date(self):
        engine = Mock()
        engine.pdf_page.return_value = []
        engine.pdf_image_retry.return_value = [{"content": "Biên bản nghiệm thu công trình 26/12/2013"}]
        rows, error = _ocr_candidate(engine, Mock(), 2, "hidden", [])
        self.assertIsNone(error)
        self.assertTrue(rows[0]["provenance"]["needs_review"])
        self.assertEqual(rows[0]["page_number"], 2)

    def test_fragmented_amounts(self):
        engine = Mock()
        engine.pdf_page.return_value = [{"content":"? 3"} for _ in range(12)]
        engine.pdf_image_retry.return_value = []
        rows, error = _ocr_candidate(engine, Mock(), 1, "hidden", [])
        self.assertIsNone(rows)
        self.assertIn("Fragmented",error)

    def test_keep_separate_label(self):
        import pymupdf
        with pymupdf.open() as doc:
            page = doc.new_page()
            items = [{"content": text, "provenance":{"bbox":box,"coordinate_space":"pdf_pixels_216dpi"}}
                     for text,box in [("wrong",(0,0,60,30)),("other",(150,150,300,180))]]
            result = _merge_native(page, ([((0,0,20,10),"LABEL")],5,0),items)
            self.assertEqual([x["content"] for x in result],["LABEL","other"])
