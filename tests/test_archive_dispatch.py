import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from zipfile import ZipFile

from core.readers.registry import extract


class ZipDispatch(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.zip = self.root / "batch.zip"

    def test_same_content(self):
        import fitz
        from openpyxl import Workbook
        from PIL import Image

        (self.root / "note.txt").write_text("Sample document")
        (self.root / "data.csv").write_text("name,value\nArea,123")
        book = Workbook()
        book.active.append(["Area", 123])
        book.save(self.root / "sheet.xlsx")
        with fitz.open() as doc:
            doc.new_page().insert_text((60, 60), "Sample document text " * 4)
            doc.save(self.root / "test.pdf")
        Image.new("RGB", (30, 30)).save(self.root / "photo.JPG")
        ocr = Mock()
        ocr.image.return_value = [{"content": "Photo text"}]
        files = list(self.root.iterdir())
        with ZipFile(self.zip, "w") as z:
            for path in files:
                z.write(path, "folder/" + path.name)
        chunks, _, detail, *_ = extract(self.zip, ocr)
        for path in files:
            expected = [c["content"] for c in extract(path, ocr)[0]]
            self.assertTrue(expected, path)
            self.assertEqual(expected, [c["content"] for c in chunks
                if c["provenance"]["archive_member"] == "folder/" + path.name], detail)

    def test_retry_etabs(self):
        with ZipFile(self.zip, "w") as z:
            z.writestr("model.T3", b"abc")
            z.writestr("model.log", "Program ETABS Version 21.0")
        progress = {"archives": {}, "files": {"model.log": "COMPLETE"}}
        result = extract(self.zip, archive_progress=progress)
        self.assertIn("ETABS 21.0", result[2])
        self.assertFalse(result[0])

    def test_nested_cad(self):
        inner = self.root / "inner.zip"
        with ZipFile(inner, "w") as z:
            z.writestr("a.DWG", b"AC1027")
        with ZipFile(self.zip, "w") as z:
            z.write(inner, inner.name)
            z.writestr("../outside.txt", "unsafe")
        with patch("core.converters.cad.oda_converter.read_dwg_modelspace",
                   return_value=([{"content": "CAD"}], None, "", "SUCCESS", True)) as read:
            chunks, _, detail, *_ = extract(self.zip, oda_path="oda", archive_temp_dir=self.root)
        self.assertIn("unsafe", detail)
        self.assertEqual(len(chunks), 1, detail)
        self.assertEqual(read.call_args.args[1], "oda")
        self.assertEqual(chunks[0]["provenance"]["archive_member"], "inner.zip!/a.DWG")
        self.assertEqual(chunks[0]["provenance"]["member_extension"], ".dwg")
        self.assertFalse(read.call_args.args[0].exists())
