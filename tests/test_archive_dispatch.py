import json
import os
import unittest
import warnings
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
            expected = [c["content"].strip() for c in extract(path, ocr)[0]]
            self.assertTrue(expected, path)
            self.assertEqual(expected, [c["content"].strip() for c in chunks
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

    def test_revisions_and_exact_copies_across_nested_zip(self):
        nested = self.root / "inner.zip"
        with ZipFile(nested, "w") as z:
            z.writestr("Final.csv", "Part,Price\nA,101")
        with ZipFile(self.zip, "w") as z:
            z.writestr("Rev1/Price.csv", "Part,Price\nA,101")
            z.writestr("Rev2/Price.csv", "Part,Price\nA,102")
            z.write(nested, nested.name)
        from core.readers.registry import READERS
        reader = Mock(wraps=READERS[".csv"])
        progress = {"archives": {}, "files": {}}
        with patch.dict(READERS, {".csv": reader}):
            chunks, _, detail, status, complete = extract(self.zip, archive_progress=progress)
            self.assertEqual(reader.call_count, 2)
            self.assertEqual(extract(self.zip, archive_progress=progress)[0], [])
            self.assertEqual(reader.call_count, 2)
        self.assertEqual((status, complete), ("PARTIAL", False))
        content = {c["provenance"]["archive_member"]: c["content"] for c in chunks}
        self.assertIn("101", content["Rev1/Price.csv"])
        self.assertIn("102", content["Rev2/Price.csv"])
        self.assertIn("Rev1/Price.csv", content["inner.zip!/Final.csv"])
        self.assertEqual(progress["archives"][""], "SUMMARIZED")

    def test_identical_path_different_bytes(self):
        with warnings.catch_warnings(), ZipFile(self.zip, "w") as z:
            warnings.simplefilter("ignore", UserWarning)
            z.writestr("same.txt", "Revision one")
            z.writestr("same.txt", "Revision two")
        chunks = extract(self.zip)[0]
        self.assertEqual(len({c["provenance"]["archive_member"] for c in chunks}), 2)
        self.assertIn("Revision one", str(chunks))
        self.assertIn("Revision two", str(chunks))

    def test_adaptive_log_and_retry_only_failure(self):
        with ZipFile(self.zip, "w") as z:
            z.writestr("app.log", "2026-12-28 10:00:00 INFO started\n" * 5000 +
                       "2026-12-28 10:00:01 ERROR export failed\n")
            z.writestr("test.csv", "name,price\nA,123")
        progress = {"archives": {}, "files": {}}
        with patch.dict("core.readers.registry.READERS", {".csv": Mock(side_effect=ValueError("bad"))}):
            chunks = extract(self.zip, archive_progress=progress)[0]
        self.assertLess(len(chunks), 12)
        self.assertIn("export failed", str(chunks))
        self.assertIn("text_adaptive", str(chunks))
        self.assertEqual(progress["files"]["test.csv"], "INCOMPLETE")
        self.assertFalse(progress["archives"][""])
        retry = extract(self.zip, archive_progress=progress)
        self.assertEqual({c["provenance"]["archive_member"] for c in retry[0]}, {"test.csv"})
        self.assertFalse(retry[4])
        self.assertEqual(progress["archives"][""], "SUMMARIZED")

    def test_budget_preserves_representative_content(self):
        with ZipFile(self.zip, "w") as z:
            z.writestr("huge.json", "A" * 50000)
            z.writestr("small.csv", "name,price\nB,123")
        with patch.dict(os.environ, SILVER_ARCHIVE_JSON_BYTES="4096"):
            chunks, _, detail, status, complete = extract(self.zip)
        self.assertLessEqual(len(json.dumps(chunks, ensure_ascii=False).encode()), 4096)
        self.assertEqual({c["provenance"]["archive_member"] for c in chunks}, {"huge.json", "small.csv"})
        self.assertIn("4096", detail)
        self.assertEqual((status, complete), ("PARTIAL", False))
