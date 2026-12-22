import json
import sqlite3
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from core.ocr.ocr_router import Reading
from core.readers.pdf_document import _document
from core.readers.pdf_reader import read
from core.processing.ocr_review import export_aero_search, filter_aero_filled
from pipeline.silver_transfer.search_silver import main


class DocumentScanTests(unittest.TestCase):
    def test_viet_compare(self):
        from core.readers.pdf_document import _compare_line
        def line(text):
            return Reading(text, .91, (0, 0, 100, 20))
        alt = line("Khảo sát địa chất")
        self.assertEqual(_compare_line(line("Khao sat dia chat"), alt), ("accepted", alt.text))
        self.assertIsNone(_compare_line(line("Khao sat dia chat 12"), alt))
        self.assertIsNone(_compare_line(line("Khao sat dia chat"), line("Khảo sát địa chất khác")))
        self.assertEqual(_compare_line(line("mẫu được bọc kín"), line("mẫu được bọc kin"),
                                       line("mẫu được bọc kín")), ("accepted", "mẫu được bọc kín"))

    @patch.dict("os.environ", SILVER_AERO_SCAN_FAST="1")
    def test_fast_route_and_fallback(self):
        from core.readers.pdf_reader import _ocr_candidate
        from unittest.mock import Mock
        page = SimpleNamespace(rect=SimpleNamespace(width=1190, height=842), number=0)
        ocr = SimpleNamespace(flags=SimpleNamespace(enabled=True), pdf_page=Mock(return_value=[]))
        row = dict(content="Khảo sát địa chất công trình")
        with patch("core.readers.pdf_document.supplement_scan", side_effect=[[row], None]):
            rows, _ = _ocr_candidate(ocr, page, 1, "", [])
            self.assertEqual(rows[0]["provenance"]["pdf_text_method"], "ocr_scan_fast")
            ocr.pdf_page.assert_not_called()
            _ocr_candidate(ocr, page, 1, "", [])
            ocr.pdf_page.assert_called_once_with(page)

    def test_sparse_drawing_is_not_prose(self):
        labels = [Reading("KÍCH THƯỚC", .98, (0, y, 80, y+12)) for y in range(0, 180, 20)]
        self.assertFalse(_document(labels, 600))

    def test_full_page_and_search(self):
        import pymupdf

        lines = ["Văn bản này có nhiều dòng nội dung",
                 "Điều chỉnh thiết kế hồ sơ dự án",
                 "Hồ sơ được phê duyệt ngày 17/3/2016",
                 "Công ty xây dựng nhận công văn"]
        def readings(k):
            for i, line in enumerate(lines):
                if k == 4 and i == 2:
                    line = line.replace("2016", "2018")
                yield Reading(line, .95, tuple(k*v for v in (10, 20+i*20, 285, 32+i*20)))

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            pdf = raw / "scan.pdf"
            with pymupdf.open() as doc:
                doc.new_page(width=300, height=400)
                doc.save(pdf)
            ocr = SimpleNamespace(flags=SimpleNamespace(enabled=True), no_marks=True,
                                  pdf_page=lambda page: [])
            with patch("core.ocr.tesseract_engine.find_tesseract", return_value="fake"), \
                    patch("core.ocr.tesseract_engine.TesseractReader") as engine:
                engine.return_value.name = "tesseract"
                engine.return_value.read.side_effect = [readings(3), readings(4)]
                chunks, _, _, status, complete = read(pdf, ".pdf", ocr)
            self.assertEqual((status, complete), ("PARTIAL", False))
            self.assertEqual(len(chunks), 4)
            self.assertEqual(chunks[2]["provenance"]["aero"]["state"], "searchable")
            self.assertEqual(chunks[1]["content_no_marks"], "Dieu chinh thiet ke ho so du an")
            base = root / "silver_base.jsonl"
            filled = root / "silver_filled.jsonl"
            base.write_text(json.dumps(dict(file_name=pdf.name, document_id="d",
                                            version_id="v", chunks=chunks)))
            filled.write_bytes(base.read_bytes())
            search = export_aero_search(base)
            filter_aero_filled(filled)
            self.assertEqual(len(json.loads(filled.read_text("utf8"))["chunks"]), 3)
            with redirect_stdout(StringIO()):
                main(["build", "--silver", str(filled), "--raw-root", str(raw),
                      "--out", str(root / "index"), "--aero-search", str(search)])
            with closing(sqlite3.connect(root / "index/search.sqlite")) as db:
                self.assertEqual(db.execute("select count(*) from chunks").fetchone()[0], 4)
                self.assertEqual(db.execute("select count(*) from chunks where state='searchable'").fetchone()[0], 1)
