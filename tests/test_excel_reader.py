import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from openpyxl import Workbook

from core.readers import excel_reader
from core.readers.excel_reader import read as excel_read

SHEETS = ("Checking Ned", "PierForces", "PierSectionProperties")


def build_workbook(path):
    wb = Workbook()
    ws1 = wb.active
    ws1.title = SHEETS[0]
    ws1.append(["Kiem tra trac", "Ket qua", "Nhan xet"])
    ws1.append(["Suc chiu tai doc", "OK", "Dat"])
    ws1.append(["Von lan tren", 5200, "Dat"])
    ws2 = wb.create_sheet(SHEETS[1])
    ws2.append(["Tai truong hop", "Fy kN", "Mz kNm"])
    ws2.append(["To hop 1", 1200, 3400])
    ws2.append(["To hop 2", 1500, 4100])
    ws2["E2"] = "=SUM(B2:B3)"
    ws3 = wb.create_sheet(SHEETS[2])
    ws3.append(["Thong so", "Gia tri"])
    ws3.append(["A mm2", 125000])
    ws3.append(["I mm4", 9800000000])
    ws3["C2"] = "=B2*2"
    wb.save(path)
    return path


def sheet_chunks(chunks, name):
    return [c for c in chunks if name in (c.get("section_title") or "")]


class ExcelReaderSheetCoverageTests(unittest.TestCase):
    def test_all_sheets_extracted(self):
        with TemporaryDirectory() as tmp:
            path = build_workbook(Path(tmp) / "pier.xlsx")
            chunks, _pages, detail, status, _complete = excel_read(path, ".xlsx", None)
            for name in SHEETS:
                hits = sheet_chunks(chunks, name)
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["section_title"], f"Worksheet: {name}")
            joined = "\n".join(c["content"] for c in chunks)
            self.assertIn("Suc chiu tai doc", joined)
            self.assertIn("To hop 2", joined)
            self.assertIn("9800000000", joined)
            self.assertIn("3 worksheet", detail)
            self.assertEqual(status, "PARTIAL")

    def test_formula_without_cached_value_omitted(self):
        with TemporaryDirectory() as tmp:
            path = build_workbook(Path(tmp) / "pier.xlsx")
            chunks, _pages, detail, _status, _complete = excel_read(path, ".xlsx", None)
            text = str(chunks)
            self.assertNotIn("=SUM", text + detail)
            self.assertNotIn("=B2*2", text + detail)
            self.assertNotIn("công thức", text + detail)

    def test_hidden_sheet_included(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hidden.xlsx"
            wb = Workbook()
            wb.active.title = "Visible"
            wb.active["A1"] = "du lieu chung"
            hidden = wb.create_sheet("BiAn")
            hidden.sheet_state = "hidden"
            hidden["A1"] = "noi dung sheet an"
            wb.save(path)
            chunks, _pages, _detail, _status, _complete = excel_read(path, ".xlsx", None)
            joined = "\n".join(c["content"] for c in chunks)
            self.assertIn("noi dung sheet an", joined)

    def test_zero_cell_preserved(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "zero.xlsx"
            wb = Workbook()
            wb.active.title = "So"
            wb.active["A1"] = 0
            wb.save(path)
            chunks, _pages, _detail, _status, _complete = excel_read(path, ".xlsx", None)
            joined = "\n".join(c["content"] for c in chunks)
            self.assertIn("0", joined.splitlines())

    def test_empty_workbook_metadata_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.xlsx"
            wb = Workbook()
            wb.active.title = "Trong"
            wb.save(path)
            chunks, _pages, _detail, status, _complete = excel_read(path, ".xlsx", None)
            self.assertEqual(status, "METADATA_ONLY")
            self.assertEqual([], chunks)


def build_grid_sheet(path, data_rows, repeat_header_after=None, formula=False,
                     sheet_name="PierForces"):
    """Sheet kiểu bảng kỹ thuật: R1 title, R2 tên cột, R3 đơn vị, R4+ dữ liệu.
    Mỗi dòng dữ liệu có marker duy nhất P-{i:04d} để kiểm tra giới hạn ví dụ."""
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws["A1"] = "TABLE: Pier Section Properties"
    ws["A2"], ws["B2"], ws["C2"] = "Story", "Pier", "Value"
    ws["A3"], ws["C3"] = "deg", "m"
    for i in range(data_rows):
        r = 4 + i
        if repeat_header_after is not None and i >= repeat_header_after:
            if i == repeat_header_after:
                ws.append(["Story", "Pier", "Value"])
            r += 1
        ws[f"A{r}"] = "TECH L"
        ws[f"B{r}"] = f"P-{i:04d}"
        ws[f"C{r}"] = i
        if formula:
            ws[f"D{r}"] = f"=C{r}*2"
    wb.save(path)
    return path


class DelimitedSemanticTests(unittest.TestCase):
    def read_table(self, text, ext=".csv", encoding="utf-8-sig"):
        from core.readers.registry import extract
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / ("table" + ext)
            path.write_bytes(text.encode(encoding))
            result = extract(path)
            self.assertEqual(path.read_bytes(), text.encode(encoding))
            return result

    def test_large_delimited_tables(self):
        for ext, sep in [(".csv", ","), (".csv", ";"), (".tsv", "\t")]:
            with self.subTest(ext=ext, sep=sep):
                rows = ["Báo giá", "Mã hàng|Tên hàng|Số lượng|Đơn giá"]
                rows.extend(f"VT{i}|Gạch|{i}|12500.50" for i in range(1, 1001))
                rows.append("Tổng cộng||500500|")
                chunks, pages, detail, status, complete = self.read_table(
                    "\n".join(rows).replace("|", sep), ext)
                self.assertEqual((pages, status, complete), (None, "PARTIAL", False))
                self.assertLessEqual(len(chunks), 3)
                self.assertNotIn("worksheet", detail)
                for term in ("Số lượng min=1, max=1000", "Đơn giá min=12500.50",
                             "Tổng cộng | Số lượng: 500500", "Dòng dữ liệu: 1000"):
                    self.assertIn(term, str(chunks))

    def test_quotes_padding_and_no_header(self):
        chunks, *_ = self.read_table('001,"Tấm, loại A",0\n002,"Hai\ndòng",=A2+1')
        text = "\n".join(c["content"] for c in chunks)
        self.assertIn("001 | Tấm, loại A | 0", text)
        self.assertIn("Hai\ndòng", text)
        self.assertNotIn("=A2", text)

    def test_utf16_and_empty(self):
        chunks, *_ = self.read_table("Tên\tGiá\nThép\t12,5", ".tsv", "utf-16")
        self.assertIn("Thép | 12,5", str(chunks))
        self.assertEqual(self.read_table("")[3], "METADATA_ONLY")


class ExcelSemanticTests(unittest.TestCase):
    def test_legacy_xls_uses_same_summary(self):
        import os
        import subprocess
        from core.readers.registry import extract

        office = Path("C:/Program Files/LibreOffice/program/soffice.exe")
        if not office.is_file():
            self.skipTest("Local LibreOffice required for XLS round trip")
        original = build_grid_sheet(self.path, 200)
        root = original.parent
        subprocess.run([str(office), f"-env:UserInstallation={(root / 'profile').as_uri()}",
                        "--headless", "--convert-to", "xls", "--outdir", str(root), str(original)],
                       check=True, capture_output=True, timeout=90)
        legacy = original.with_suffix(".xls")
        before = legacy.read_bytes()
        self.assertTrue(before.startswith(bytes.fromhex("D0CF11E0")))
        with mock.patch.dict(os.environ, {"SILVER_SOFFICE": str(office)}):
            chunks, pages, detail, status, complete = extract(legacy)
        self.assertEqual((pages, status, complete), (None, "PARTIAL", False))
        self.assertIn(original.stem + " ·", detail)
        self.assertIn("LibreOffice", detail)
        self.assertEqual([c["content"] for c in chunks], [c["content"] for c in extract(original)[0]])
        self.assertTrue(all(c["provenance"]["converted_from"] == ".xls" for c in chunks))
        self.assertEqual(legacy.read_bytes(), before)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "data.xlsx"

    def test_large_table(self):
        build_grid_sheet(self.path, 2000, repeat_header_after=50, formula=True)
        original = self.path.read_bytes()
        result = excel_read(self.path, ".xlsx", None)
        self.assertEqual(result, excel_read(self.path, ".xlsx", None))
        chunks, pages, detail, status, complete = result
        self.assertEqual((pages, status, complete), (None, "PARTIAL", False))
        self.assertLessEqual(len(chunks), 3)
        self.assertLessEqual(len(detail), 1500)
        self.assertTrue(all(len(c["content"]) <= 1000 for c in chunks))
        text = str(chunks)
        for term in ["Story | Pier | Value", "P-0000–P-0255, …", "Story: TECH L",
                     "Tiêu đề lặp: 1", "Dòng dữ liệu: 2000", "min=0, max=1999"]:
            self.assertIn(term, text)
        self.assertNotIn("=C4*2", text)
        self.assertNotIn("P-1999", text)
        self.assertEqual(original, self.path.read_bytes())

    def test_compact_codes(self):
        from collections import Counter
        values = Counter("P1 P3 P2 P2 P5 P007 P008 P009 DEAD DEAD LIVE".split())
        self.assertEqual(excel_reader._samples(values), "P1–P3, P5, DEAD, P007–P009, LIVE")

    def test_regions_and_late_warning(self):
        wb = Workbook()
        ws = wb.active
        ws.merge_cells("A1:C1")
        ws["A1"] = "Vật liệu"
        ws.append(["Item ID", "Length", "Status"])
        ws.append([None, "mm"])
        for i in range(300):
            ws.append([i, i + 10, "OK"])
        ws.append([300, 310, "Không đạt"])
        ws.append([])
        ws.append(["Ghi chú", "TCVN 123:2020"])
        ws["Z9000"].number_format = "0.00"
        wb.save(self.path)
        chunks, *_ = excel_read(self.path, ".xlsx", None)
        text = str(chunks)
        self.assertNotIn("A1:C304", text)
        for term in ["Không đạt", "TCVN 123:2020",
                     "Vật liệu", "Length mm min=10, max=310"]:
            self.assertIn(term, text)
        self.assertNotIn("Item ID min", text)
        self.assertNotIn("9000", text)

    def test_sheet_coverage_and_limits(self):
        wb = Workbook()
        for i in range(10):
            wb.active.cell(2*i+1, 1, str(i) * 650)
        wb.create_sheet("Other")["A1"] = "Cuối"
        wb.save(self.path)
        with mock.patch.object(excel_reader, "TARGET_MAX_CHUNKS", 2):
            chunks, _, detail, *_ = excel_read(self.path, ".xlsx", None)
        self.assertEqual(len(chunks), 2)
        self.assertIn("Cuối", str(chunks))
        self.assertIn("bỏ 9", detail)

    def summarize(self, rows):
        wb = Workbook()
        for row in rows:
            wb.active.append(row)
        wb.save(self.path)
        chunks, _, _, status, complete = excel_read(self.path, ".xlsx", None)
        self.assertEqual((status, complete), ("PARTIAL", False))
        return "\n".join(c["content"] for c in chunks)

    def test_quotation_and_sparse_totals(self):
        rows = [["Báo giá"], ["STT", "Mã hàng", "Tên hàng", "ĐVT", "Số lượng", "Đơn giá", "Thành tiền"]]
        rows += [[i, f"VT{i}", "Gạch", "viên", i, 10000, i*10000] for i in range(1, 101)]
        rows.insert(52, ["Cộng nhóm", None, None, None, None, None, 12750000])
        rows += [["VAT 10%", None, None, None, None, None, 5050000],
                 ["Tổng cộng", None, None, None, None, None, 55550000]]
        text = self.summarize(rows)
        for item in ("Dòng dữ liệu: 100.", "Đơn giá min=10000, max=10000",
                     "Thành tiền min=10000, max=1000000", "Số lượng min=1, max=100",
                     "VAT 10% | Thành tiền: 5050000", "Tổng cộng | Thành tiền: 55550000"):
            self.assertIn(item, text)
        self.assertNotIn("STT:", text)

    def test_report_and_unknown_numeric_field(self):
        rows = [["Tháng", "Khu vực", "Số đơn", "Doanh thu", "Batch ID", "Custom"]]
        rows += [[i % 12 + 1, "Nam", i, i*50000, 123000+i, 81] for i in range(1, 101)]
        rows.append(["Tổng cộng", None, 5050, 252500000])
        text = self.summarize(rows)
        for item in ("Số đơn min=1, max=100", "Doanh thu min=50000, max=5000000",
                     "Tổng cộng | Số đơn: 5050 | Doanh thu: 252500000", "Custom: 81"):
            self.assertIn(item, text)
        for name in ("Batch ID", "Tháng", "Custom"):
            self.assertNotIn(name + " min=", text)

    def test_dates_and_english_headers(self):
        from datetime import date, timedelta
        rows = [["Schedule"], ["Task ID", "Due date", "Hours", "Status"]]
        rows += [[i, date(2026, 1, 1) + timedelta(days=i), i, "Open"] for i in range(100)]
        rows.append(["Grand total", None, 4950])
        text = self.summarize(rows)
        self.assertIn("Due date min=2026-01-01", text)
        self.assertIn("max=2026-04-10", text)
        self.assertIn("Hours min=0, max=99", text)
        self.assertIn("Grand total | Hours: 4950", text)

    def test_headerless_text_and_numeric(self):
        text = self.summarize([[f"D-10-{i}", "Basement plan", "A1"] for i in range(100)])
        self.assertIn("Dòng dữ liệu: 100.", text)
        self.assertNotIn("D-10-0:", text)
        text = self.summarize([[10000+i, i*42, 12345] for i in range(100)])
        self.assertIn("10000 | 0 | 12345", text)
        self.assertNotIn("min=", text)

    def test_corrupt(self):
        from zipfile import BadZipFile
        self.path.write_bytes(b"broken")
        with self.assertRaises(BadZipFile):
            excel_read(self.path, ".xlsx", None)

    def test_saved_results(self):
        from io import BytesIO
        from zipfile import ZipFile

        wb = Workbook()
        ws = wb.active
        ws["A1"] = "Kết quả"
        ws["B4"] = "=1-1"
        ws["B5"] = "=2+3"
        ws["B6"] = "=3+4"
        data = BytesIO()
        wb.save(data)
        with ZipFile(data) as source, ZipFile(self.path, "w") as dest:
            for name in source.namelist():
                payload = source.read(name)
                if name.endswith("sheet1.xml"):
                    payload = payload.replace(b"<v></v>", b"<v>0</v>", 1)
                    payload = payload.replace(b"<v></v>", b"<v>5</v>", 1)
                dest.writestr(name, payload)
        chunks, _, detail, *_ = excel_read(self.path, ".xlsx", None)
        self.assertEqual(chunks[0]["content"].splitlines(), ["Sheet", "Kết quả", "", "0", "5"])
        self.assertNotIn("=1-1", str(chunks) + detail)
        self.assertNotIn("B4", str(chunks) + detail)

    def test_year_columns_and_totals(self):
        rows = [["Doanh thu theo năm"], ["Chi nhánh", 2024, 2025]]
        rows.extend([[f"Store {i}", i, 2*i] for i in range(100)])
        rows.append(["Tổng", 4950, 9900])
        text = self.summarize(rows)
        self.assertIn("Tổng | 2024: 4950 | 2025: 9900", text)
        self.assertIn("Dòng dữ liệu: 100.", text)

    def test_adjacent_tables_without_blank_separator(self):
        rows = [["Item ID", "Unit Price"]]
        rows.extend([[i, 1000+i] for i in range(100)])
        rows.append(["Tháng", "Doanh thu"])
        rows.extend([[1+i%12, 10000+i] for i in range(100)])
        text = self.summarize(rows)
        self.assertIn("Unit Price min=1000, max=1099", text)
        self.assertIn("Doanh thu min=10000, max=10099", text)
