"""Excel: trích đủ nội dung MỌI worksheet (user hỏi 25/12/2026 với file 3
sheet Checking Ned / PierForces / PierSectionProperties).

Đường .xls cũ đi qua legacy_office (LibreOffice convert -> .xlsx) rồi vào
đúng reader này — đã kiểm chứng E2E bằng soffice thật; test dưới đây hermetic
(chỉ openpyxl). Công thức không có giá trị cache được đánh dấu rõ.
"""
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
                self.assertGreaterEqual(len(hits), 4, name)  # 1 summary + >= 3 dòng
                self.assertTrue(any("Row" in c["section_title"] for c in hits), name)
            joined = "\n".join(c["content"] for c in chunks)
            self.assertIn("Suc chiu tai doc", joined)
            self.assertIn("To hop 2", joined)
            self.assertIn("9800000000", joined)
            self.assertIn("3 worksheet", detail)
            self.assertEqual(status, "PARTIAL")

    def test_formula_without_cached_value_flagged(self):
        with TemporaryDirectory() as tmp:
            path = build_workbook(Path(tmp) / "pier.xlsx")
            chunks, _pages, detail, _status, _complete = excel_read(path, ".xlsx", None)
            formulas = [c for c in chunks if "Công thức" in c["content"]]
            self.assertEqual(len(formulas), 2)  # =SUM(B2:B3) và =B2*2
            for item in formulas:
                self.assertIn("chưa có giá trị tính được lưu trong file", item["content"])
            self.assertIn("2 công thức chưa có giá trị", detail)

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
            self.assertIn("A1: 0", joined)

    def test_empty_workbook_metadata_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.xlsx"
            wb = Workbook()
            wb.active.title = "Trong"
            wb.save(path)
            chunks, _pages, _detail, status, _complete = excel_read(path, ".xlsx", None)
            self.assertEqual(status, "METADATA_ONLY")
            self.assertIn("Rows with data: 0", chunks[0]["content"])


def build_grid_sheet(path, data_rows, repeat_header_after=None, formula=False,
                     sheet_name="PierForces"):
    """Sheet kiểu bảng kỹ thuật: R1 title, R2 tên cột, R3 đơn vị, R4+ dữ liệu.
    Mỗi dòng dữ liệu có marker duy nhất P-{i:04d} để kiểm tra không mất dòng."""
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name
    ws["A1"] = "TABLE: Pier Section Properties"
    ws["A2"], ws["B2"], ws["C2"] = "Story", "Pier", "Value"
    ws["A3"], ws["C3"] = "deg", "m"
    for i in range(data_rows):
        r = 4 + i
        ws[f"A{r}"] = "TECH L"
        ws[f"B{r}"] = f"P-{i:04d}"
        ws[f"C{r}"] = i
        if formula:
            ws[f"D{r}"] = f"=C{r}*2"
        if repeat_header_after is not None and i == repeat_header_after:
            ws[f"A{r}"], ws[f"B{r}"], ws[f"C{r}"] = "Story", "Pier", "Value"
    wb.save(path)
    return path


class ExcelBlockModeTests(unittest.TestCase):
    def test_49_content_rows_stay_row_mode(self):
        with TemporaryDirectory() as tmp:
            path = build_grid_sheet(Path(tmp) / "g.xlsx", data_rows=46)  # 3 + 46 = 49
            chunks, _pages, _detail, _status, _complete = excel_read(path, ".xlsx", None)
            titles = [c["section_title"] for c in chunks]
            self.assertTrue(any("· Row " in t for t in titles))
            self.assertFalse(any("· Rows " in t for t in titles))
            joined = "\n".join(c["content"] for c in chunks)
            self.assertIn("A4: TECH L", joined)  # toạ độ ô như hành vi cũ

    def test_50_content_rows_switch_to_block_mode(self):
        with TemporaryDirectory() as tmp:
            path = build_grid_sheet(Path(tmp) / "g.xlsx", data_rows=47)  # 3 + 47 = 50
            chunks, _pages, _detail, _status, _complete = excel_read(path, ".xlsx", None)
            titles = [c["section_title"] for c in chunks]
            self.assertTrue(any("· Rows " in t for t in titles))
            self.assertFalse(any("· Row " in t for t in titles))
            joined = "\n".join(c["content"] for c in chunks)
            self.assertIn("R1: TABLE: Pier Section Properties", joined)
            self.assertIn("R2: Story | Pier | Value", joined)
            # Tiêu đề block phải mang dải dòng thật (không được None).
            self.assertIn("Worksheet: PierForces · Rows 1-50 · Cols: Story | Pier | Value",
                          titles)

    def test_block_mode_keeps_every_row(self):
        with TemporaryDirectory() as tmp:
            path = build_grid_sheet(Path(tmp) / "g.xlsx", data_rows=120)
            chunks, _pages, _detail, status, _complete = excel_read(path, ".xlsx", None)
            self.assertLess(len(chunks), 10)  # digest + vài block, không phải 123 chunk
            self.assertEqual(status, "PARTIAL")
            joined = "\n".join(c["content"] for c in chunks)
            for i in range(120):
                self.assertIn(f"P-{i:04d}", joined)  # không mất dòng nào
            digest = chunks[0]["content"]
            self.assertIn("Rows with data: 123.", digest)  # 3 dòng đầu + 120 dòng dữ liệu
            self.assertIn("Cột (3): Story | Pier | Value", digest)
            self.assertIn("TECH L x120", digest)

    def test_repeated_header_removed_and_counted(self):
        with TemporaryDirectory() as tmp:
            path = build_grid_sheet(Path(tmp) / "g.xlsx", data_rows=100,
                                    repeat_header_after=50)
            chunks, _pages, _detail, _status, _complete = excel_read(path, ".xlsx", None)
            joined = "\n".join(c["content"] for c in chunks)
            self.assertNotIn("R54: Story", joined)  # bản lặp ở R54 bị bỏ
            self.assertIn("R2: Story | Pier | Value", joined)  # bản đầu giữ nguyên văn
            self.assertIn("Đã bỏ 1 dòng tiêu đề lặp lại.", chunks[0]["content"])

    def test_formula_pattern_dedup_in_block_mode(self):
        with TemporaryDirectory() as tmp:
            path = build_grid_sheet(Path(tmp) / "g.xlsx", data_rows=80, formula=True)
            chunks, _pages, detail, _status, _complete = excel_read(path, ".xlsx", None)
            blocks = [c for c in chunks if "· Rows" in c["section_title"]]
            joined_blocks = "\n".join(c["content"] for c in blocks)
            # Chỉ 3 ô công thức đầu được giữ nguyên văn; còn lại ô trống (giá
            # trị cache không có), pattern đã đếm trong digest.
            self.assertEqual(joined_blocks.count("=C"), 3)
            self.assertIn("Công thức: 80 ô, 1 mẫu (ví dụ =C4*2)", chunks[0]["content"])
            self.assertIn("thiếu giá trị cache: 80 ô", chunks[0]["content"])
            self.assertIn("ghi nhận 80 công thức", detail)

    def test_formula_counts_are_per_sheet(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "two.xlsx"
            wb = Workbook()
            ws1 = wb.active
            ws1.title = "CoCongThuc"
            for i in range(60):
                r = 4 + i
                ws1[f"A{r}"] = f"P-{i:04d}"
                ws1[f"B{r}"] = i
                ws1[f"C{r}"] = f"=B{r}*2"
            ws2 = wb.create_sheet("KhongCongThuc")
            for i in range(60):
                ws2[f"A{4+i}"] = f"Q-{i:04d}"
                ws2[f"B{4+i}"] = i
            wb.save(path)
            chunks, _pages, detail, _status, _complete = excel_read(path, ".xlsx", None)
            digests = {}
            for c in chunks:
                if "Rows with data:" in c["content"]:
                    digests[c["section_title"]] = c["content"]
            d1 = digests["Worksheet: CoCongThuc"]
            d2 = digests["Worksheet: KhongCongThuc"]
            self.assertIn("Công thức: 60 ô, 1 mẫu (ví dụ =B4*2)", d1)
            self.assertIn("thiếu giá trị cache: 60 ô", d1)
            self.assertNotIn("Công thức", d2)  # sheet không công thức: không bị chép số
            self.assertIn("ghi nhận 60 công thức", detail)  # tổng file vẫn đúng

    def test_cap_reported_in_digest(self):
        with TemporaryDirectory() as tmp:
            path = build_grid_sheet(Path(tmp) / "g.xlsx", data_rows=200)
            with mock.patch.object(excel_reader, "MAX_SHEET_ROWS", 60):
                chunks, _pages, _detail, _status, _complete = excel_read(path, ".xlsx", None)
            joined = "\n".join(c["content"] for c in chunks)
            digest = chunks[0]["content"]
            self.assertIn("Đạt cap 60 dòng: 143 dòng cuối chưa vào chỉ mục", digest)
            self.assertIn("P-0000", joined)   # dòng đầu còn trong chỉ mục
            self.assertNotIn("P-0199", joined)  # dòng cuối vượt cap


if __name__ == "__main__":
    unittest.main()