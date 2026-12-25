"""ACAD_TABLE: trích bảng thành chunk text qua oda_converter.

User 25/12/2026: bản vẽ CAD có ACAD_TABLE (bảng khối lượng, bảng chú giải)
trước đây bị bỏ sót vì không phải entity chữ (TEXT/MTEXT). Nay dxf_extract
thu bảng ở cả modelspace lẫn block definition (không qua bộ lọc dòng "nội
 dung thật"); read_dxf_modelspace phát chunk "Drawing table | ACAD_TABLE |
<layer>" với provenance stage cad_dxf. Fixture DXF viết tay vì ezdxf chưa
tạo được ACAD_TABLE (export là todo) — công thức đã xác minh round-trip.
"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import ezdxf

from core.converters.cad import oda_converter
from core.converters.cad.oda_converter import dxf_extract, read_dxf_modelspace


CELLS = ["STT", "Mo ta", "Khoi luong", "1", "Dao dat cuoc", "12.5"]


def build_table_dxf(path, style="r2004", layer="0", cells=None, nrows=None, ncols=None):
    """DXF tối giản chứa 1 ACAD_TABLE trong modelspace; style='r2007'
    dùng nhóm ô 301/302, mặc định r2004 dùng nhóm ô 171 + text code 1."""
    cells = CELLS if cells is None else cells
    ncols = 3 if ncols is None else ncols
    nrows = (len(cells) + ncols - 1) // ncols if nrows is None else nrows
    lines = [
        "0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1021", "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
        "0", "ACAD_TABLE", "5", "64", "330", "1",
        "100", "AcDbEntity", "8", layer, "62", "7", "6", "BYLAYER",
        "100", "AcDbBlockReference", "2", "*U64", "10", "0.0", "20", "0.0", "30", "0.0",
        "100", "AcDbTable", "280", "0",
        "91", str(nrows), "92", str(ncols),
    ]
    lines += sum([["141", "2.0"] for _ in range(nrows)], [])
    lines += sum([["142", "3.0"] for _ in range(ncols)], [])
    if style == "r2007":
        for value in cells:
            lines += ["301", "0", "302", value]
    else:
        for value in cells:
            lines += ["171", "1", "172", "0", "173", "0", "1", value]
    lines += ["0", "ENDSEC", "0", "EOF"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build_block_table_dxf(path):
    """DXF có ACAD_TABLE nằm trong block definition TABLE_BLK (không cần INSERT)."""
    lines = [
        "0", "SECTION", "2", "HEADER", "9", "$ACADVER", "1", "AC1021", "0", "ENDSEC",
        "0", "SECTION", "2", "BLOCKS",
        "0", "BLOCK", "2", "TABLE_BLK", "70", "0",
        "10", "0.0", "20", "0.0", "330", "0",
        "100", "AcDbEntity", "8", "0",
        "100", "AcDbBlockBegin", "2", "TABLE_BLK", "70", "0",
        "10", "0.0", "20", "0.0", "3", "TABLE_BLK", "1", "",
        "0", "ACAD_TABLE", "5", "65", "330", "1",
        "100", "AcDbEntity", "8", "0", "62", "7", "6", "BYLAYER",
        "100", "AcDbBlockReference", "2", "*U65", "10", "0.0", "20", "0.0", "30", "0.0",
        "100", "AcDbTable", "280", "0",
        "91", "2", "92", "2",
        "141", "2.0", "141", "2.0",
        "142", "3.0", "142", "3.0",
    ]
    for value in ["STT", "Noi dung", "1", "Beong Vach B"]:
        lines += ["171", "1", "172", "0", "173", "0", "1", value]
    lines += [
        "0", "ENDBLK", "330", "0",
        "100", "AcDbEntity", "8", "0", "100", "AcDbBlockEnd",
        "0", "ENDSEC", "0", "EOF",
    ]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class AcadTableExtractionTests(unittest.TestCase):
    def test_modelscape_table_r2004(self):
        with TemporaryDirectory() as tmp:
            dxf = build_table_dxf(Path(tmp) / "table.dxf")
            meta, _labels = dxf_extract(dxf)
            self.assertEqual(len(meta["acad_tables"]), 1)
            table = meta["acad_tables"][0]
            self.assertEqual(table["rows"], 2)
            self.assertEqual(table["columns"], 3)
            self.assertFalse(table["truncated"])
            self.assertIn("Bảng ACAD_TABLE: 2 hàng × 3 cột.", table["content"])
            self.assertIn("STT | Mo ta | Khoi luong", table["content"])
            self.assertIn("1 | Dao dat cuoc | 12.5", table["content"])

    def test_reader_emits_table_chunk(self):
        with TemporaryDirectory() as tmp:
            dxf = build_table_dxf(Path(tmp) / "table.dxf", layer="BANG_KL")
            chunks, _pages, detail, status, _complete = read_dxf_modelspace(dxf)
            table_chunks = [c for c in chunks
                            if c["section_title"].startswith("Drawing table")]
            self.assertEqual(len(table_chunks), 1)
            chunk = table_chunks[0]
            self.assertEqual(chunk["section_title"], "Drawing table | ACAD_TABLE | BANG_KL")
            self.assertEqual(chunk["provenance"]["stage"], "cad_dxf")
            self.assertEqual(chunk["provenance"]["acad_table"]["layer"], "BANG_KL")
            self.assertEqual(chunk["provenance"]["acad_table"]["rows"], 2)
            self.assertIn("Dao dat cuoc", chunk["content"])
            self.assertIn("Tables: 1 ACAD_TABLE extracted (2 rows).", detail)
            self.assertEqual(status, "PARTIAL")

    def test_r2007_301_302_variant(self):
        with TemporaryDirectory() as tmp:
            dxf = build_table_dxf(Path(tmp) / "table.dxf", style="r2007")
            meta, _labels = dxf_extract(dxf)
            self.assertEqual(len(meta["acad_tables"]), 1)
            content = meta["acad_tables"][0]["content"]
            self.assertIn("STT | Mo ta | Khoi luong", content)
            self.assertIn("1 | Dao dat cuoc | 12.5", content)

    def test_table_in_block_definition(self):
        with TemporaryDirectory() as tmp:
            dxf = build_block_table_dxf(Path(tmp) / "block_table.dxf")
            meta, _labels = dxf_extract(dxf)
            self.assertEqual(len(meta["acad_tables"]), 1)
            content = meta["acad_tables"][0]["content"]
            self.assertIn("Bảng ACAD_TABLE: 2 hàng × 2 cột.", content)
            self.assertIn("1 | Beong Vach B", content)

    def test_empty_rows_and_whitespace_cleanup(self):
        with TemporaryDirectory() as tmp:
            dxf = build_table_dxf(
                Path(tmp) / "table.dxf",
                cells=["STT", "Mo ta", "", "", "1", "Dao   dat\tcuoc"],
                nrows=3, ncols=2,
            )
            meta, _labels = dxf_extract(dxf)
            content = meta["acad_tables"][0]["content"]
            self.assertIn("STT | Mo ta", content)
            self.assertIn("1 | Dao dat cuoc", content)
            self.assertNotIn(" | |\n", content)  # dòng rỗng giữa bị bỏ

    def test_row_cap_truncates_with_note(self):
        with TemporaryDirectory() as tmp:
            dxf = build_table_dxf(Path(tmp) / "table.dxf")
            with mock.patch.object(oda_converter, "MAX_TABLE_ROWS", 1):
                meta, _labels = dxf_extract(dxf)
            content = meta["acad_tables"][0]["content"]
            self.assertIn("(bảng quá dài, đã giới hạn)", content)
            self.assertIn("STT | Mo ta | Khoi luong", content)
            self.assertNotIn("Dao dat cuoc", content)

    def test_dxf_without_tables_unchanged(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plain.dxf"
            doc = ezdxf.new()
            doc.modelspace().add_text("Label chi co chu")
            doc.saveas(path)
            meta, _labels = dxf_extract(path)
            self.assertEqual(meta["acad_tables"], [])
            chunks, _pages, detail, _status, _complete = read_dxf_modelspace(path)
            self.assertNotIn("Tables:", detail)
            self.assertFalse(any(c["section_title"].startswith("Drawing table")
                                 for c in chunks))
            self.assertTrue(any("Label chi co chu" in c["content"] for c in chunks))


if __name__ == "__main__":
    unittest.main()