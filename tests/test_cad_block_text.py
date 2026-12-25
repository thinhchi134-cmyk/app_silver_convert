"""Trích text CAD: quét block definition + paper space kèm bộ lọc nội dung.

Yêu cầu user 25/12/2026: khung tiêu đề thường nằm trong block definition
(không ở trực tiếp modelspace) — dxf_extract phải bắt được block có "nội
dung thật" và lọc bỏ block tag/ký hiệu/kích thước. Logic sửa font giữ
nguyên; chunk không sửa được font được font_repair đánh dấu [unresolved]
(xem tests/test_font_agents.py). File .bak đi qua đúng đường này
(backup_reader.read_bak -> read_dwg_modelspace).
"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf

from core.converters.cad.oda_converter import (
    dxf_extract,
    read_dxf_modelspace,
)


def make_frame_dxf(path: Path) -> Path:
    """DXF: nhãn modelspace + block tiêu đề nhiều dòng thật + 2 block rác."""
    doc = ezdxf.new()
    msp = doc.modelspace()
    msp.add_text("MSpace label", dxfattribs={"style": "Standard"})
    title = doc.blocks.new("TITLE_BLOCK")
    for text in ("CONG TY CO PHAN SONG MAI", "DU AN E.TOWN CENTRAL",
                 "CHU DAU TU:", "TEN BAN VE:", "MAT BANG TONG THE",
                 "THIET KE KIEN TRUC"):
        title.add_text(text, dxfattribs={"style": "Standard"})
    tag = doc.blocks.new("Tag - Metric")
    tag.add_text("TAGNUMBER", dxfattribs={"style": "Standard"})
    elev = doc.blocks.new("Elevation - Metric")
    elev.add_text("1", dxfattribs={"style": "Standard"})
    elev.add_text("101", dxfattribs={"style": "Standard"})
    doc.saveas(path)
    return path


class CadBlockTextTests(unittest.TestCase):
    def test_meaningful_block_kept_junk_blocks_filtered(self):
        with TemporaryDirectory() as tmp:
            dxf = make_frame_dxf(Path(tmp) / "frame.dxf")
            meta, _labels = dxf_extract(dxf)
            joined = "\n".join(seg["content"] for seg in meta["text_segments"])
            self.assertIn("MSpace label", joined)  # lượt modelspace giữ nguyên
            self.assertIn("CONG TY CO PHAN SONG MAI", joined)
            self.assertIn("THIET KE KIEN TRUC", joined)
            self.assertNotIn("TAGNUMBER", joined)  # block tag một dòng
            self.assertNotIn("101", joined)        # block kích thước số
            self.assertEqual(meta["block_text_blocks"], ["TITLE_BLOCK"])

    def test_reader_emits_chunks_with_cad_provenance(self):
        with TemporaryDirectory() as tmp:
            dxf = make_frame_dxf(Path(tmp) / "frame.dxf")
            chunks, _pages, detail, _status, _complete = read_dxf_modelspace(dxf)
            self.assertTrue(chunks)
            joined = "\n".join(chunk["content"] for chunk in chunks)
            self.assertIn("CONG TY CO PHAN SONG MAI", joined)
            self.assertNotIn("TAGNUMBER", joined)
            for chunk in chunks:
                self.assertEqual(chunk["provenance"]["stage"], "cad_dxf")
            self.assertTrue(any(chunk["provenance"].get("cad_font")
                                for chunk in chunks))
            self.assertIn("Block text:", detail)


if __name__ == "__main__":
    unittest.main()