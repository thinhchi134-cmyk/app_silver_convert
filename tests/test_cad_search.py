import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import ezdxf
from core.converters.cad.oda_converter import read_dxf_modelspace
from core.processing.text_correction import clean_silver


class CadSearchTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def clean(self, name, chunks):
        path = self.root / "out.jsonl"
        row = dict(file_name=name, status="PARTIAL", derived_extraction=[{"metadata": {"proxy_classes": [123]}}],
                   chunks=chunks)
        path.write_text(json.dumps(row) + "\n", encoding="utf8")
        report = clean_silver(path, model="must-not-run")
        self.assertEqual(report["calls"], 0)
        return json.loads(path.read_bytes())

    def test_model_paper_title_and_unused_blocks(self):
        doc = ezdxf.new(setup=True)
        doc.modelspace().add_text("MAËT BAÈNG")
        doc.modelspace().add_text("1000")
        doc.modelspace().add_text("DIM_NOISE", dxfattribs={"layer": "A-DIM"})
        doc.modelspace().add_linear_dim(base=(0, 5), p1=(0, 0), p2=(5, 0), text="DIM_IGNORE").render()
        unused = doc.blocks.new("unused")
        for i in range(10):
            unused.add_text(f"OLD_TEXT_{i}")
        block = doc.blocks.new("frame")
        block.add_attdef("DRAWING_TITLE", (0, 0))
        block.add_attdef("VIEWNAME", (0, 1))
        block.add_text("Khung tên")
        doc.layouts.rename("Layout1", "A1 - Tầng 2")
        layout = doc.layouts.get("A1 - Tầng 2")
        layout.add_blockref("frame", (0, 0)).add_auto_attribs(
            {"DRAWING_TITLE": "KẾT CẤU SÀN", "VIEWNAME": "Mặt cắt A-A"})
        path = self.root / "frame.dxf"
        doc.saveas(path)
        chunks = read_dxf_modelspace(path, source_format="DWG")[0]
        for ext in (".dwg", ".bak"):
            result = self.clean("frame" + ext, chunks)
            sections = {c["section_title"]: c["content"] for c in result["chunks"]}
            self.assertEqual(sections["Layout"], "A1 - Tầng 2")
            self.assertEqual(sections["Tên bản vẽ"], "KẾT CẤU SÀN")
            self.assertEqual(sections["Tên khung nhìn"], "Mặt cắt A-A")
            self.assertIn("MẶT BẰNG", str(sections))
            self.assertIn("Khung tên", str(sections))
            for noise in ("OLD_TEXT", "DIM_", "1000", "proxy_classes"):
                self.assertNotIn(noise, str(result))

    def test_remove_proxy_and_only_bad_tokens(self):
        result = self.clean("test.dwg", [
            dict(content="metadata", provenance={"stage": "cad_proxy_inventory"}),
            dict(content="ĐÈN ÂM TRẦN\nHợp lệ B�N Ø16a200\n北京建筑\nB£N\nĐÈN ÂM TRẦN",
                 provenance={"stage": "cad_dxf", "cad_font": {"font": "missing.shx"}})])
        self.assertNotIn("derived_extraction", result)
        self.assertEqual(result["chunks"][0]["content"], "ĐÈN ÂM TRẦN\nHợp lệ Ø16a200\n北京建筑")
        self.assertEqual(len(result["chunks"]), 1)

    def test_archive_preserves_distinct_drawings(self):
        chunks = [dict(content="CHI TIẾT", provenance={"archive_member": f"{n}/A.dwg",
                       "member_extension": ".dwg", "stage": "cad_dxf"}) for n in (1, 2)]
        result = self.clean("batch.zip", chunks)
        self.assertEqual(len(result["chunks"]), 2)
        self.assertEqual(result["chunks"][1]["provenance"]["archive_member"], "2/A.dwg")

