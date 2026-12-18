import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.processing.text_correction import (clean_silver, _dictionary_suggestions,
                                            _source_repair, _safe_change, _has_legacy_cad_glyphs)


class TextQualityTests(unittest.TestCase):
    def test_cad_font_runs_and_number_boundaries(self):
        from core.processing.text_correction import _cad_recover
        for title, raw, expected in [
            ("font=VHELVEN.TTF", "TÆ LEÄ: 1/100\nHOÀ SÔ\nÑÔN VÒ\nPHÖÔNG", "TỈ LỆ: 1/100\nHỒ SƠ\nĐƠN VỊ\nPHƯƠNG"),
            ("font=vn_vni.shx", "DAﾀM 2B1(220X400)", "DẦM 2B1(220X400)"),
            ("font=VHARIALN.TTF", "mÆt b»ng kÕt cÊu mãng", "mặt bằng kết cấu móng"),
            ("font=VAVON.TTF", "THÖÛA ÑAÁT 443,TÔØ BÑ SOÁ 56", "THỬA ĐẤT 443,TỜ BĐ SỐ 56"),
            ("font=VAVON.TTF", "THOÁT NƯỚC 3,5m Ø12 HOÀNG", "THOÁT NƯỚC 3,5m Ø12 HOÀNG"),
            ("font=VAVON.TTF", "TÆ LEÄ:1/10", "TỈ LỆ:1/10"),
            ("font=VAVON.TTF", "Ra=120 KPa. MÖÏC NÖÔÙC NGAÀM -1.500m", "Ra=120 KPa. MỰC NƯỚC NGẦM -1.500m"),
        ]:
            self.assertEqual(_cad_recover(raw, title), expected)
            self.assertEqual(_cad_recover(expected, title), expected)

    def test_cad_legacy_runs(self):
        from core.processing.text_correction import _cad_recover
        for source, expected in (
            ("CHIE/M/FU DA/FI (m)", "CHIỀU DÀI (m)"),
            ("/D/}/F/{NG KI/SNH <=18", "ĐƯỜNG KÍNH <=18"),
            ("THEﾙP SAﾘN CAﾛI TAﾏO THANG MAﾙY TAﾀNG 2", "THÉP SÀN CẢI TẠO THANG MÁY TẦNG 2"),
            ("OÁNG CAÁP NÖÔÙC\nDAÀM SAØN 4Ø25", "ỐNG CẤP NƯỚC\nDẦM SÀN 4Ø25"),
            ("HOÀNG DIỆU\nTHOÁT NƯỚC\nM = F × L", "HOÀNG DIỆU\nTHOÁT NƯỚC\nM = F × L"),
        ):
            self.assertEqual(_cad_recover(source, "vn_vni.shx"), expected)
            self.assertEqual(_cad_recover(expected, "vn_vni.shx"), expected)

    def test_unicode_export_and_mixed_sources(self):
        import unicodedata
        decomposed = unicodedata.normalize("NFD", "Tầng một")
        cases = [
            ("a.rvt", decomposed, "Tầng một"),
            ("a.xls", "Coâng ty coå phaàn", "Công ty cổ phần"),
            ("a.dwg", "MAËT BAÈNG BOÁ TRÍ NOÄI THAÁT", "MẶT BẰNG BỐ TRÍ NỘI THẤT"),
            ("a.doc", "C«ng tr×nh", "Công trình"),
            ("a.pdf", "MÆT B»NG", "MẶT BẰNG"),
            ("a.txt", "M = F × L", "M = F × L"),
            ("a.zip", "THAÏCH CAO DAØY 10MM", "THẠCH CAO DÀY 10MM"),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "silver_filled.jsonl"
            with path.open("w", encoding="utf8") as stream:
                for name, raw, _ in cases:
                    print(json.dumps(dict(file_name=name, file_path=decomposed,
                                          chunks=[dict(content=raw)], keywords=[decomposed])), file=stream)
            clean_silver(path)
            for row, (_, _, expected) in zip(path.read_text(encoding="utf8").splitlines(), cases, strict=True):
                record = json.loads(row)
                self.assertEqual(record["chunks"][0]["content"], expected)
                self.assertEqual(record["file_path"], decomposed)
                self.assertEqual(record["keywords"], ["Tầng một"])
            self.assertEqual(clean_silver(path)["changed"], 0)

    def test_embedded_font_cache_uses_font_bytes(self):
        from unittest.mock import patch
        from core.readers.pdf_glyphs import _cached_chars
        with TemporaryDirectory() as folder, patch.dict("os.environ", SILVER_FONT_CACHE=folder), \
                patch("core.readers.pdf_glyphs._font_chars", side_effect=[{1: "Á"}, {1: "B"}]) as read:
            self.assertEqual(_cached_chars(b"first", "Subset", {1}), {1: "Á"})
            self.assertEqual(_cached_chars(b"first", "Subset", {1}), {1: "Á"})
            self.assertEqual(_cached_chars(b"second", "Subset", {1}), {1: "B"})
            self.assertEqual(read.call_count, 2)

    def test_overlapping_dictionary(self):
        for text, target in (("BÊ TÔNG CÔT THÉP", "CỐT THÉP"), ("Chù dâu tu", "CHỦ ĐẦU TƯ"),
                             ("CÔNG TY CÓ PHN", "CÔNG TY CỔ PHẦN"), ("RAY NHM TRN", "RAY NHÔM TRÊN")):
            items = _dictionary_suggestions(text)
            self.assertIn(target, [item["candidate"] for item in items])
            for item in items:
                self.assertEqual(item["raw"], text[item["start"]:item["end"]])
        for text in ("CÔT\nTHÉP", "CÔT. THÉP", "CÔT D16 THÉP"):
            self.assertNotIn("CỐT THÉP", [x["candidate"] for x in _dictionary_suggestions(text)])

    def test_mixed_runs(self):
        for word in ("PHOØNG", "TRAÀN"):
            self.assertTrue(_has_legacy_cad_glyphs(word))
        for word in ("Ø12", "ĐÈN", "TẦNG"):
            self.assertFalse(_has_legacy_cad_glyphs(word))
        for text, meta, expected in (
            ("MAËT BAÈNG CÃ´ng ty Coâng trình", {}, "MẶT BẰNG Công ty Công trình"),
            ("Coâng ty coå phaàn ĐÈN Ø12", {"verified_encoding": "vni"}, "Công ty cổ phần ĐÈN Ø12"),
            ("TRAÀN BTCT", {"stage": "cad_dxf"}, "TRẦN BTCT"),
        ):
            self.assertEqual(_source_repair(text, meta)[0], expected)
            self.assertEqual(_source_repair(expected, meta)[0], expected)

    def test_technical_guards(self):
        for a, b in (("3500 mm", "3500 cm"), ("20 m²", "20 m³"), ("A + B", "A - B"),
                     ("D16", "D18"), ("Chủ đầu tư", "Chủ doanh nghiệp"),
                     ("A 1\nB 2", "B 1\nA 2"), ("M = F × L", "M = L × F"),
                     ("Chiều cao 10", "Chiều rộng 10"), ("100 MPa", "100 kPa")):
            self.assertFalse(_safe_change(a, b, False), (a, b))
        self.assertTrue(_safe_change("SÀN HIN HÜU DÀY 100mm", "SÀN HIỆN HỮU DÀY 100mm", False))

    def test_missing_font_remains_unresolved(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.jsonl"
            meta = dict(stage="cad_dxf", cad_font=dict(font="missing.shx", font_available=False))
            row = dict(file_name="test.dwg", chunks=[dict(content="ABC", provenance=meta)])
            path.write_text(json.dumps(row) + "\n", encoding="utf8")
            self.assertEqual(clean_silver(path)["unresolved"], 1)
    def test_mixed_encoding_and_protected_fields(self):
        cases = [
            ("a.dwg", "%%C16a200 %%P0.5 90%%D", "Ø16a200 ±0.5 90°", {"stage": "cad_dxf"}),
            ("a.pdf", "K t q ả tín  toán", "Kết quả tính toán", {"stage": "pdf_text"}),
            ("a.pdf", "k t quả  ính  oán như  au:", "kết quả tính toán như sau:", {"stage": "pdf_text"}),
            ("a.jpg", "Ca đi 2 - 3 cánh :", "Cửa đi 2 - 3 cánh :",
             {"stage": "ocr", "coordinate_space": "image_pixels"}),
            ("a.jpg", "Ca đi làm", None, {"stage": "ocr", "coordinate_space": "image_pixels"}),
            ("a.doc", "TAÛI TROÏNG GIOÙ\nTải gió tĩnh", "TẢI TRỌNG GIÓ\nTải gió tĩnh", {}),
            ("a.xlsm", "B77: Ñoä saâu\nC77: =SUM(A1:A20)", "B77: Độ sâu\nC77: =SUM(A1:A20)", {}),
            ("a.rar", "THUYEÁT MINH D16a200", "THUYẾT MINH D16a200", {}),
            ("a.pdf", "BiӇu ÿӗ tѭѫng tác", "Biểu đồ tương tác", {}),
            ("a.dwg", "MẶT BẰNG 4Ø25", None, {"verified_encoding": "vni"}),
            ("a.dwg", "MAËT BAÈNG", None, {"stage": "cad_proxy_inventory"}),
            ("a.dwg", "TOA/FN BO/M/J", None, {"stage": "cad_dxf",
             "cad_font": {"font": "unknown.shx", "font_available": False}}),
            ("a.jpg", "RAY NHM TRN", None, {"stage": "ocr", "coordinate_space": "image_pixels"}),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.jsonl"
            with path.open("w", encoding="utf8") as stream:
                for name, raw, _, provenance in cases:
                    row = {"file_name": name, "chunks": [{"content": raw, "provenance": provenance}]}
                    stream.write(json.dumps(row) + "\n")
            summary = clean_silver(path)
            self.assertEqual(summary["fonts_to_review"]["unknown.shx"], 1)
            for _ in range(2):
                rows = path.read_text(encoding="utf8").splitlines()
                for line, (_, raw, expected, _) in zip(rows, cases, strict=True):
                    self.assertEqual(json.loads(line)["chunks"][0]["content"], expected or raw)
                clean_silver(path)
