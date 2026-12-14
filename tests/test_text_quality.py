import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.processing.text_correction import clean_silver


class TextQualityTests(unittest.TestCase):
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
