"""RVT reader: chỉ metadata + tên vật liệu dedup (quyết định user 25/12/2026).

Dump phần tử (Wall/Framing chỉ có ID số, Material kèm màu/transparency) từng
sinh ~60 chunk rác không phục vụ search; record giờ tối đa 2 chunk.
"""
import sys
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.converters.revit import revit_reader


class FakeRevitFile:
    def __init__(self, path, max_file_bytes=0):
        self.path = path

    def metadata(self, redact=True):
        return {"title": "HB-Block B_Central_CD", "revit_version": "2014",
                "build": "20130308_1515(x64)", "last_saved": "2015-05-27T16:03:03Z",
                "workshared": True, "locale": "ENU"}

    def element_counts(self):
        return {"total": 5, "by_class": {"Material": 4, "Wall": 1}}

    def decoded_elements(self):
        return [
            {"id": 529, "class_name": "Material",
             "typed": {"name": "Gypsum Wall Board", "color": 16382457,
                       "transparency": 0.0}},
            {"id": 699, "class_name": "Material",
             "typed": {"name": "Roofing, EPDM Membrane"}},
            {"id": 700, "class_name": "Material",
             "typed": {"name": "roofing, epdm membrane"}},
            {"id": 183827, "class_name": "Material",
             "typed": {"name": "Render Material 82-103-165"}},
            {"id": 333476, "class_name": "Wall",
             "typed": {"base_level_id": 222718, "type_id": 227855}},
        ]

    def unread_streams(self):
        return []

    def schedule_csv(self, kind="elements"):
        return ""

    def schema_summary(self):
        return {"classes": 3336, "fields": 9441}


def _fake_rvt(module_class):
    module = types.ModuleType("rvt")
    module.RevitFile = module_class
    return module


class RevitMaterialNamesTests(unittest.TestCase):
    def _read(self, root: Path, module_class=FakeRevitFile):
        pdf = root / "model.rvt"
        pdf.write_bytes(b"fake rvt binary")
        with patch.dict(sys.modules, {"rvt": _fake_rvt(module_class)}):
            return revit_reader.read(pdf)

    def test_metadata_plus_single_material_names_chunk(self):
        with TemporaryDirectory() as tmp:
            chunks, _, summary, status, complete = self._read(Path(tmp))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["section_title"], "Revit model metadata")
        self.assertEqual(chunks[1]["section_title"], "Revit material names")
        self.assertEqual(chunks[1]["chunk_no"], 2)
        content = chunks[1]["content"]
        self.assertIn("Gypsum Wall Board", content)
        self.assertIn("Roofing, EPDM Membrane", content)
        # Dedup không phân biệt hoa thường; tên auto-sinh bị lọc.
        self.assertEqual(content.count("EPDM"), 1)
        self.assertNotIn("Render Material", content)
        # Dump phần tử không bao giờ vào record: không ID, không màu, không typed.
        for needle in ("element_id", "typed.", "222718", "color", "transparency",
                       "Phần tử Revit"):
            self.assertNotIn(needle, content)
        self.assertIn("2 tên", content)
        self.assertIn("lọc 1 tên auto-sinh", content)
        self.assertEqual(status, "SUCCESS")
        self.assertTrue(complete)
        # Detail phải chứa "Revit" (proposed_labels gắn nhãn APP_REVIT theo detail).
        self.assertIn("2 tên vật liệu", summary)
        self.assertNotIn("phần tử bằng decoded", summary)
        self.assertIn("Revit", summary)
        self.assertIn("không phục vụ tìm kiếm", summary)

    def test_metadata_chunk_contents(self):
        with TemporaryDirectory() as tmp:
            chunks, _, _, _, _ = self._read(Path(tmp))
        meta = chunks[0]["content"]
        self.assertIn("Mô hình Revit: HB-Block B_Central_CD", meta)
        self.assertIn("Phiên bản Revit: 2014", meta)
        self.assertIn("Lưu lần cuối: 2015-05-27T16:03:03Z", meta)
        self.assertIn("Số lượng theo lớp: Material: 4, Wall: 1", meta)

    def test_elements_without_material_names(self):
        class WallsOnly(FakeRevitFile):
            def decoded_elements(self):
                return [{"id": 1, "class_name": "Wall",
                         "typed": {"base_level_id": 10, "type_id": 20}}]

            def element_counts(self):
                return {"total": 1, "by_class": {"Wall": 1}}

        with TemporaryDirectory() as tmp:
            chunks, _, summary, status, complete = self._read(Path(tmp), WallsOnly)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(status, "SUCCESS")
        self.assertTrue(complete)
        self.assertIn("metadata Revit", summary)
        self.assertIn("không chứa tên vật liệu nào", summary)

    def test_no_elements_falls_back_to_schedule_csv(self):
        class ScheduleOnly(FakeRevitFile):
            def decoded_elements(self):
                return []

            def schedule_csv(self, kind="elements"):
                return "Ten,So luong\nTuong,12\n"

        with TemporaryDirectory() as tmp:
            chunks, _, summary, status, complete = self._read(Path(tmp), ScheduleOnly)
        self.assertEqual(status, "SUCCESS")
        self.assertTrue(complete)
        self.assertIn("Revit schedule rows", chunks[1]["section_title"])
        self.assertIn("Ten: Tuong", chunks[1]["content"])
        self.assertIn("So luong: 12", chunks[1]["content"])
        self.assertIn("Revit", summary)

    def test_metadata_only_when_nothing_decoded(self):
        class Nothing(FakeRevitFile):
            def decoded_elements(self):
                return []

        with TemporaryDirectory() as tmp:
            chunks, _, summary, status, complete = self._read(Path(tmp), Nothing)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(status, "METADATA_ONLY")
        self.assertFalse(complete)

    def test_unsupported_without_rvt_package(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / "model.rvt"
            pdf.write_bytes(b"fake rvt binary")
            with patch.dict(sys.modules, {"rvt": None}):
                chunks, _, detail, status, complete = revit_reader.read(pdf)
        self.assertEqual(chunks, [])
        self.assertEqual(status, "UNSUPPORTED")
        self.assertFalse(complete)


if __name__ == "__main__":
    unittest.main()