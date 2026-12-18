import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.processing.similar_files import find_similar_files


def _record(folder, name):
    return {"file_path": f"\\\\srv\\project\\{folder}\\{name}", "file_name": name,
            "status": "PENDING", "chunks": []}


def _write_jsonl(path, records):
    with path.open("w", encoding="utf8") as stream:
        for line in records:
            stream.write((line if isinstance(line, str)
                          else json.dumps(line, ensure_ascii=False)) + "\n")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


class SimilarFilesTests(unittest.TestCase):
    def test_version_family_matches_and_caps(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("00. Tien do", "1433 - Tien do thiet ke.xlsx"),
                _record("00. Tien do", "1433 - Tien do thiet ke_Gui CDT.xlsx"),
                _record("00. Tien do", "1433 - Tien do thiet ke_Vinh resived.xlsx"),
            ] + [_record("00. Tien do", word)
                 for word in ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")])
            output = Path(folder) / "copy.jsonl"
            summary = find_similar_files(silver, out=output, max_per_record=2)
            records = _read_jsonl(output)
            self.assertEqual(summary["records"], 9)
            self.assertEqual(summary["records_with_similar"], 3)
            first = records[0]
            self.assertEqual(len(first["similar_files"]), 2)
            self.assertEqual(first["similar_files"][0]["file_name"],
                             "1433 - Tien do thiet ke_Gui CDT.xlsx")
            self.assertTrue(first["similar_files"][0]["same_ext"])
            self.assertTrue(all("similar_files" not in item
                                for item in records[3:]))

    def test_diacritic_stripped_variant_matches(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("00. Tien do", "1433 - Ti_n dô thi_t k_ (ARSRMEP) - Update 20150703 rev 01A.pdf"),
                _record("00. Tien do", "1433 - Tiến đô thiết kế (ARSRMEP) - Update 20150706 - TP FINAL.pdf"),
                _record("00. Tien do", "Tien Do Tong The - D&B (Rev.11).pdf"),
            ])
            output = Path(folder) / "copy.jsonl"
            find_similar_files(silver, out=output)
            records = _read_jsonl(output)
            names = {item["file_name"]: item for item in records}
            first = names["1433 - Ti_n dô thi_t k_ (ARSRMEP) - Update 20150703 rev 01A.pdf"]
            matched = [item["file_name"] for item in first["similar_files"]]
            self.assertIn("1433 - Tiến đô thiết kế (ARSRMEP) - Update 20150706 - TP FINAL.pdf", matched)
            self.assertNotIn("Tien Do Tong The - D&B (Rev.11).pdf", matched)
            self.assertNotIn("similar_files", names["Tien Do Tong The - D&B (Rev.11).pdf"])

    def test_cross_extension_backup_pair(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("03. Khung ten", "khung 1500 REV 1.bak"),
                _record("03. Khung ten", "khung 1500 REV 1.dwg"),
                _record("03. Khung ten", "TO BIA.dwg"),
            ])
            output = Path(folder) / "copy.jsonl"
            find_similar_files(silver, out=output)
            records = _read_jsonl(output)
            pair = records[0]["similar_files"]
            self.assertEqual(len(pair), 1)
            self.assertEqual(pair[0]["file_name"], "khung 1500 REV 1.dwg")
            self.assertFalse(pair[0]["same_ext"])
            self.assertNotIn("similar_files", records[2])

    def test_different_folders_never_match(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("01. Khao sat", "Ket qua khao sat khu cao oc Hoa Binh.rar"),
                _record("01. Khao sat\\Ket qua khao sat khu cao oc Hoa Binh",
                        "Ket qua khao sat khu cao oc Hoa Binh.pdf"),
            ])
            output = Path(folder) / "copy.jsonl"
            find_similar_files(silver, out=output)
            self.assertNotIn("similar_files", _read_jsonl(output)[0])
            self.assertNotIn("similar_files", _read_jsonl(output)[1])

    def test_min_similarity_option(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("f", "1433 - Tien do thiet ke.pdf"),
                _record("f", "1433 - Tien do thiet ke - Status 2015 06 23.xlsx"),
            ])
            strict = Path(folder) / "strict.jsonl"
            find_similar_files(silver, out=strict, min_similarity=0.95)
            self.assertNotIn("similar_files", _read_jsonl(strict)[0])
            loose = Path(folder) / "loose.jsonl"
            find_similar_files(silver, out=loose, min_similarity=0.7)
            self.assertEqual(len(_read_jsonl(loose)[0]["similar_files"]), 1)

    def test_in_place_and_invalid_line_preserved(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("f", "DSC_0475.JPG"),
                "{dòng hỏng",
                _record("f", "DSC_0476.JPG"),
            ])
            summary = find_similar_files(silver)
            self.assertEqual(summary["records"], 3)
            lines = silver.read_text(encoding="utf8").splitlines()
            self.assertEqual(lines[1], "{dòng hỏng")
            first = json.loads(lines[0])
            second = json.loads(lines[2])
            self.assertEqual(len(first["similar_files"]), 1)
            self.assertEqual(second["similar_files"][0]["file_name"], "DSC_0475.JPG")


if __name__ == "__main__":
    unittest.main()