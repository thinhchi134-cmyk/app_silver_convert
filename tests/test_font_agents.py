import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.ai.font_detect import FontDetector, detect_fonts
from core.ai.font_repair import repair_fonts


def _record(name, *chunks):
    return {"file_path": f"a/{name}", "file_name": name,
            "chunks": [dict(chunk_no=index + 1, section_title=chunk[0],
                            content=chunk[1], provenance=chunk[2])
                       for index, chunk in enumerate(chunks)]}


def _write_jsonl(path, records):
    with path.open("w", encoding="utf8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


class FontDetectTests(unittest.TestCase):
    def test_metadata_wins_and_conflicting_chunks_stay_undecided(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("meta.dxf", ("", "MAËT BAÈNG",
                                     {"stage": "cad_dxf", "verified_encoding": "vni"})),
                _record("cadmeta.dxf", ("", "PHOØNG KEÅT COÁU",
                                        {"stage": "cad_dxf",
                                         "cad_font": {"font": "VHELV", "legacy_encoding": "vni"}})),
                _record("clash.dxf",
                        ("", "MAËT BAÈNG", {"stage": "cad_dxf", "verified_encoding": "vni"}),
                        ("", "mÆt b»ng", {"stage": "cad_dxf", "verified_encoding": "tcvn3"})),
            ])
            report = Path(folder) / "font_report.jsonl"
            detect_fonts(silver, out=report, no_llm=True)
            entries = {item["file_name"]: item for item in _read_jsonl(report)}
            self.assertEqual(entries["meta.dxf"]["encoding"], "vni")
            self.assertEqual(entries["meta.dxf"]["encoding_evidence"], "metadata")
            self.assertEqual(entries["meta.dxf"]["confidence"], 0.99)
            self.assertEqual(entries["cadmeta.dxf"]["encoding"], "vni")
            self.assertEqual(entries["cadmeta.dxf"]["encoding_evidence"], "metadata")
            self.assertIsNone(entries["clash.dxf"]["encoding"])
            self.assertEqual(entries["clash.dxf"]["encoding_evidence"], "none")

    def test_pattern_vote_and_tie_goes_to_llm(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("vote.dxf",
                        ("", "PHOØNG KEÅT COÁU", {"stage": "cad_dxf", "cad_font": {"font": "VHELV"}}),
                        ("", "TRAÀN THIÊN ĐÀNG", {"stage": "cad_dxf", "cad_font": {"font": "VHELV"}})),
                _record("tie.dxf",
                        ("", "mÆt b»ng kÕt cÊu", {"stage": "cad_dxf", "cad_font": {"font": "VHARIALN"}}),
                        ("", "PHOØNG TRAÀN", {"stage": "cad_dxf", "cad_font": {"font": "VHELV"}})),
            ])
            report = Path(folder) / "font_report.jsonl"
            summary = detect_fonts(silver, out=report, no_llm=True)
            entries = {item["file_name"]: item for item in _read_jsonl(report)}
            self.assertEqual(entries["vote.dxf"]["encoding"], "vni")
            self.assertEqual(entries["vote.dxf"]["encoding_evidence"], "pattern")
            self.assertIsNone(entries["tie.dxf"]["encoding"])
            self.assertEqual(entries["tie.dxf"]["encoding_evidence"], "none")
            self.assertEqual(summary["llm_calls"], 0)

    def test_clean_file_not_reported_and_proxy_inventory_skipped(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("clean.pdf", ("PDF text", "Công ty cổ phần kết cấu", {"stage": "pdf_text"})),
                _record("mix.dxf",
                        ("", "MAËT BAÈNG", {"stage": "cad_proxy_inventory"}),
                        ("", "PHOØNG TRAÀN", {"stage": "cad_dxf", "cad_font": {"font": "VHELV"}})),
            ])
            report = Path(folder) / "font_report.jsonl"
            summary = detect_fonts(silver, out=report, no_llm=True)
            entries = _read_jsonl(report)
            self.assertEqual([item["file_name"] for item in entries], ["mix.dxf"])
            self.assertEqual(summary["files_scanned"], 1)
            self.assertEqual(entries[0]["chunks_total"], 1)

    def test_llm_accepts_only_vni_tcvn3_with_confidence(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [
                _record("tie.dxf",
                        ("", "mÆt b»ng kÕt cÊu", {"stage": "cad_dxf", "cad_font": {"font": "VHARIALN"}}),
                        ("", "PHOØNG TRAÀN", {"stage": "cad_dxf", "cad_font": {"font": "VHELV"}})),
            ])
            report = Path(folder) / "font_report.jsonl"
            for answer, expected in (
                ({"encoding": "vni", "confidence": 0.8}, ("vni", "llm")),
                ({"encoding": "tcvn3", "confidence": 0.75}, ("tcvn3", "llm")),
                ({"encoding": "vni", "confidence": 0.5}, (None, "none")),
                ({"encoding": "shx_bigfont", "confidence": 0.9}, (None, "none")),
                (None, (None, "none")),
            ):
                with self.subTest(answer=answer):
                    with patch.object(FontDetector, "classify", return_value=answer):
                        detect_fonts(silver, out=report)
                    entry = _read_jsonl(report)[0]
                    self.assertEqual((entry["encoding"], entry["encoding_evidence"]), expected)


class FontRepairTests(unittest.TestCase):
    FIXTURES = [
        ("f1.dxf", "Drawing text | Standard | VHELVEN.TTF",
         "TÆ LEÄ: 1/100\nHOÀ SÔ\nÑÔN VÒ\nPHÖÔNG",
         {"stage": "cad_dxf", "cad_font": {"font": "VHELVEN.TTF"}},
         "TỈ LỆ: 1/100\nHỒ SƠ\nĐƠN VỊ\nPHƯƠNG"),
        ("f2.dxf", "Drawing text | Standard | VHARIALN.TTF",
         "mÆt b»ng kÕt cÊu mãng",
         {"stage": "cad_dxf", "cad_font": {"font": "VHARIALN.TTF"}},
         "mặt bằng kết cấu móng"),
        ("f3.dxf", "Drawing text | Standard | VN_VNI.SHX",
         "THEﾙP SAﾘN CAﾛI TAﾏO THANG MAﾙY TAﾀNG 2",
         {"stage": "cad_dxf", "cad_font": {"font": "VN_VNI.SHX"}},
         "THÉP SÀN CẢI TẠO THANG MÁY TẦNG 2"),
        ("f4.dxf", "Drawing text | Standard | VN_VNI.SHX",
         "DAﾀM 2B1(220X400)",
         {"stage": "cad_dxf", "cad_font": {"font": "VN_VNI.SHX"}},
         "DẦM 2B1(220X400)"),
        ("f5.dxf", "Drawing text | Standard | VN_VNI.SHX",
         "/D/}/F/{NG KI/SNH <=18",
         {"stage": "cad_dxf", "cad_font": {"font": "VN_VNI.SHX"}},
         "ĐƯỜNG KÍNH <=18"),
        ("f6.pdf", "PDF text", "Công ty cổ phần kết cấu móng",
         {"stage": "pdf_text"}, "Công ty cổ phần kết cấu móng"),
    ]

    def _round_trip(self, folder):
        silver = Path(folder) / "silver.jsonl"
        _write_jsonl(silver, [_record(name, (title, raw, provenance))
                              for name, title, raw, provenance, _ in self.FIXTURES])
        report = Path(folder) / "font_report.jsonl"
        audit = Path(folder) / "font_repair_audit.jsonl"
        detect_fonts(silver, out=report, no_llm=True)
        repair_fonts(silver, report, audit_path=audit)
        return silver, report, audit

    def test_end_to_end_repairs_fixtures(self):
        with TemporaryDirectory() as folder:
            silver, report, audit = self._round_trip(folder)
            contents = {record["file_name"]: record["chunks"][0]["content"]
                        for record in _read_jsonl(silver)}
            for name, _title, _raw, _provenance, expected in self.FIXTURES:
                self.assertEqual(contents[name], expected, name)
            decisions = [item["decision"] for item in _read_jsonl(audit)]
            self.assertEqual(decisions.count("accepted"), 5)
            records = {record["file_name"]: record for record in _read_jsonl(silver)}
            self.assertIn("font_repaired", records["f1.dxf"]["chunks"][0]["provenance"])
            self.assertNotIn("font_repaired", records["f6.pdf"]["chunks"][0].get("provenance", {}))

    def test_partial_tcvn3_repair_is_rejected_and_flagged(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            provenance = {"stage": "cad_dxf", "cad_font": {"font": "unknown.ttf"}}
            _write_jsonl(silver, [_record("f.dxf", ("", "mÆt b»ng kÕt cÊu mãng", provenance))])
            report = Path(folder) / "font_report.jsonl"
            audit = Path(folder) / "font_repair_audit.jsonl"
            detect_fonts(silver, out=report, no_llm=True)
            self.assertEqual(_read_jsonl(report)[0]["encoding"], "tcvn3")
            summary = repair_fonts(silver, report, audit_path=audit)
            self.assertEqual(summary["rejected"], 1)
            chunk = _read_jsonl(silver)[0]["chunks"][0]
            self.assertEqual(chunk["content"], "mÆt b»ng kÕt cÊu mãng\n[unresolved]")
            self.assertEqual(chunk["provenance"]["needs_review"], "font_unresolved")
            self.assertEqual(chunk["provenance"]["font_unresolved"]["reason"], "residual_legacy")

    def test_output_copy_leaves_source_untouched(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [_record("f4.dxf",
                                          ("Drawing text | Standard | VN_VNI.SHX",
                                           "DAﾀM 2B1(220X400)",
                                           {"stage": "cad_dxf",
                                            "cad_font": {"font": "VN_VNI.SHX"}}))])
            report = Path(folder) / "font_report.jsonl"
            detect_fonts(silver, out=report, no_llm=True)
            before = silver.read_text(encoding="utf8")
            target = Path(folder) / "fixed.jsonl"
            repair_fonts(silver, report, output_path=target)
            self.assertEqual(silver.read_text(encoding="utf8"), before)
            self.assertEqual(_read_jsonl(target)[0]["chunks"][0]["content"], "DẦM 2B1(220X400)")

    def test_second_round_is_stale_and_changes_nothing(self):
        with TemporaryDirectory() as folder:
            silver, report, audit = self._round_trip(folder)
            repaired = silver.read_text(encoding="utf8")
            summary = repair_fonts(silver, report, audit_path=audit)
            self.assertEqual(summary["stale"], 5)
            self.assertEqual(summary["accepted"], 0)
            self.assertEqual(silver.read_text(encoding="utf8"), repaired)

    def test_report_without_encoding_skips_chunk(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [_record("f.dxf",
                                          ("", "mÆt b»ng kÕt cÊu", {"stage": "cad_dxf",
                                                                    "cad_font": {"font": "X"}}))])
            report = Path(folder) / "font_report.jsonl"
            entry = {"file": "a/f.dxf", "file_name": "f.dxf", "encoding": None,
                     "encoding_evidence": "none", "confidence": 0.0,
                     "suspects": [{"index": 0, "chunk_no": 1, "markers": ["tcvn3_signal"],
                                   "sample": "mÆt b»ng kÕt cÊu"}]}
            report.write_text(json.dumps(entry, ensure_ascii=False) + "\n", encoding="utf8")
            summary = repair_fonts(silver, report)
            self.assertEqual(summary["skipped"], 1)
            self.assertEqual(_read_jsonl(silver)[0]["chunks"][0]["content"], "mÆt b»ng kÕt cÊu\n[unresolved]")

    def test_detect_limit_bounds_work(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [_record(f"f{index}.dxf", ("", "PHOØNG TRAÀN",
                                                            {"stage": "cad_dxf",
                                                             "cad_font": {"font": "VHELV"}}))
                                  for index in range(5)])
            report = Path(folder) / "font_report.jsonl"
            summary = detect_fonts(silver, out=report, no_llm=True, limit=2)
            self.assertEqual(summary["files_scanned"], 2)
            self.assertEqual(len(_read_jsonl(report)), 2)


if __name__ == "__main__":
    unittest.main()