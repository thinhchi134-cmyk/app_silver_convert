import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.processing.image_outputs import batch_lines, split_images
from core.processing.job_state import summarize, summarize_errors, save_batch_errors
from core.processing.ocr_review import export_clean_content


class ImageOutputs(unittest.TestCase):
    def test_aero_final_has_only_selected_text_and_no_diagnostics(self):
        from core.processing.ocr_review import (export_aero_content,
                                                export_aero_unresolved)
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "silver_base.jsonl"
            # AERO V3: region conflict/unresolved KHÔNG vào aero_final —
            # sang aero_unresolved.jsonl (không mất dữ liệu chưa xử lý được).
            chunks = [dict(content=text, content_no_marks="ignore",
                           provenance=dict(stage="ocr", confidence=.98,
                                           aero=dict(state="review_required")))
                      for text in ["PRHÒNG NGÜ", "PPHÒNG NGŨ"]]
            chunks.append(dict(content="LƯỚI CHỐNG MUỖI TỰ CUỐN",
                               provenance=dict(stage="ocr", confidence=.98,
                                               aero=dict(state="verified"))))
            chunks.append(dict(content="6300", page_number=2,
                               provenance=dict(
                                   stage="ocr", confidence=.9, bbox=(1.0, 2.0, 3.0, 4.0),
                                   aero=dict(state="review_required",
                                             unresolved=dict(
                                                 reason="numeric_conflict",
                                                 classification="numeric",
                                                 candidates=[{"rec_id": "r1", "engine": "paddle_rec",
                                                               "text": "6300"},
                                                              {"rec_id": "r2", "engine": "tesseract_rec",
                                                               "text": "8300"}])))))
            chunks.append(dict(content="ignore", provenance={"stage": "vlm"}))
            base.write_text(json.dumps(dict(chunks=chunks)), encoding="utf8")
            result = export_aero_content(base)
            self.assertEqual(list(map(json.loads, result.read_text(encoding="utf8").splitlines())),
                             [{"content": "LƯỚI CHỐNG MUỖI TỰ CUỐN"}])
            unresolved_path = export_aero_unresolved(base)
            entries = list(map(json.loads,
                               unresolved_path.read_text(encoding="utf8").splitlines()))
            # R6: candidates là object {text, confidence, engine} — đồng bộ
            # confidence từng ứng viên với unresolved.
            self.assertEqual([e["candidates"] for e in entries],
                             [[{"text": "PRHÒNG NGÜ", "confidence": .98,
                                "engine": None}],
                              [{"text": "PPHÒNG NGŨ", "confidence": .98,
                                "engine": None}],
                              [{"text": "6300", "confidence": None,
                                "engine": "paddle_rec"},
                               {"text": "8300", "confidence": None,
                                "engine": "tesseract_rec"}]])
            self.assertEqual([e["reason"] for e in entries],
                             ["aero_state_review_required", "aero_state_review_required",
                              "numeric_conflict"])
            self.assertEqual([e["aero_state"] for e in entries],
                             ["review_required"] * 3)
            self.assertEqual(entries[2]["bbox"], [1.0, 2.0, 3.0, 4.0])
            self.assertEqual(entries[2]["page_number"], 2)
            self.assertEqual(len(json.loads(base.read_text())["chunks"]), 5)

    def test_suspect_reading_not_final_is_preserved_in_unresolved(self):
        # R6: reading suspect KHÔNG đạt cổng phát hành final (không verified)
        # và không nằm ở trạng thái unresolved ⇒ vẫn phải được bảo toàn.
        from core.processing.ocr_review import (export_aero_content,
                                                export_aero_unresolved)
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "silver_base.jsonl"
            chunks = [
                dict(content="PRHÒNG NGÜ",
                     provenance=dict(stage="ocr", confidence=.9,
                                     aero=dict(state="observed"))),
                dict(content="6300",
                     provenance=dict(stage="ocr", confidence=.9,
                                     aero=dict(state="observed", decision={"state": "accepted"}))),
            ]
            base.write_text(json.dumps(dict(chunks=chunks)), encoding="utf8")
            result = export_aero_content(base)
            self.assertEqual(
                list(map(json.loads,
                         result.read_text(encoding="utf8").splitlines())),
                [{"content": "6300"}])
            unresolved_path = export_aero_unresolved(base)
            entries = list(map(json.loads,
                               unresolved_path.read_text(encoding="utf8").splitlines()))
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["reason"], "suspect_reading_not_final")
            self.assertEqual(entries[0]["aero_state"], "observed")
            self.assertEqual(entries[0]["candidates"],
                             [{"text": "PRHÒNG NGÜ", "confidence": .9,
                               "engine": None}])

    def test_split_and_reassemble(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "anh-ocr_20261221T011624245Z/chunk-002"
            folder.mkdir(parents=True)
            rows = [dict(document_id="id", version_id=str(i),
                         chunks=[dict(content=text, provenance={"stage": stage})],
                         status="FAILED" if i == 2 else "SUCCESS")
                    for i, (stage, text) in enumerate([
                        ("ocr", "abc"), ("vlm", "description"), ("ocr", " "),
                        ("emf_text", "123")])]
            original = "".join(json.dumps(row) + "\n" for row in rows)
            filled = folder / "silver_filled.jsonl"
            filled.write_text(original, encoding="utf8")
            (folder / "silver_base.jsonl").write_text(original, encoding="utf8")
            export_clean_content(filled)
            other = split_images(folder)
            self.assertEqual(other, root / "anh-khong-ocr_20261221T011624245Z/chunk-002")
            self.assertEqual(split_images(folder), other)
            for part, ids in [(folder, ["0", "3"]), (other, ["1", "2"])]:
                for name in ("silver_base", "silver_filled", "silver_content"):
                    lines = (part / f"{name}.jsonl").read_text(encoding="utf8").splitlines()
                    self.assertEqual([json.loads(line)["version_id"] for line in lines], ids)
                self.assertFalse(list(part.glob("anh-*-part-*.jsonl")))
                save_batch_errors(part)
            jobs = [({"batch_id": "images"}, None, folder)]
            summarize(root, jobs, {"images"})
            summarize_errors(root, jobs, {"images"})
            self.assertEqual((root / "output.jsonl").read_text(encoding="utf8"), original)
            self.assertEqual(json.loads((root / "errors.jsonl").read_text())["version_id"], "2")

    def test_empty_group_and_legacy_layout(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "anh-raster-part-003"
            folder.mkdir()
            path = folder / "silver_filled.jsonl"
            path.write_text('{"document_id":"a","version_id":"b","chunks":[]}\n')
            original = list(batch_lines(path))
            other = split_images(folder)
            self.assertEqual(other.name, "anh-khong-ocr-part-003")
            self.assertEqual(path.stat().st_size, 0)
            self.assertEqual(list(batch_lines(path)), original)
