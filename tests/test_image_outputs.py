import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.processing.image_outputs import batch_lines, split_images
from core.processing.job_state import summarize, summarize_errors, save_batch_errors
from core.processing.ocr_review import export_clean_content


class ImageOutputs(unittest.TestCase):
    def test_aero_final_has_only_selected_text_and_no_diagnostics(self):
        from core.processing.ocr_review import export_aero_content
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "silver_base.jsonl"
            chunks = [dict(content=text, content_no_marks="ignore",
                           provenance=dict(stage="ocr", confidence=.98,
                                           aero=dict(state="review_required")))
                      for text in ["LƯỚI CHỐNG MUỖI TỰ CUỐN", "PRHÒNG NGÜ", "A-17", "1120"]]
            chunks.append(dict(content="ignore", provenance={"stage": "vlm"}))
            base.write_text(json.dumps(dict(chunks=chunks)), encoding="utf8")
            result = export_aero_content(base)
            self.assertEqual(list(map(json.loads, result.read_text(encoding="utf8").splitlines())),
                             [{"content": s} for s in ["LƯỚI CHỐNG MUỖI TỰ CUỐN", "A-17", "1120"]])
            self.assertEqual(len(json.loads(base.read_text())["chunks"]), 5)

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
