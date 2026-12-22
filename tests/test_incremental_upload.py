import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.export.folder_exporter import IncrementalExport, export


class IncrementalUploadTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ready = self.root / "upload_ready"

    def batch(self, number):
        directory = f"project/pdf_20261222T022330246Z/chunk-{number:03}"
        run = self.root / directory
        run.mkdir(parents=True)
        ids = dict(document_id=f"d{number}", version_id=f"v{number}")
        row = dict(ids, file_name="scan.pdf", status="PARTIAL", chunks=[
            dict(content="Hồ sơ", page_number=1, chunk_no=1, content_no_marks="Ho so",
                 provenance=dict(stage="ocr", confidence=.9)),
            dict(content="Native", page_number=2, chunk_no=2, provenance=dict(stage="pdf_text")),
        ])
        (run / "silver_filled.jsonl").write_text(json.dumps(row), encoding="utf8")
        return dict(batch_id=directory, project="project", processing_group="pdf",
                    output_dir=directory, uploaded_at="2026-12-22T02:23:30Z",
                    record_count=1, records=[ids])

    def test_publish_then_resume_missing_and_existing_files(self):
        first, second = self.batch(1), self.batch(2)
        session = IncrementalExport(self.root, 5000)
        session.publish(first)
        path, = self.ready.rglob("*.jsonl")
        original = path.read_bytes()
        row = json.loads(original)
        self.assertEqual(row["chunks"][0], {"content": "Hồ sơ"})
        self.assertEqual(row["chunks"][1]["page_number"], 2)
        self.assertEqual(row["document_id"], "d1")
        source = self.root / first["output_dir"] / "silver_filled.jsonl"
        self.assertIn("content_no_marks", json.loads(source.read_bytes())["chunks"][0])
        session.publish(second)
        self.assertEqual(original, path.read_bytes())
        path.unlink()
        resumed = IncrementalExport(self.root, 5000)
        resumed.publish(first)
        resumed.publish(second)
        self.assertEqual(original, path.read_bytes())
        self.assertEqual(sorted(json.loads(f.read_bytes())["version_id"]
                                for f in self.ready.rglob("*.jsonl")), ["v1", "v2"])
        with self.assertRaises(ValueError):
            resumed.publish(first)

    def test_invalid_batch_does_not_publish_and_conflicts_do_not_overwrite(self):
        batch = self.batch(1)
        with self.assertRaises(ValueError):
            IncrementalExport(self.root, 5000).publish(dict(batch, records=[]))
        self.assertFalse(self.ready.exists())
        IncrementalExport(self.root, 5000).publish(batch)
        path, = self.ready.rglob("*.jsonl")
        path.write_bytes(b"changed")
        with self.assertRaises(FileExistsError):
            IncrementalExport(self.root, 5000).publish(batch)
        self.assertEqual(path.read_bytes(), b"changed")

    def test_partial_batch_publishes_only_resolved_records(self):
        """Tệp nguồn không resolve được: lô vẫn publish các bản ghi đã khớp."""
        batch = self.batch(1)
        run = self.root / batch["output_dir"]
        ambiguous = dict(document_id="d9", version_id="v9", file_name="plot.log",
                         status="AMBIGUOUS", chunks=[], content_complete=False,
                         detail="ambiguous source path: 2 matching raw files")
        with (run / "silver_filled.jsonl").open("a", encoding="utf8") as stream:
            stream.write("\n" + json.dumps(ambiguous))
        IncrementalExport(self.root, 5000).publish(batch)
        path, = self.ready.rglob("*.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
                if line.strip()]
        self.assertEqual([row["version_id"] for row in rows], ["v1"])

    def test_unexpected_record_with_content_still_raises(self):
        batch = self.batch(1)
        run = self.root / batch["output_dir"]
        intruder = dict(document_id="d9", version_id="v9", file_name="other.pdf",
                        status="SUCCESS", chunks=[dict(content="nội dung", chunk_no=1)])
        with (run / "silver_filled.jsonl").open("a", encoding="utf8") as stream:
            stream.write("\n" + json.dumps(intruder))
        with self.assertRaisesRegex(ValueError, "Unexpected version with content"):
            IncrementalExport(self.root, 5000).publish(batch)
        self.assertFalse(self.ready.exists())

    def test_full_export_has_same_ocr_shape(self):
        export(self.root, dict(layout_version=2, batch_size_limit=5000,
                               batches=[self.batch(1)]))
        path, = self.ready.rglob("*.jsonl")
        self.assertEqual(json.loads(path.read_bytes())["chunks"][0], {"content": "Hồ sơ"})
