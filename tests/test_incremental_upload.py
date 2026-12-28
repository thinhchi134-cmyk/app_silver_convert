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

    def test_project_from_template_path_separates_one_batch(self):
        batch = self.batch(1)
        batch["project"] = "00-thong-tin-du-an"
        path = self.root / batch["output_dir"] / "silver_filled.jsonl"
        first = json.loads(path.read_bytes())
        first["file_path"] = r"\\server\share\Project\P100-P051\P100-Hoa Binh Complex\00. Thong tin du an\scan.pdf"
        ids = dict(document_id="d2", version_id="v2")
        second = dict(first, **ids, status="PENDING", chunks=[],
                      file_path="https://example.org/Project/P101-Site%20B/docs/scan.pdf")
        batch["records"].append(ids)
        batch["record_count"] = 2
        path.write_text(json.dumps(first)+"\n"+json.dumps(second)+"\n", encoding="utf8")
        session = IncrementalExport(self.root, 5000)
        session.publish(batch)
        for prefix, row in [("P100-Hoa-Binh-Complex", first), ("P101-Site-B", second)]:
            folder = self.ready / f"{prefix}-00-thong-tin-du-an" / "00-thong-tin-du-an_pdf"
            file, = folder.glob(f"{prefix}_00-thong-tin-du-an_pdf_chunk1_*.jsonl")
            self.assertEqual(json.loads(file.read_bytes())["file_path"], row["file_path"])

    def test_vietnam_time_rolls_over_to_next_day(self):
        batch = self.batch(1)
        batch["uploaded_at"] = "2026-12-31T18:23:30Z"
        IncrementalExport(self.root, 5000).publish(batch)
        self.assertTrue((self.ready / "project" / "project_pdf"
                         / "project_pdf_chunk1_20270101_012330.jsonl").is_file())

    def test_display_names_hide_hash_and_keep_distinct_projects_on_replay(self):
        batches = [self.batch(i) for i in (1, 2)]
        for batch, suffix in zip(batches, ("ecd88b2850d0", "3235fff879ea")):
            batch["project"] = "01-site-a-" + suffix
        for _ in range(2):
            session = IncrementalExport(self.root, 5000)
            for batch in batches:
                session.publish(batch)
        session.finish()
        self.assertEqual(len((self.root / "tong-hop.jsonl").read_bytes().splitlines()), 2)
        self.assertEqual({p.name for p in self.ready.iterdir()}, {"01-site-a", "01-site-a-2"})
        for i, name in enumerate(("01-site-a", "01-site-a-2"), 1):
            file = self.ready / name / f"{name}_pdf" / f"{name}_pdf_chunk1_20261222_092330.jsonl"
            self.assertEqual(json.loads(file.read_bytes())["document_id"], f"d{i}")

    def test_existing_flat_job_does_not_mix_layouts_on_resume(self):
        batch = self.batch(1)
        legacy = self.ready / "project_pdf"
        legacy.mkdir(parents=True)
        (legacy / "earlier.jsonl").touch()
        IncrementalExport(self.root, 5000).publish(batch)
        self.assertTrue((legacy / "project_chunk1_20261222_092330.jsonl").is_file())
        self.assertFalse((self.ready / "project").exists())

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

    def test_partial_batch_drops_derived_entries_of_skipped_records(self):
        """Case thật lô cad-dwg 28/12: finalize viết special_metadata cho MỌI bản
        ghi kể cả bản ghi AMBIGUOUS không resolve được, còn publish chỉ chờ các
        bản ghi đã khớp. Mục dẫn xuất của bản ghi bị bỏ qua phải được loại bỏ,
        nếu không export sẽ fail sai 'Derived records without a matching version'."""
        batch = self.batch(1)
        run = self.root / batch["output_dir"]
        ambiguous = dict(document_id="d9", version_id="v9", file_name="253.L6.S101.dwg",
                         status="AMBIGUOUS", chunks=[], content_complete=False,
                         detail="ambiguous source path: 2 matching raw files; cannot safely choose")
        with (run / "silver_filled.jsonl").open("a", encoding="utf8") as stream:
            stream.write("\n" + json.dumps(ambiguous))
        handoff = run / "handoff"
        handoff.mkdir()
        (handoff / "special_metadata.jsonl").write_text(
            json.dumps(dict(asset_id="v9", kind="unsupported", ext=".dwg",
                            next_step="CAD extraction required")) + "\n", encoding="utf8")
        (handoff / "tables_manifest.jsonl").write_text(
            json.dumps(dict(asset_id="v9", document_id="d9", sheet_name=None,
                            columns=[], rows=0, empty=True)) + "\n", encoding="utf8")
        exotic = run / "exotic"
        exotic.mkdir()
        (exotic / "archive_children.jsonl").write_text(
            json.dumps(dict(parent_document_id="d9", name="a.dwg", status="OK", size=1)) + "\n",
            encoding="utf8")
        IncrementalExport(self.root, 5000).publish(batch)
        path, = self.ready.rglob("*.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
                if line.strip()]
        self.assertEqual([row["version_id"] for row in rows], ["v1"])

    def test_derived_entry_for_version_missing_everywhere_still_raises(self):
        """Mục dẫn xuất trỏ tới version không có trong silver_filled thì vẫn là
        lỗi thật — fix không được làm yếu kiểm tra này."""
        batch = self.batch(1)
        run = self.root / batch["output_dir"]
        handoff = run / "handoff"
        handoff.mkdir()
        (handoff / "special_metadata.jsonl").write_text(
            json.dumps(dict(asset_id="vX", kind="unsupported")) + "\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Derived records without a matching version"):
            IncrementalExport(self.root, 5000).publish(batch)
        self.assertFalse(self.ready.exists())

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
