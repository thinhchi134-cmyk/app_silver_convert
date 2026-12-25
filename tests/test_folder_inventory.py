import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from core.source.folder_inventory import export_inventory
from core.source.pending_export import export_pending


class FolderInventoryTests(TestCase):
    def test_pending_batch_pause_resume(self):
        from core.processing import pipeline
        from core.source import pending_export
        with TemporaryDirectory() as tmp, patch.object(pipeline, "DATA", Path(tmp) / "data"):
            raw = Path(tmp) / "raw"
            raw.mkdir()
            out = Path(tmp) / "out"
            template = Path(tmp) / "source.jsonl"
            names = ["a.pdf", "b.pdf", "c.jpg"]
            for name in names:
                (raw / name).touch()
            template.write_text("".join(json.dumps(dict(
                document_id=name, version_id="v", file_name=name,
                file_path=str(raw / name), content_hash="abc"))+"\n" for name in names + ["absent.pdf"]))
            with patch.object(pending_export, "emit_record",
                              side_effect=lambda *a, **kw: (out / pipeline.FILE_PAUSE_REQUEST).touch()):
                result = pipeline.main(["--raw-root", str(raw), "--template", str(template),
                                        "--output", str(out), "--no-content"])
            self.assertEqual(result, pipeline.PAUSED_EXIT_CODE)
            self.assertEqual(pipeline.main(["--resume", "--output", str(out)]), 0)
            rows = [json.loads(line) for path in (out / "upload_ready").rglob("*.jsonl")
                    for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertCountEqual([r["document_id"] for r in rows], names)
            self.assertTrue(all(r["status"] == "PENDING" and r["content_hash"] == "abc"
                                and not r["chunks"] and not r["detail"] for r in rows))

    def test_pending_distinct_projects_same_upload_slug(self):
        with TemporaryDirectory() as tmp:
            template = Path(tmp) / "input.jsonl"
            rows = [dict(project_code=code, file_path=f"{code}/test.pdf",
                         file_name="test.pdf", document_id=code, version_id="v")
                    for code in ("07_160225-rev1", "07_160225_rev1")]
            template.write_text("".join(json.dumps(row)+"\n" for row in rows))
            ready, count, _ = export_pending(Path(tmp) / "raw", tmp, template)
            files = list(ready.glob("*/07-160225*_pdf/*.jsonl"))
            self.assertEqual({f.parent.name for f in files},
                             {"07-160225-rev1_pdf", "07-160225-rev1-2_pdf"})
            self.assertEqual(count, 2)
            self.assertEqual(len({f.parent for f in files}), 2)
            self.assertCountEqual([json.loads(f.read_text())["document_id"] for f in files],
                                  [row["document_id"] for row in rows])

    def test_silver_template_roundtrip(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "Project"
            template = Path(tmp) / "in.jsonl"
            rows = []
            for index, name in enumerate(("B-TF.dwg", "Dự toán.xlsx", "ảnh.JPG", "file.pdf")):
                rows.append(dict(
                    schema_version="1.0", processing_batch_id="batch", source_id="source",
                    scan_id="scan", observation_id=f"obs{index}", document_id=f"doc{index}",
                    version_id=f"ver{index}", content_hash="a"*64, file_name=name,
                    file_path=r"\\server\share\Project\01. Tower A" + "\\" + name,
                    title=name, processed_file_path=None, status="PENDING",
                    processing=dict.fromkeys(("parser_name", "parser_version", "config_hash"), "FILL_IN"),
                    content_complete=False, chunks=[], page_count=None, proposed_label_codes=[], detail=""))
            template.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8-sig")
            before = template.read_bytes()
            with patch("core.source.pending_export.scan_folder", side_effect=AssertionError):
                ready, count, skipped = export_pending(source, tmp, template)
            self.assertEqual((ready.name, count, skipped), ("upload_ready", 4, 0))
            self.assertEqual({d.name.rsplit("_", 1)[1] for d in ready.glob("*/*")},
                             {"dwg", "xlsx", "jpg", "pdf"})
            self.assertCountEqual(rows, [json.loads(f.read_text(encoding="utf-8"))
                                         for f in ready.rglob("*.jsonl")])
            self.assertEqual(before, template.read_bytes())

    def test_names_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "source"
            (root / "empty").mkdir(parents=True)
            for name in ("a.PDF", "b.pdf", "README", "a.001", "Ảnh.xyz", "a.zip"):
                (root / name).touch()
            original = Path.open

            def guard(path, *args, **kwargs):
                self.assertFalse(path.is_relative_to(root))
                return original(path, *args, **kwargs)

            with patch.object(Path, "open", guard):
                output, folders, files, errors = export_inventory(root, tmp)
            self.assertEqual((folders, files, errors), (2, 6, 0))
            first, empty = map(json.loads, output.read_text(encoding="utf-8").splitlines())
            self.assertEqual(first["files_by_extension"], {
                ".pdf": ["a.PDF", "b.pdf"], "": ["README"], ".001": ["a.001"],
                ".xyz": ["Ảnh.xyz"], ".zip": ["a.zip"]})
            self.assertEqual(empty["file_count"], 0)
            self.assertEqual(set(first), {"root", "folder", "subfolders", "file_count", "files_by_extension"})
            self.assertNotEqual(export_inventory(root, tmp)[0], output)
            self.assertTrue(output.exists())
            with self.assertRaises(ValueError):
                export_inventory(root, root)

    def test_access_error_is_visible(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "source"
            root.mkdir()
            with patch("os.scandir", side_effect=PermissionError("denied")):
                output, _, _, errors = export_inventory(root, tmp)
            self.assertEqual(errors, 1)
            self.assertIn("denied", output.read_text(encoding="utf-8"))
