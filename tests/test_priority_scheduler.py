"""Tích hợp Smart Priority Queue qua pipeline.process_job thật (spec §5–§10).

Chạy process_job thật với manifest layout v2 + cây raw trong thư mục tạm;
chỉ thay silver_transfer (run_command), progress và log_event. Kiểm chứng:
lô nặng chạy sau, lô nhẹ có upload_ready sớm, resume không mất/trùng tệp,
retry → FAILED không giết job, và các ngả dự phòng (--no-priority-queue,
queue lỗi) giữ thứ tự manifest.
"""
import io
import json
import sqlite3
import sys
import unittest
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import pymupdf

from core.processing import pipeline
from core.processing.job_queue import JobQueue
from core.processing.pause import PAUSED_EXIT_CODE, PAUSE_REQUEST

GROUP = "van-ban"
STAMP = "20260101T000000000Z"
UPLOADED_AT = "2026-01-01T00:00:00Z"
PROJECT = "du-an"
LOCAL_DAYTIME = "20260101_070000"  # UTC+7 từ mốc 00:00Z


def batch_dir_name(chunk):
    return f"{GROUP}/{GROUP}_{STAMP}/{chunk}"


def batch_id_for(chunk):
    return batch_dir_name(chunk).replace("/", ":")


class Harness:
    """Một job trong thư mục tạm: raw + manifest + templates + checkpoint."""

    def __init__(self, tmp):
        self.tmp = Path(tmp)
        self.raw = self.tmp / "raw"
        self.output = self.tmp / "output"
        self.manifest_dir = self.tmp / "manifest"
        self.job_dir = self.tmp / "job"
        self.checkpoint = self.job_dir / "checkpoint.json"
        self.manifest_dir.mkdir(parents=True)
        self.job_dir.mkdir(parents=True)
        self.calls = []
        self.errors = {}   # chunk → [exception] ném theo lượt gọi
        self.hooks = {}    # chunk → callable(harness, out, template)
        self.events = []
        self.logs = []
        self._docs = 0
        self._batches = []

    # ------------------------------------------------------------ fixtures
    def add_file(self, relpath, kind="txt", pages=0):
        path = self.raw / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "txt":
            path.write_text("nội dung " * 8, encoding="utf-8")
        elif kind == "scan-pdf":
            doc = pymupdf.open()
            for _ in range(pages):
                doc.new_page()
            doc.save(str(path))
            doc.close()
        elif kind == "zip":
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("a.txt", "nội dung")
                archive.writestr("inner/inner.zip", "PK\x03\x04")
        else:
            raise ValueError(kind)
        return path

    def add_batch(self, chunk, files):
        """files: list[(relpath, kind, pages)] — mỗi tệp một record."""
        records = []
        for relpath, kind, pages in files:
            self.add_file(relpath, kind, pages)
            self._docs += 1
            records.append({
                "document_id": f"tai-lieu-{self._docs:03d}",
                "version_id": "v1",
                "file_name": Path(relpath).name,
                "file_path": relpath,
                "chunks": [],
                "status": "SUCCESS",
            })
        name = batch_dir_name(chunk)
        template = self.manifest_dir / f"{name}.jsonl"
        template.parent.mkdir(parents=True, exist_ok=True)
        template.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8")
        self._batches.append({
            "batch_id": batch_id_for(chunk),
            "processing_group": GROUP,
            "output_dir": name,
            "template_file": f"{name}.jsonl",
            "record_count": len(records),
            "project": PROJECT,
            "uploaded_at": UPLOADED_AT,
            "records": [{"document_id": r["document_id"], "version_id": r["version_id"]}
                        for r in records],
        })

    def write_manifest(self):
        path = self.manifest_dir / "manifest.json"
        path.write_text(json.dumps(
            {"layout_version": 2, "batch_size_limit": 2, "batches": self._batches},
            ensure_ascii=False), encoding="utf-8")
        return path

    # ----------------------------------------------------------------- run
    def _fake_run(self, argv, log, cwd=None):
        template = Path(argv[argv.index("--template") + 1])
        out = Path(argv[argv.index("--out") + 1])
        chunk = template.stem
        self.calls.append(chunk)
        pending = self.errors.get(chunk)
        if pending:
            raise pending.pop(0)
        hook = self.hooks.get(chunk)
        if hook:
            hook(self, out, template)
        out.mkdir(parents=True, exist_ok=True)
        (out / "silver_filled.jsonl").write_text(
            template.read_text(encoding="utf-8"), encoding="utf-8")
        (out / "text_correction_usage.json").write_text(
            json.dumps({"calls": 0}), encoding="utf-8")

    def run(self, resume=False, **over):
        self.write_manifest()
        options = SimpleNamespace(
            output=self.output, raw_root=self.raw, template=None,
            manifest=self.manifest_dir / "manifest.json",
            resume=resume, project=PROJECT, oda_path=None, tesseract_path=None,
            tesseract_languages="vie+eng", ocr_device="auto", processing_group=None,
            batch_size=100, server_uploaded_at=None,
            vlm=False, vlm_model="qwen3.5:4b", vlm_limit=0,
            llm_diacritic=False, llm_model="", llm_limit=0,
            aero=False, font_agents=False, font_model="",
            file_describe=False, describe_model="",
            semantic_review=False, semantic_model="",
            similar_files=False, verify_source=False,
            agents=None, proposed_labels=False, test_limit=None,
            archive_temp_dir=None, cad_images_dir=None,
            export_ifc_elements=False, cad_unicode_debug=False,
            no_priority_queue=False, defer_after_priority="P3", max_batch_retries=2,
            preflight_brackets=(10, 50, 100), preflight_p5_pages=400,
        )
        for key, value in over.items():
            setattr(options, key, value)
        log = io.StringIO()

        def fake_log_event(stream, message):
            stream.write(message + "\n")
            self.logs.append(message)

        with mock.patch.object(pipeline, "run_command", self._fake_run), \
                mock.patch.object(pipeline, "log_event", fake_log_event), \
                mock.patch.object(pipeline, "progress",
                                  lambda event, **fields:
                                  self.events.append({"event": event, **fields})), \
                self._tracking_queues():
            return pipeline.process_job(
                options, self.output, self.raw,
                self.manifest_dir / "manifest.json", None, Path(sys.executable),
                datetime.now(timezone.utc), self.checkpoint, log)

    def _tracking_queues(self):
        """Đóng mọi JobQueue pipeline mở — Windows không xoá được file còn giữ tay."""
        import contextlib
        real = pipeline.JobQueue
        created = []

        def factory(path):
            instance = real(path)
            created.append(instance)
            return instance

        @contextlib.contextmanager
        def wrapper():
            try:
                with mock.patch.object(pipeline, "JobQueue", factory):
                    yield
            finally:
                for instance in created:
                    instance.close()

        return wrapper()

    # ---------------------------------------------------------- assertions
    def state(self):
        return json.loads(self.checkpoint.read_text(encoding="utf-8"))

    def queue(self):
        return JobQueue(self.job_dir / "queue.sqlite")

    def row(self, job, document, version="v1"):
        cur = job._db.execute(
            "SELECT status, priority, attempt_count, last_error, page_count,"
            " estimated_ocr_pages FROM jobs WHERE job_id=?", (f"{document}:{version}",))
        row = cur.fetchone()
        if row is None:
            return None
        return dict(zip(("status", "priority", "attempt", "error", "pages", "ocr"), row))

    def processing_phases(self):
        return {event["batch"].rsplit(":", 1)[-1]: event["phase"]
                for event in self.events if event["event"] == "batch_processing"}

    def upload_files(self, kind):
        folder = self.output / "upload_ready" / PROJECT / f"{PROJECT}_{kind}"
        return sorted(folder.glob("*.jsonl")) if folder.is_dir() else []

    def upload_doc(self, path):
        line = path.read_text(encoding="utf-8").splitlines()[0]
        return json.loads(line)["document_id"]


class PrioritySchedulerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.h = Harness(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    # ------------------------------------------------------------- thứ tự
    def test_heavy_scan_batch_runs_last_and_is_deferred(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/scan.pdf", "scan-pdf", 120)])
        h.add_batch("chunk-002", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-003", [("tai-lieu/b.txt", "txt", 0)])
        self.assertEqual(h.run(), 0)
        self.assertEqual(h.calls, ["chunk-002", "chunk-003", "chunk-001"])
        self.assertTrue(any("[DEFERRED]" in line and "estimated 120 OCR pages" in line
                            for line in h.logs), h.logs)
        queue = h.queue()
        try:
            heavy = h.row(queue, "tai-lieu-001")
            self.assertEqual((heavy["status"], heavy["priority"], heavy["ocr"], heavy["pages"]),
                             ("COMPLETED", "P4", 120, 120))
            self.assertEqual(h.row(queue, "tai-lieu-002")["priority"], "P0")
        finally:
            queue.close()
        self.assertEqual(h.state()["completed_batches"],
                         [batch_id_for("chunk-002"), batch_id_for("chunk-003"),
                          batch_id_for("chunk-001")])

    def test_archive_and_light_batches_do_not_wait_for_heavy(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/scan.pdf", "scan-pdf", 120)])
        h.add_batch("chunk-002", [("tai-lieu/gom.zip", "zip", 0)])
        h.add_batch("chunk-003", [("tai-lieu/a.txt", "txt", 0)])
        self.assertEqual(h.run(), 0)
        self.assertEqual(h.calls, ["chunk-003", "chunk-002", "chunk-001"])
        phases = h.processing_phases()
        self.assertEqual(phases["chunk-002"], "main")   # zip P2 vẫn là pha nhẹ
        self.assertEqual(phases["chunk-001"], "defer")  # pdf120 P4 bị hoãn

    def test_defer_after_priority_threshold_moves_medium_batches(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/gom.zip", "zip", 0)])
        h.add_batch("chunk-002", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-003", [("tai-lieu/scan.pdf", "scan-pdf", 120)])
        self.assertEqual(h.run(defer_after_priority="P1"), 0)
        self.assertEqual(h.calls, ["chunk-002", "chunk-001", "chunk-003"])
        phases = h.processing_phases()
        self.assertEqual(phases, {"chunk-002": "main", "chunk-001": "defer",
                                  "chunk-003": "defer"})

    # ---------------------------------------------------------- upload_ready
    def test_upload_ready_chunks_follow_publish_order(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/scan.pdf", "scan-pdf", 120)])
        h.add_batch("chunk-002", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-003", [("tai-lieu/b.txt", "txt", 0)])
        self.assertEqual(h.run(), 0)
        self.assertEqual(h.state()["publish_order"],
                         [batch_id_for("chunk-002"), batch_id_for("chunk-003"),
                          batch_id_for("chunk-001")])
        # Independent chunk numbers per extension.
        files = h.upload_files("txt")
        self.assertEqual([path.name for path in files], [
            f"{PROJECT}_txt_chunk1_{LOCAL_DAYTIME}.jsonl",
            f"{PROJECT}_txt_chunk2_{LOCAL_DAYTIME}.jsonl"])
        self.assertEqual(h.upload_doc(files[0]), "tai-lieu-002")  # chunk1 = lô nhẹ đầu
        self.assertEqual(h.upload_doc(files[1]), "tai-lieu-003")
        self.assertEqual(h.upload_doc(h.upload_files("pdf")[0]), "tai-lieu-001")  # lô nặng publish sau

    # ------------------------------------------------------ pause & resume
    def test_resume_after_publish_before_checkpoint_replace(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-002", [("tai-lieu/b.txt", "txt", 0)])
        h.hooks["chunk-001"] = lambda harness, out, template: (
            harness.output / PAUSE_REQUEST).touch()
        self.assertEqual(h.run(), PAUSED_EXIT_CODE)
        state = h.state()
        state.update(status="running", completed_batches=[])
        h.checkpoint.write_text(json.dumps(state), encoding="utf-8")
        (h.output / PAUSE_REQUEST).unlink(missing_ok=True)
        self.assertEqual(h.run(resume=True), 0)
        self.assertEqual(h.calls, ["chunk-001", "chunk-002"])
        self.assertEqual(len(h.upload_files("txt")), 2)
        self.assertEqual(h.state()["completed_batches"], h.state()["publish_order"])

    def test_retry_locked_checkpoint(self):
        from unittest.mock import patch
        from core.processing.job_state import save_json
        path = self.h.output / "checkpoint.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, {"count": 259})
        replace = Path.replace
        def locked_once(src, dst):
            if move.call_count == 1:
                self.assertEqual(json.loads(dst.read_text())["count"], 259)
                error = PermissionError("busy")
                error.winerror = 5
                raise error
            return replace(src, dst)
        with patch.object(Path, "replace", autospec=True, side_effect=locked_once) as move:
            save_json(path, {"count": 260})
        self.assertEqual(json.loads(path.read_text())["count"], 260)

    def test_pause_resume_keeps_order_without_duplicates(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-002", [("tai-lieu/b.txt", "txt", 0)])
        h.add_batch("chunk-003", [("tai-lieu/scan.pdf", "scan-pdf", 120)])
        h.hooks["chunk-002"] = lambda harness, out, template: (
            harness.output / PAUSE_REQUEST).touch()

        self.assertEqual(h.run(), PAUSED_EXIT_CODE)
        state = h.state()
        self.assertEqual(state["status"], "paused")
        self.assertEqual(state["completed_batches"],
                         [batch_id_for("chunk-001"), batch_id_for("chunk-002")])
        self.assertEqual(state["publish_order"],
                         [batch_id_for("chunk-001"), batch_id_for("chunk-002")])
        # upload_ready có SỚM các lô nhẹ trước khi chạy lô nặng
        self.assertEqual(len(h.upload_files("txt")), 2)
        queue = h.queue()
        try:
            self.assertEqual(h.row(queue, "tai-lieu-001")["status"], "COMPLETED")
            self.assertEqual(h.row(queue, "tai-lieu-003")["status"], "DEFERRED")
        finally:
            queue.close()

        self.assertEqual(h.run(resume=True), 0)
        self.assertEqual(h.calls, ["chunk-001", "chunk-002", "chunk-003"])
        state = h.state()
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["completed_batches"],
                         [batch_id_for(chunk) for chunk in
                          ("chunk-001", "chunk-002", "chunk-003")])
        self.assertEqual(state["publish_order"],
                         [batch_id_for(chunk) for chunk in
                          ("chunk-001", "chunk-002", "chunk-003")])
        # resume phát lại đúng thứ tự: không sinh chunk trùng cho lô đã publish
        files = h.upload_files("txt")
        self.assertEqual(len(files), 2)
        self.assertEqual(h.upload_doc(files[0]), "tai-lieu-001")
        self.assertEqual(h.upload_doc(files[1]), "tai-lieu-002")
        self.assertEqual(h.upload_doc(h.upload_files("pdf")[0]), "tai-lieu-003")  # lô nặng sau cùng
        rows = (h.job_dir / "output.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 3)

    # --------------------------------------------------------------- retry
    def test_retryable_error_is_requeued_and_succeeds(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-002", [("tai-lieu/b.txt", "txt", 0)])
        h.errors["chunk-002"] = [OSError("mạng chập chờn")]
        self.assertEqual(h.run(), 0)
        self.assertEqual(h.calls, ["chunk-001", "chunk-002", "chunk-002"])
        self.assertTrue(any("xếp lại cuối pha" in line for line in h.logs), h.logs)
        queue = h.queue()
        try:
            row = h.row(queue, "tai-lieu-002")
            self.assertEqual((row["status"], row["attempt"]), ("COMPLETED", 1))
        finally:
            queue.close()
        self.assertNotIn("failed_batches", h.state())

    def test_exhausted_retries_mark_failed_and_job_continues(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-002", [("tai-lieu/b.txt", "txt", 0)])
        h.add_batch("chunk-003", [("tai-lieu/c.txt", "txt", 0)])
        h.errors["chunk-002"] = [OSError("boom"), OSError("boom")]
        self.assertEqual(h.run(max_batch_retries=1), 0)
        self.assertEqual(h.calls, ["chunk-001", "chunk-002", "chunk-003", "chunk-002"])
        state = h.state()
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["failed_batches"], [batch_id_for("chunk-002")])
        self.assertEqual(state["completed_batches"],
                         [batch_id_for("chunk-001"), batch_id_for("chunk-003")])
        queue = h.queue()
        try:
            row = h.row(queue, "tai-lieu-002")
            self.assertEqual(row["status"], "FAILED")
            self.assertEqual(row["attempt"], 1)
            self.assertIn("boom", row["error"])
        finally:
            queue.close()
        # summarize_errors ghi vào thư mục job (tham số đầu là `job`), không phải output
        errors = (h.job_dir / "errors.jsonl").read_text(encoding="utf-8")
        self.assertIn("BATCH_FAILED", errors)
        self.assertEqual(len(h.upload_files("txt")), 2)  # chỉ lô đạt được mới publish

    def test_non_retryable_error_fails_immediately(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-002", [("tai-lieu/b.txt", "txt", 0)])
        h.errors["chunk-001"] = [FileNotFoundError("mất tệp nguồn")]
        self.assertEqual(h.run(), 0)
        self.assertEqual(h.calls, ["chunk-001", "chunk-002"])  # không retry
        queue = h.queue()
        try:
            row = h.row(queue, "tai-lieu-001")
            self.assertEqual((row["status"], row["attempt"]), ("FAILED", 0))
        finally:
            queue.close()
        self.assertEqual(h.state()["failed_batches"], [batch_id_for("chunk-001")])

    # ------------------------------------------------------- dự phòng & opt
    def test_no_priority_queue_keeps_manifest_order(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/scan.pdf", "scan-pdf", 120)])
        h.add_batch("chunk-002", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-003", [("tai-lieu/b.txt", "txt", 0)])
        self.assertEqual(h.run(no_priority_queue=True), 0)
        self.assertEqual(h.calls, ["chunk-001", "chunk-002", "chunk-003"])
        self.assertFalse((h.job_dir / "queue.sqlite").exists())
        self.assertEqual(h.processing_phases(), {})

    def test_queue_build_failure_falls_back_to_manifest_order(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/scan.pdf", "scan-pdf", 120)])
        h.add_batch("chunk-002", [("tai-lieu/a.txt", "txt", 0)])
        h.add_batch("chunk-003", [("tai-lieu/b.txt", "txt", 0)])
        with mock.patch.object(pipeline, "JobQueue",
                               side_effect=sqlite3.OperationalError("db hỏng")):
            self.assertEqual(h.run(), 0)
        self.assertEqual(h.calls, ["chunk-001", "chunk-002", "chunk-003"])
        self.assertTrue(any("Không dựng được hàng đợi ưu tiên" in line for line in h.logs),
                        h.logs)

    # ------------------------------------------------------------ settings
    def test_default_settings_omit_queue_keys_and_resume_mismatch_raises(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/a.txt", "txt", 0)])
        self.assertEqual(h.run(), 0)
        settings = h.state()["settings"]
        for key in ("no_priority_queue", "defer_after_priority", "max_batch_retries",
                    "preflight_brackets", "preflight_p5_pages"):
            self.assertNotIn(key, settings)
        with self.assertRaises(ValueError):
            h.run(resume=True, defer_after_priority="P2")

    def test_non_default_queue_settings_are_persisted(self):
        h = self.h
        h.add_batch("chunk-001", [("tai-lieu/a.txt", "txt", 0)])
        self.assertEqual(h.run(defer_after_priority="P2", max_batch_retries=0,
                               preflight_p5_pages=200), 0)
        settings = h.state()["settings"]
        self.assertEqual(settings["defer_after_priority"], "P2")
        self.assertEqual(settings["max_batch_retries"], 0)
        self.assertEqual(settings["preflight_p5_pages"], 200)
        self.assertNotIn("no_priority_queue", settings)


if __name__ == "__main__":
    unittest.main()
