"""Unit test job_queue — hàng đợi bền vững + plan_order (spec §5).

Checkpoint.json `completed_batches` vẫn là nguồn sự thật; queue.sqlite là
artifact phái sinh phục vụ thứ tự ưu tiên, attempt_count và crash recovery.
"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from core.processing.cost_preflight import FileEstimate
from core.processing.job_queue import STATUSES, JobQueue, job_id_for, plan_order


def record(doc, ver, name="a.txt"):
    return {"document_id": doc, "version_id": ver, "file_name": name, "file_path": name}


def fake_job(batch_id):
    return ({"batch_id": batch_id}, Path(f"{batch_id}.jsonl"), Path(batch_id))


class JobIdTests(unittest.TestCase):
    def test_document_version_key(self):
        self.assertEqual(job_id_for(record("d1", "v1")), "d1:v1")

    def test_missing_fields_raise(self):
        with self.assertRaises(ValueError):
            job_id_for({"document_id": "d1"})
        with self.assertRaises(ValueError):
            job_id_for({"version_id": "v1"})
        with self.assertRaises(ValueError):
            job_id_for({})


class QueueStateTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.queue = JobQueue(Path(self._tmp.name) / "queue.sqlite")

    def tearDown(self):
        self.queue.close()
        self._tmp.cleanup()

    def row(self, job_id):
        cur = self.queue._db.execute(
            "SELECT status, priority, estimated_cost, attempt_count, last_error,"
            " page_count, estimated_ocr_pages, source_path FROM jobs WHERE job_id=?",
            (job_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return dict(zip(("status", "priority", "cost", "attempt", "error",
                         "pages", "ocr", "source"), row))

    # ------------------------------------------------------------ sync
    def test_sync_inserts_pending_with_estimates(self):
        estimates = {"d1:v1": FileEstimate("P4", 3.5, 120, 120),
                     "d2:v2": FileEstimate("P0", 0.1, None, None)}
        self.queue.sync_batch("b1", [record("d1", "v1"), record("d2", "v2")], estimates)
        heavy = self.row("d1:v1")
        self.assertEqual(heavy["status"], "PENDING")
        self.assertEqual(heavy["priority"], "P4")
        self.assertEqual(heavy["cost"], 3.5)
        self.assertEqual(heavy["pages"], 120)
        self.assertEqual(heavy["ocr"], 120)
        light = self.row("d2:v2")
        self.assertEqual(light["priority"], "P0")
        self.assertEqual(light["status"], "PENDING")

    def test_sync_without_estimates_defaults_p2(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        row = self.row("d1:v1")
        self.assertEqual((row["priority"], row["status"], row["attempt"]), ("P2", "PENDING", 0))

    def test_resync_preserves_status_and_attempts(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        self.queue.set_batch_status("b1", "PROCESSING", started=True)
        self.queue.bump_attempt("b1", OSError("lần một"))  # → PENDING, attempt 1
        self.queue.set_batch_status("b1", "PROCESSING", started=True)
        self.queue.sync_batch("b1", [record("d1", "v1", name="doi-ten.txt")],
                              {"d1:v1": FileEstimate("P0", 9.9, 1, 1)})
        row = self.row("d1:v1")
        self.assertEqual(row["status"], "PROCESSING")
        self.assertEqual(row["attempt"], 1)
        self.assertEqual(row["source"], "doi-ten.txt")  # metadata tĩnh được làm mới
        self.assertEqual(row["priority"], "P2")  # priority đã persist không bị ghi đè

    def test_sync_raises_on_record_without_identity(self):
        with self.assertRaises(ValueError):
            self.queue.sync_batch("b1", [{"document_id": "d1"}])

    # --------------------------------------------------------- statuses
    def test_invalid_status_rejected(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        with self.assertRaises(ValueError):
            self.queue.set_batch_status("b1", "HOAN-THANH")

    def test_set_batch_status_records_error_and_time(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        self.queue.set_batch_status("b1", "FAILED", error=ValueError("sai manifest"))
        row = self.row("d1:v1")
        self.assertEqual(row["status"], "FAILED")
        self.assertIn("sai manifest", row["error"])

    def test_bump_attempt_increments_and_keeps_pending(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        self.queue.set_batch_status("b1", "PROCESSING", started=True)
        self.queue.bump_attempt("b1", OSError("boom"))
        self.assertEqual(self.queue.batch_attempts("b1"), 1)
        self.assertEqual(self.row("d1:v1")["status"], "PENDING")
        self.queue.bump_attempt("b1", OSError("boom2"))
        self.assertEqual(self.queue.batch_attempts("b1"), 2)
        self.assertIn("boom2", self.row("d1:v1")["error"])

    def test_recover_processing_resets_to_pending(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        self.queue.set_batch_status("b1", "PROCESSING", started=True)
        self.queue._db.execute(
            "UPDATE jobs SET attempt_count=1 WHERE batch_id='b1'")
        self.queue._db.commit()
        recovered = self.queue.recover_processing()
        self.assertEqual(recovered, 1)
        row = self.row("d1:v1")
        self.assertEqual(row["status"], "PENDING")
        self.assertEqual(row["attempt"], 1)
        self.assertEqual(self.queue.recover_processing(), 0)

    def test_mark_batches_completed_skips_failed(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        self.queue.sync_batch("b2", [record("d2", "v2")])
        self.queue.set_batch_status("b1", "FAILED", error="lỗi")
        self.queue.mark_batches_completed({"b1", "b2"})
        self.assertEqual(self.row("d1:v1")["status"], "FAILED")
        self.assertEqual(self.row("d2:v2")["status"], "COMPLETED")

    def test_failed_batch_ids_and_deferred_reason(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        self.queue.sync_batch("b2", [record("d2", "v2"), record("d3", "v3")])
        self.queue.set_batch_status("b1", "FAILED", error="hết tệp")
        self.queue._db.execute(
            "UPDATE jobs SET estimated_ocr_pages=60 WHERE job_id='d2:v2'")
        self.queue._db.commit()
        self.queue.set_batch_status("b2", "DEFERRED")
        self.assertEqual(self.queue.failed_batch_ids(), ["b1"])
        reason = self.queue.deferred_reason("b2")
        self.assertIn("[DEFERRED] b2", reason)
        self.assertIn("Priority: P2", reason)
        self.assertIn("Reason: estimated 60 OCR pages", reason)
        self.assertIn("2 tệp", reason)
        self.assertEqual(self.queue.deferred_reason("b1"), "")
        self.assertEqual(self.queue.deferred_reason("khong-lô"), "")

    # ------------------------------------------------------- aggregates
    def test_aggregates_worst_cost_ocr(self):
        self.queue.sync_batch("b1", [record("d1", "v1"), record("d2", "v2")], {
            "d1:v1": FileEstimate("P0", 1.0, None, 5),
            "d2:v2": FileEstimate("P4", 2.5, 120, 120),
        })
        self.assertEqual(self.queue.batch_aggregates(["b1"])["b1"], ("P4", 3.5, 125))

    def test_aggregates_ignore_completed_rows(self):
        self.queue.sync_batch("b1", [record("d1", "v1")],
                              {"d1:v1": FileEstimate("P4", 2.0, None, 10)})
        self.queue.set_batch_status("b1", "COMPLETED", completed=True)
        self.assertIsNone(self.queue.batch_aggregates(["b1"])["b1"])

    def test_aggregates_unknown_batch_is_none(self):
        self.assertIsNone(self.queue.batch_aggregates(["chua-sync"])["chua-sync"])

    def test_stats_counts_all_statuses(self):
        self.queue.sync_batch("b1", [record("d1", "v1")])
        self.queue.sync_batch("b2", [record("d2", "v2")])
        self.queue.sync_batch("b3", [record("d3", "v3")])
        self.queue.set_batch_status("b2", "DEFERRED")
        self.queue.set_batch_status("b3", "COMPLETED", completed=True)
        stats = self.queue.stats()
        self.assertEqual(set(stats), set(STATUSES))
        self.assertEqual(stats["PENDING"], 1)
        self.assertEqual(stats["DEFERRED"], 1)
        self.assertEqual(stats["COMPLETED"], 1)


class PlanOrderTests(unittest.TestCase):
    JOBS = [fake_job("b-a"), fake_job("b-b"), fake_job("b-c"), fake_job("b-d")]

    def plan(self, aggregates, completed=(), defer_after="P3"):
        return plan_order(self.JOBS, aggregates, set(completed), defer_after)

    def test_completed_excluded(self):
        plan = self.plan({}, completed={"b-b"})
        self.assertEqual([batch["batch_id"] for batch, _, _, _ in plan], ["b-a", "b-c", "b-d"])

    def test_missing_aggregate_defaults_p2(self):
        plan = self.plan({})
        self.assertEqual([meta["priority"] for _, _, _, meta in plan], ["P2"] * 4)
        self.assertEqual([meta["phase"] for _, _, _, meta in plan], [0] * 4)

    def test_heavy_batches_go_to_defer_phase_after_light(self):
        aggregates = {"b-a": ("P0", 0.1, 0), "b-b": ("P4", 5.0, 120),
                      "b-c": ("P1", 0.5, 1), "b-d": ("P2", 1.0, 0)}
        plan = self.plan(aggregates)
        order = [batch["batch_id"] for batch, _, _, _ in plan]
        self.assertEqual(order[:2], ["b-a", "b-c"])  # pha nhẹ theo hạng ưu tiên
        self.assertEqual(order[2:], ["b-d", "b-b"])  # P2 vẫn pha nhẹ, P4 defer
        self.assertEqual([meta["phase"] for _, _, _, meta in plan], [0, 0, 0, 1])

    def test_ties_break_by_cost_then_manifest_index(self):
        aggregates = {"b-a": ("P2", 9.0, 0), "b-b": ("P2", 1.0, 0),
                      "b-c": ("P2", 1.0, 0), "b-d": ("P2", 5.0, 0)}
        plan = self.plan(aggregates)
        order = [batch["batch_id"] for batch, _, _, _ in plan]
        self.assertEqual(order, ["b-b", "b-c", "b-d", "b-a"])

    def test_stable_when_aggregates_empty(self):
        plan = self.plan({})
        self.assertEqual([batch["batch_id"] for batch, _, _, _ in plan],
                         ["b-a", "b-b", "b-c", "b-d"])

    def test_defer_after_threshold_moves_medium_batches(self):
        aggregates = {"b-a": ("P0", 0.1, 0), "b-b": ("P2", 1.0, 0),
                      "b-c": ("P3", 2.0, 0), "b-d": ("P4", 5.0, 0)}
        plan = self.plan(aggregates, defer_after="P1")
        order = [batch["batch_id"] for batch, _, _, _ in plan]
        self.assertEqual(order[0], "b-a")
        self.assertEqual(order[1:], ["b-b", "b-c", "b-d"])  # P2/P3/P4 đều defer
        self.assertEqual([meta["phase"] for _, _, _, meta in plan], [0, 1, 1, 1])

    def test_meta_fields_and_manifest_index(self):
        aggregates = {"b-c": ("P1", 0.5, 7)}
        plan = self.plan(aggregates)
        meta = {batch["batch_id"]: m for batch, _, _, m in plan}
        self.assertEqual(set(meta["b-c"]),
                         {"priority", "estimated_cost", "phase", "manifest_index"})
        self.assertEqual(meta["b-c"]["manifest_index"], 2)
        self.assertEqual(meta["b-c"]["estimated_cost"], 0.5)
        # cặp (batch, template, directory) của read_jobs được giữ nguyên
        entry = next(item for item in plan if item[0]["batch_id"] == "b-a")
        self.assertEqual(entry[:3], self.JOBS[0])


if __name__ == "__main__":
    unittest.main()