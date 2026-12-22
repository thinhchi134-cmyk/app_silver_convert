"""Hàng đợi job bền vững (SQLite) cho Smart Priority Queue — spec §5.

Mỗi TỆP (document_id+version_id) là một job row; đơn vị xử lý vẫn là lô
(batch) của pipeline hiện có — không tạo pipeline thứ hai. Hàng đợi chỉ lưu
thứ tự ưu tiên + trạng thái + attempt_count để resume/crash recovery.

Trạng thái: PENDING → PROCESSING → COMPLETED | FAILED; lô quá nặng
(P4/P5 theo --defer-after-priority) ở trạng thái DEFERRED cho tới khi
xong pha nhẹ. checkpoint.json `completed_batches` vẫn là nguồn sự thật
cho việc bỏ qua lô đã xong — queue.sqlite là artifact phái sinh, xoá được.

Crash recovery: `lock_job` (byte-lock msvcrt) đảm bảo chỉ một process giữ
job; process mới acquire được lock ⇒ worker cũ chắc chắn đã chết ⇒ mọi row
PROCESSING còn lại là gián đoạn và được trả về PENDING (giữ attempt_count).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from core.processing.cost_preflight import PRIORITY_RANK

STATUSES = ("PENDING", "PROCESSING", "DEFERRED", "COMPLETED", "FAILED")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id              TEXT PRIMARY KEY,
    batch_id            TEXT NOT NULL,
    document_id         TEXT,
    version_id          TEXT,
    source_path         TEXT,
    archive_path        TEXT,
    archive_member      TEXT,
    priority            TEXT NOT NULL DEFAULT 'P2',
    estimated_cost      REAL NOT NULL DEFAULT 0,
    page_count          INTEGER,
    estimated_ocr_pages INTEGER,
    status              TEXT NOT NULL DEFAULT 'PENDING',
    attempt_count       INTEGER NOT NULL DEFAULT 0,
    created_at          TEXT,
    started_at          TEXT,
    completed_at        TEXT,
    last_error          TEXT
);
CREATE INDEX IF NOT EXISTS jobs_batch ON jobs(batch_id);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def job_id_for(record):
    """Khóa tự nhiên của một file: document_id:version_id (cả hai bắt buộc theo contract)."""
    document = str(record.get("document_id") or "").strip()
    version = str(record.get("version_id") or "").strip()
    if not document or not version:
        raise ValueError("Record thiếu document_id/version_id — không định danh được job.")
    return f"{document}:{version}"


class JobQueue:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._db.commit()

    def close(self):
        self._db.close()

    # ---------------------------------------------------------------- sync
    def sync_batch(self, batch_id, records, estimates=None):
        """Upsert row cho từng record của lô. `estimates`: {job_id: FileEstimate}."""
        estimates = estimates or {}
        for record in records:
            job_id = job_id_for(record)
            est = estimates.get(job_id)
            existing = self._db.execute(
                "SELECT status, priority, estimated_cost, page_count, estimated_ocr_pages,"
                " attempt_count FROM jobs WHERE job_id=?", (job_id,)).fetchone()
            if existing is not None:
                # Giữ nguyên trạng thái/attempt đã persist; chỉ làm mới metadata tĩnh.
                self._db.execute(
                    "UPDATE jobs SET batch_id=?, source_path=?, page_count=COALESCE(?,"
                    " page_count), estimated_ocr_pages=COALESCE(?, estimated_ocr_pages)"
                    " WHERE job_id=?",
                    (batch_id, str(record.get("file_path") or record.get("file_name") or ""),
                     est.page_count if est else None,
                     est.estimated_ocr_pages if est else None, job_id))
                continue
            self._db.execute(
                "INSERT INTO jobs (job_id, batch_id, document_id, version_id, source_path,"
                " archive_path, archive_member, priority, estimated_cost, page_count,"
                " estimated_ocr_pages, status, attempt_count, created_at)"
                " VALUES (?,?,?,?,?,NULL,NULL,?,?,?,?,'PENDING',0,?)",
                (job_id, batch_id, str(record.get("document_id")), str(record.get("version_id")),
                 str(record.get("file_path") or record.get("file_name") or ""),
                 est.priority if est else "P2", est.estimated_cost if est else 0.0,
                 est.page_count if est else None,
                 est.estimated_ocr_pages if est else None, _now()))
        self._db.commit()

    def recover_processing(self):
        """Worker cũ chắc chắn đã chết (giữ lock_job) ⇒ PROCESSING sót lại = gián đoạn."""
        cursor = self._db.execute(
            "UPDATE jobs SET status='PENDING' WHERE status='PROCESSING'")
        self._db.commit()
        return cursor.rowcount

    def mark_batches_completed(self, batch_ids):
        """Đồng bộ từ checkpoint: lô đã completed_batches ⇒ row COMPLETED."""
        for batch_id in batch_ids:
            self._db.execute(
                "UPDATE jobs SET status='COMPLETED', completed_at=COALESCE(completed_at, ?)"
                " WHERE batch_id=? AND status!='FAILED'", (_now(), batch_id))
        self._db.commit()

    # ------------------------------------------------------------- states
    def set_batch_status(self, batch_id, status, error=None, started=False, completed=False):
        if status not in STATUSES:
            raise ValueError(f"Trạng thái không hợp lệ: {status}")
        now = _now()
        fields = ["status=?"]
        values = [status]
        if started:
            fields.append("started_at=?")
            values.append(now)
        if completed:
            fields.append("completed_at=?")
            values.append(now)
        if error is not None:
            fields.append("last_error=?")
            values.append(str(error)[:500])
        values.append(batch_id)
        self._db.execute(f"UPDATE jobs SET {', '.join(fields)} WHERE batch_id=?", values)
        self._db.commit()

    def bump_attempt(self, batch_id, error):
        self._db.execute(
            "UPDATE jobs SET attempt_count=attempt_count+1, last_error=?, status='PENDING'"
            " WHERE batch_id=?", (str(error)[:500], batch_id))
        self._db.commit()

    def batch_attempts(self, batch_id):
        row = self._db.execute(
            "SELECT MAX(attempt_count) FROM jobs WHERE batch_id=?", (batch_id,)).fetchone()
        return int(row[0] or 0)

    def batch_aggregates(self, batch_ids):
        """{batch_id: (priority nặng nhất, tổng chi phí, tổng trang OCR) của row PENDING/DEFERRED."""
        result = {}
        for batch_id in batch_ids:
            rows = self._db.execute(
                "SELECT priority, estimated_cost, estimated_ocr_pages FROM jobs"
                " WHERE batch_id=? AND status IN ('PENDING','DEFERRED','PROCESSING')",
                (batch_id,)).fetchall()
            if not rows:
                result[batch_id] = None
                continue
            worst = max(rows, key=lambda r: PRIORITY_RANK.get(r[0], 2))[0]
            result[batch_id] = (
                worst,
                sum(r[1] or 0.0 for r in rows),
                sum(r[2] or 0 for r in rows),
            )
        return result

    def stats(self):
        counts = {status: 0 for status in STATUSES}
        for status, count in self._db.execute(
                "SELECT status, COUNT(*) FROM jobs GROUP BY status"):
            counts[status] = count
        return counts

    def failed_batch_ids(self):
        return [row[0] for row in self._db.execute(
            "SELECT DISTINCT batch_id FROM jobs WHERE status='FAILED' ORDER BY batch_id")]

    def deferred_reason(self, batch_id):
        row = self._db.execute(
            "SELECT priority, SUM(estimated_ocr_pages), COUNT(*) FROM jobs"
            " WHERE batch_id=? AND status IN ('PENDING','DEFERRED')", (batch_id,)).fetchone()
        if not row or row[0] is None:
            return ""
        priority, ocr_pages, files = row
        return (f"[DEFERRED] {batch_id} · Priority: {priority} · "
                f"Reason: estimated {ocr_pages or 0} OCR pages trong {files} tệp")


def plan_order(jobs, aggregates, completed, defer_after="P3"):
    """Xếp hàng lô: pha nhẹ (≤ defer_after) trước, pha defer sau.

    Trong mỗi pha: (hạng ưu tiên, chi phí ước lượng, thứ tự manifest) — stable,
    deterministic. Trả về list (batch, template, directory, meta) giữ nguyên
    cặp (batch, template, directory) của read_jobs.
    """
    threshold = PRIORITY_RANK[defer_after]
    items = []
    for index, (batch, template, directory) in enumerate(jobs):
        batch_id = batch["batch_id"]
        if batch_id in completed:
            continue
        aggregate = aggregates.get(batch_id)
        if aggregate is None:
            priority, cost = "P2", 0.0
        else:
            priority, cost, _ = aggregate
        rank = PRIORITY_RANK.get(priority, 2)
        phase = 0 if rank <= threshold else 1
        items.append((phase, rank, cost, index, batch, template, directory,
                      {"priority": priority, "estimated_cost": cost, "phase": phase,
                       "manifest_index": index}))
    items.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [(batch, template, directory, meta)
            for _, _, _, _, batch, template, directory, meta in items]