"""Checkpoint and resume for long PDF jobs (spec section 22).

State is written after every page (and every group when batched). A job can
be paused (pause file), killed, or resumed days later: the fingerprint binds
the checkpoint to the exact file content, model pair, mode and template
version, so results of two different versions are never mixed.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import (PAGE_STATES, PENDING, PROCESSING, EXTRACTED, VERIFIED, PARTIAL,
                     FAILED, SKIPPED_BLANK, REQUIRES_REVIEW)

TERMINAL_OK = {EXTRACTED, VERIFIED, PARTIAL, SKIPPED_BLANK, REQUIRES_REVIEW}


class Checkpoint:
    def __init__(self, work_dir: Path, file_sha: str, fingerprint: dict, page_count: int):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.work_dir / "state.json"
        self.file_sha = file_sha
        self.fingerprint = fingerprint
        self.page_count = page_count
        self.state = {"file_sha": file_sha, "fingerprint": fingerprint,
                      "page_count": page_count, "pages": {}, "status": "running",
                      "category": None, "started": time.time()}
        if self.path.is_file():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                saved = None
            if saved and saved.get("file_sha") == file_sha and \
                    saved.get("fingerprint") == fingerprint:
                self.state = saved
                self.page_count = saved.get("page_count", page_count)
            elif saved:
                # Different file content or configuration: start a clean state
                # instead of mixing versions (spec: không trộn kết quả).
                self.state = {"file_sha": file_sha, "fingerprint": fingerprint,
                              "page_count": page_count, "pages": {}, "status": "running",
                              "category": None, "started": time.time()}

    # -- page states ---------------------------------------------------------
    def page_state(self, page_number: int) -> str:
        return self.state["pages"].get(str(page_number), {}).get("state", PENDING)

    def set_page(self, page_number: int, state: str, **extra):
        if state not in PAGE_STATES:
            raise ValueError(f"Trạng thái trang không hợp lệ: {state}")
        entry = self.state["pages"].setdefault(str(page_number), {})
        entry["state"] = state
        entry["updated"] = time.time()
        entry.update(extra)
        self.save()

    def needs_processing(self, page_number: int, retry_failed: bool) -> bool:
        state = self.page_state(page_number)
        if state in TERMINAL_OK and state != PARTIAL:
            return False
        if state == PARTIAL and not retry_failed:
            return False
        if state in (FAILED, PROCESSING, PENDING, REQUIRES_REVIEW) and retry_failed \
                and state == REQUIRES_REVIEW:
            return False  # review pages are done, just flagged
        return True

    # -- persistence ----------------------------------------------------------
    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        last_error = None
        for attempt in range(6):
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError as error:
                # Windows: briefly locked destinations (OneDrive sync, antivirus).
                last_error = error
                time.sleep(0.05 * (attempt + 1))
        raise last_error

    def mark_category(self, category: str):
        self.state["category"] = category
        self.save()

    def finish(self, status: str = "complete"):
        self.state["status"] = status
        self.save()


def pause_requested(pause_file: Path | None) -> bool:
    return bool(pause_file) and Path(pause_file).is_file()


class PausedSignal(SystemExit):
    """Raised like the legacy pipeline's PAUSED_EXIT_CODE convention.

    Carries the partial ProcessResult built from everything processed so far
    (prompt #11): batch callers can still write a PAUSED record instead of
    losing the run's work. ``result`` is None when synthesis could not run.
    """

    def __init__(self, result=None):
        super().__init__(77)
        self.result = result