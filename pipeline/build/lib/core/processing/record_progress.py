"""Sự kiện tiến độ bản ghi cho giao diện Silver."""

import json
import os


def emit_record(event, record, *, path=None, stage=None, detail=None):
    if os.environ.get("SILVER_PROGRESS") != "1":
        return
    payload = {
        "event": event, "document_id": record.get("document_id"), "version_id": record.get("version_id"),
        "name": record.get("file_name"), "source": record.get("file_path"),
        "status": record.get("status"), "detail": detail if detail is not None else record.get("detail"),
        "path": str(path) if path else None, "stage": stage,
    }
    print("SILVER_PROGRESS " + json.dumps(payload), flush=True)
