"""Tra checkpoint theo thư mục kết quả và nguồn đã chọn."""

from hashlib import sha256
from contextlib import contextmanager
import json
import os
from pathlib import Path


def path_key(path):
    return os.path.normcase(os.path.normpath(str(path)))


def job_identity(output):
    key = sha256(path_key(output).encode()).hexdigest()[:12]
    return f"{output.name[:40]}-{key}"


def checkpoint_path(data, output):
    current = data / "jobs" / job_identity(output) / "checkpoint.json"
    return current if current.is_file() else output / "checkpoint.json"


@contextmanager
def lock_job(output):
    import msvcrt

    with (output / ".job-lock").open("a+b") as stream:
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise ValueError(f"Job đang chạy trong một tiến trình khác: {output}") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def find_previous_job(data, raw, template, project, *, test_limit=None):
    matches = []
    for path in (data / "jobs").glob("*/checkpoint.json"):
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if state["status"] not in {"running", "paused", "interrupted"}:
                continue
            settings = state["settings"]
            if settings.get("test_limit") != test_limit:
                continue
            if path_key(settings["raw_root"]) != path_key(raw):
                continue
            if template:
                if settings["source_mode"] != "template" or path_key(settings["source"]) != path_key(template):
                    continue
            elif settings["source_mode"] != "scan" or settings["project"] != project:
                continue
            output = Path(state["output"]) if state.get("output") else Path(state["manifest"]).parent.parent
            if checkpoint_path(data, output) == path and output.is_dir():
                matches.append((path.stat().st_mtime_ns, output, state))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    if matches:
        _, output, state = max(matches, key=lambda match: match[0])
        return output, state
