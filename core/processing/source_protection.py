"""Validate job destinations and optionally check source contents."""

from contextlib import contextmanager
from hashlib import file_digest
import json
import os
from pathlib import Path


def guard_destination(path, source, *, inspect_existing=False):
    source = source.resolve(strict=True)
    target = path.resolve()
    if target.is_relative_to(source):
        raise ValueError(f"Destination is inside the source: {path}")
    if inspect_existing and source.is_relative_to(target):
        raise ValueError(f"Destination contains the source: {path}")
    if not inspect_existing or not target.exists():
        return
    if target.is_file():
        if target.stat().st_nlink > 1:
            raise ValueError(f"Hard-linked file in job destination: {path}")
        return
    for root, directories, files in os.walk(target, onerror=_raise_error):
        for name in directories + files:
            entry = Path(root) / name
            resolved = entry.resolve(strict=True)
            if resolved != entry or entry.is_symlink():
                raise ValueError(f"Linked entry in job destination: {entry}")
            if name in files and entry.stat().st_nlink > 1:
                raise ValueError(f"Hard-linked file in job destination: {entry}")


def _raise_error(error):
    raise error


def _snapshot(source):
    hashes, errors = {}, {}

    def record_error(error):
        errors[str(error.filename or source)] = str(error)

    for root, directories, files in os.walk(source, onerror=record_error):
        base = Path(root)
        for name in directories[:]:
            directory = base / name
            if directory.is_symlink() or directory.is_junction():
                directories.remove(name)
                errors[str(directory)] = "Linked directory skipped"
        for name in files:
            path = base / name
            try:
                with path.open("rb") as stream:
                    hashes[path.relative_to(source).as_posix()] = file_digest(stream, "sha256").hexdigest()
            except OSError as error:
                record_error(error)
    return hashes, errors


@contextmanager
def verify_source(source, report, enabled):
    if not enabled:
        yield
        return
    print(f"SHA-256 source check before processing: {source}", flush=True)
    before, before_errors = _snapshot(source)
    try:
        yield
    finally:
        print(f"SHA-256 source check after processing: {source}", flush=True)
        after, after_errors = _snapshot(source)
        changed = sorted(name for name in before.keys() & after.keys() if before[name] != after[name])
        unreadable_after = {Path(name).relative_to(source).as_posix() for name in after_errors
                            if Path(name).is_absolute() and Path(name).is_relative_to(source)}
        missing = sorted(before.keys() - after.keys() - unreadable_after)
        result = {
            "source": str(source), "algorithm": "sha256",
            "checked_before": len(before), "checked_after": len(after),
            "changed": changed, "missing": missing,
            "added": sorted(after.keys() - before.keys()),
            "before_errors": before_errors, "after_errors": after_errors,
        }
        result["status"] = (
            "incomplete" if before_errors or after_errors else
            "differences_found" if changed or missing or result["added"] else "unchanged"
        )
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Source integrity: {result['status']} ({report})", flush=True)
