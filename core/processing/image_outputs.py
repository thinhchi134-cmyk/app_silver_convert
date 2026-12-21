"""Publish image batches by OCR outcome while preserving manifest order."""
from contextlib import ExitStack
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


MARKER = "image_split.json"


def no_ocr_folder(folder):
    parent = folder.parent
    if parent.name.startswith("anh-ocr_") and folder.name.startswith("chunk-"):
        return parent.with_name("anh-khong-ocr_" + parent.name[8:]) / folder.name
    match = re.fullmatch(r"anh-(?:ocr|raster)-part-(\d+)", folder.name, re.I)
    if match:
        return folder.with_name("anh-khong-ocr-part-" + match[1])
    raise ValueError(f"Unexpected image batch directory: {folder}")


def batch_folders(folder):
    yield folder
    if (folder / MARKER).is_file():
        yield no_ocr_folder(folder)


def _lines(stream):
    return (line for line in stream if line.strip())


def batch_lines(path):
    """Read the logical batch, including old, unsplit outputs."""
    marker = path.parent / MARKER
    with ExitStack() as stack:
        def rows(file):
            return _lines(stack.enter_context(file.open(encoding="utf-8-sig")))
        first = rows(path)
        if path.name != "silver_filled.jsonl" or not marker.is_file():
            yield from first
            return
        order = json.loads(marker.read_text(encoding="utf-8"))["order"]
        streams = {"0": first, "1": rows(no_ocr_folder(path.parent) / path.name)}
        for group in order:
            line = next(streams[group], None)
            if line is None:
                raise ValueError(f"Missing image records: {path}")
            yield line
        if any(next(stream, None) for stream in streams.values()):
            raise ValueError(f"Unexpected image records: {path}")


def _identity(row):
    return row["document_id"], row["version_id"]


def split_images(folder):
    other = no_ocr_folder(folder)
    if (folder / MARKER).exists():
        # A paused job may have completed publication before checkpointing.
        sum(1 for _ in batch_lines(folder / "silver_filled.jsonl"))
        return other
    if other.exists():
        raise FileExistsError(other)
    destinations = {}
    order = []
    with TemporaryDirectory(dir=folder) as scratch:
        stage = Path(scratch)
        second = stage / "without"
        second.mkdir()
        for name in ("silver_filled.jsonl", "silver_base.jsonl", "silver_content.jsonl",
                     "ocr_review.jsonl", "errors.jsonl"):
            path = folder / name
            if not path.exists() and name != "silver_filled.jsonl":
                continue
            with path.open(encoding="utf-8-sig") as source, \
                    (stage / name).open("w", encoding="utf-8", newline="\n") as yes, \
                    (second / name).open("w", encoding="utf-8", newline="\n") as no:
                for line in _lines(source):
                    row = json.loads(line)
                    key = _identity(row)
                    if name == "silver_filled.jsonl":
                        has_text = any(
                            (chunk.get("provenance") or {}).get("stage") in ("ocr", "emf_text")
                            and (chunk.get("content") or "").strip()
                            for chunk in row.get("chunks") or ())
                        group = "0" if has_text else "1"
                        if destinations.setdefault(key, group) != group:
                            raise ValueError(f"Conflicting image identity: {key}")
                        order.append(group)
                    target = yes if destinations[key] == "0" else no
                    target.write(line.rstrip("\r\n") + "\n")
        other.parent.mkdir(parents=True, exist_ok=True)
        second.rename(other)
        for path in stage.iterdir():
            path.replace(folder / path.name)
        (folder / MARKER).write_text(json.dumps({"order": "".join(order)}), encoding="utf-8")
    return other


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("silver", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    silver = args.silver.resolve(strict=True)
    if silver.name != "silver_filled.jsonl":
        parser.error("Expected silver_filled.jsonl")
    if args.prepare:
        from core.processing.ocr_review import export_clean_content, separate_image_ocr_details
        separate_image_ocr_details(silver)
        export_clean_content(silver)
    print(split_images(silver.parent))
