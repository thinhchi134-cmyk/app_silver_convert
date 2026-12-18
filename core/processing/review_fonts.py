"""Replay offline correction over existing Silver batches in a separate folder."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re

from core.processing.text_correction import clean_silver


def review(source, folder, limit):
    folder.mkdir(parents=True)
    sample = folder / "input.jsonl"
    result = folder / "silver_filled.jsonl"
    files = 0
    with source.open(encoding="utf-8-sig") as rows, sample.open("w", encoding="utf8") as out:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            if limit and not row.get("chunks"):
                continue
            out.write(line.rstrip() + "\n")
            files += 1
            if limit and files >= limit:
                break
    report = clean_silver(sample, output_path=result)
    with sample.open(encoding="utf8") as before, result.open(encoding="utf8") as after, \
            (folder / "changes.jsonl").open("w", encoding="utf8") as changes:
        for left, right in zip(before, after, strict=True):
            original, final = json.loads(left), json.loads(right)
            for x, y in zip(original.get("chunks") or [], final.get("chunks") or [], strict=True):
                a, b = x.get("content"), y.get("content")
                if a == b:
                    continue
                if re.findall(r"\d+", a) != re.findall(r"\d+", b):
                    raise ValueError(f"Changed numbers in {source}, {original.get('file_name')}")
                change = dict(file_path=original.get("file_path"), file_name=original.get("file_name"),
                              page=x.get("page_number"), chunk_no=x.get("chunk_no"),
                              member=(x.get("provenance") or {}).get("archive_member"),
                              original=a, final=b)
                print(json.dumps(change, ensure_ascii=False), file=changes)
    return [files, report["total_chunks"], report["eligible_chunks"], report["changed"], report["unresolved"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Files with chunks per batch, 0 for all rows")
    parser.add_argument("--groups", nargs="+")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("Expected --limit >= 0")
    batches = sorted(args.job.glob("*/*/chunk-*/silver_filled.jsonl"))
    if args.groups:
        batches = [p for p in batches if p.parent.parent.name.rsplit("_", 1)[0] in args.groups]
    if not batches:
        parser.error("No matching Silver batches")
    root = args.job.parent / datetime.now().strftime("font-review-%Y%m%d-%H%M%S-%f")
    root.mkdir()
    print(root.resolve(), flush=True)
    with (root / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch", "files", "chunks", "eligible", "changed", "unresolved"])
        for source in batches:
            batch = source.parent.relative_to(args.job)
            print(batch, flush=True)
            stats = review(source, root / batch, args.limit)
            writer.writerow([batch, *stats])
            stream.flush()
            print(stats, flush=True)


if __name__ == "__main__":
    main()
