"""Local image collection builder and cosine retrieval."""
import argparse
import hashlib
import json
import os
import sys
import sqlite3
from contextlib import closing, nullcontext
from datetime import datetime
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageStat

from .search_silver import (DEFAULT_MODEL, IMAGE_EXT, device_choice, image_features,
                            load_vision, normalize, read_records, text_feature, to_numpy_feature)

from .caption_profiles import priority_fields
from .construction_phase import render_caption
from .image_context import attach, camera_name, caption_hints, clean, combine, read_metadata
from .image_observations import RENDERER, describe, inspect_work_item

TEXT_MODEL = "intfloat/multilingual-e5-small"


class Encoders:
    def __init__(self, device):
        self.device = device_choice(device)

    @cached_property
    def vision(self):
        return load_vision(DEFAULT_MODEL, self.device)

    @cached_property
    def language(self):
        from transformers import AutoModel, AutoTokenizer
        return (AutoTokenizer.from_pretrained(TEXT_MODEL),
                AutoModel.from_pretrained(TEXT_MODEL).to(self.device).eval())

    def visual(self, image):
        return image_features(*self.vision, [image], self.device)[0]

    def caption_features(self, sentences):
        import torch
        processor, model = self.vision
        inputs = processor(text=sentences, padding="max_length", truncation=True,
                           return_tensors="pt")
        with torch.inference_mode():
            return to_numpy_feature(model.get_text_features(
                **{k: v.to(self.device) for k, v in inputs.items()}))

    def text(self, value, query=False):
        import torch
        tokenizer, model = self.language
        batch = tokenizer(("query: " if query else "passage: ") + value,
                          max_length=512, truncation=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            pooled = model(**batch).last_hidden_state.mean(dim=1)
        return normalize(pooled.cpu().numpy())[0]


def rank_caption(row, enc, visual):
    """Score only observed content, never filenames, metadata or inferred work."""
    candidates = list(dict.fromkeys(row.get("visual_sentences", [])))
    if not candidates:
        return
    scores = enc.caption_features(candidates) @ visual
    order = np.argsort(-scores, kind="stable")
    row["caption_scores"] = {candidates[i]: float(scores[i]) for i in order}
    work = row.get("work_inference")
    support = work.get("support", []) if work else []
    chosen = set(support)
    fields = row.get("sentences_by_field", {})
    for field in priority_fields(row.get("category")):
        if field in fields and len(chosen) < 4:
            chosen.add(fields[field])
    for i in order:
        if len(chosen) >= 4:
            break
        chosen.add(candidates[i])
    selected = [candidates[i] for i in order if candidates[i] in chosen]
    row["visual_sentences"] = selected
    row["description"] = render_caption(selected, work)


def inspect_image(path):
    with Image.open(path) as src:
        exif = src.getexif()
        date = exif.get_ifd(34665).get(36867) or exif.get(36867)
        try:
            date = datetime.strptime(str(date), "%Y:%m:%d %H:%M:%S").isoformat()
        except ValueError:
            date = None
        image = ImageOps.exif_transpose(src).convert("RGB")
    gray = image.convert("L")
    pixels = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    dhash = np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes().hex()
    return image, {"captured_at": date, "exif_artist": clean(exif.get(315)),
                   "camera": camera_name(exif.get(271), exif.get(272)),
                   "dhash": dhash, "width": image.width, "height": image.height,
                   "image_quality": {"brightness": round(ImageStat.Stat(gray).mean[0], 2),
                                     "contrast": round(ImageStat.Stat(gray).stddev[0], 2)}}


STORE = Path("data/vectors/images.sqlite3")


def open_store(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("""CREATE TABLE IF NOT EXISTS embeddings (
        id TEXT PRIMARY KEY, metadata TEXT NOT NULL,
        visual BLOB NOT NULL, language BLOB NOT NULL)""")
    return db


def caption_tools(row):
    tools = {"vision": row["models"][0]}
    if row.get("caption_scores"):
        tools["caption_embedding"] = DEFAULT_MODEL
    tools["description"] = RENDERER
    tools["metadata"] = "filesystem + Pillow EXIF" + (" + manifest" if row["metadata_matched"] else "")
    if row.get("focus_reader"):
        tools["work_item_check"] = row["focus_reader"]
    if row.get("scene_reader"):
        tools["scene_context"] = row["scene_reader"]
    if row.get("context_model"):
        tools["context"] = row["context_model"]
    if row["review"].get("model"):
        tools["review_attempt"] = row["review"]["model"]
    return tools


def describe_with_context(row, image, path, root, metadata, model, reviewer):
    attach(row, path, root, metadata)
    metadata_needs_review = row.get("requires_review", False)
    row.update(describe(image, model, reviewer, context_hints=caption_hints(row, path)))
    row["requires_review"] |= metadata_needs_review


def fill_image(record, path, root, enc):
    """Fill the Silver envelope while retaining the original manifest identity."""
    from .image_context import key
    model = "qwen3.5:4b"
    image, info = inspect_image(path)
    rel = path.relative_to(root).as_posix()
    row = dict(info, source_path=rel, file_name=path.name, provenance={}, models=[model])
    describe_with_context(row, image, path, root, {key(rel): record}, model, "qwen3.5:9b")
    rank_caption(row, enc, enc.visual(image))
    inspect_work_item(row, image, "qwen3.5:9b")
    combine(row, model)
    prior = record.get("metadata")
    metadata = {**prior, **row["metadata"]} if isinstance(prior, dict) else row["metadata"]
    record.update(description=row["description"], tools=caption_tools(row), metadata=metadata,
                  requires_review=row["requires_review"], page_count=1, content_complete=True,
                  chunks=[{"chunk_no": 1, "page_number": 1, "section_title": "Mô tả ảnh",
                           "content": row["description"], "provenance": {"stage": "image_caption"}}])


def store_record(db, row):
    if row["status"] != "ok":
        return {key: row[key] for key in ("source_path", "status", "error")}
    tools = caption_tools(row)
    if db is None:
        key = row["image_id"]
    else:
        meta = dict(row)
        visual, language = (np.asarray(meta.pop(name), dtype="<f4").tobytes()
                            for name in ("image_vector", "text_vector"))
        payload = json.dumps(meta, ensure_ascii=False, sort_keys=True)
        key = hashlib.sha256(payload.encode() + visual + language).hexdigest()
        with db:
            db.execute("INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?, ?)",
                       (key, payload, visual, language))
        tools.update(image_embedding=DEFAULT_MODEL, text_embedding=TEXT_MODEL)
    return {"id": key, "source_path": row["source_path"], "description": row["description"],
            "tools": tools, "metadata": row["metadata"]}


def collection_rows(args):
    with closing(open_store(args.store)) as db:
        for _, entry in read_records(args.collection):
            if entry.get("status") == "error":
                continue
            if "image_vector" in entry:  # Legacy JSONL
                yield entry
                continue
            result = db.execute("SELECT metadata, visual, language FROM embeddings WHERE id=?",
                                (entry["id"],)).fetchone()
            if result is None:
                raise ValueError(f"Missing embeddings for {entry['source_path']} in {args.store}")
            payload, visual, language = result
            yield dict(json.loads(payload), image_vector=np.frombuffer(visual, dtype="<f4"),
                       text_vector=np.frombuffer(language, dtype="<f4"))


def build(args, enc):
    from core.ai.llm_policy import require_llm
    require_llm()
    root = args.source.resolve(strict=True)
    paths = [root] if root.is_file() else sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT)
    if not paths:
        raise ValueError("No images found")
    metadata = read_metadata(args.metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def progress(**event):
        if os.getenv("SILVER_IMAGE_PROGRESS") == "1":
            print("IMAGE_EVENT", json.dumps(dict(total=len(paths), **event)), flush=True)

    seen = {}
    fingerprints = {}
    errors = 0
    storage = closing(open_store(args.store)) if args.index_vectors else nullcontext()
    with storage as db, args.output.open("x", encoding="utf8") as out:
        for path in paths:
            rel = path.relative_to(root).as_posix() if path != root else path.name
            progress(path=rel)
            row = {"schema_version": 2, "file_name": path.name, "source_path": rel,
                   "models": [args.model, DEFAULT_MODEL, TEXT_MODEL], "chunks": []}
            try:
                with path.open("rb") as fh:
                    hasher = hashlib.sha256()
                    for block in iter(lambda: fh.read(1048576), b""):
                        hasher.update(block)
                    digest = hasher.hexdigest()
                uid = hashlib.sha256((rel + digest).encode()).hexdigest()
                row.update(sha256=digest, image_id=uid, document_id=uid, version_id=uid,
                           duplicate_of=seen.get(digest))
                image, info = inspect_image(path)
                row.update(info)
                fingerprint = int(info["dhash"], 16)
                row["similar_to"] = next((ref for code, ref in fingerprints.items()
                                          if (code ^ fingerprint).bit_count() <= 4), None)
                row["provenance"] = dict(description=RENDERER, detail="vlm", source_path="filesystem")
                row["folder_hint"] = os.environ.get("SILVER_IMAGE_FOLDER_HINT")
                describe_with_context(row, image, path, root, metadata, args.model,
                                      None if args.reviewer == "off" else args.reviewer)
                if args.metadata and not row["metadata_matched"]:
                    row["requires_review"] = True
                visual = enc.visual(image)
                rank_caption(row, enc, visual)
                inspect_work_item(row, image, args.model if args.reviewer == "off" else args.reviewer)
                combine(row, args.model)
                row["chunks"] = [{"content": row["search_text"]}]
                if db is not None:
                    row["image_vector"] = visual.tolist()
                    row["text_vector"] = enc.text(row["search_text"]).tolist()
                row["status"] = "ok"
                fingerprints.setdefault(fingerprint, uid)
                seen.setdefault(digest, uid)
            except Exception as exc:
                errors += 1
                row.update(status="error", error=str(exc))
                print(rel, exc, file=sys.stderr)
            result = store_record(db, row)
            print(json.dumps(result, ensure_ascii=False), file=out, flush=True)
            progress(result=result, review=row.get("requires_review", False),
                     unmatched=bool(args.metadata and row.get("metadata_matched") is False))
    print(f"{len(paths)} images, {errors} errors: {args.output}")
    if errors:
        raise SystemExit(1)


def search(args, enc):
    filters = dict(item.split("=", 1) for item in args.where)
    if args.image:
        visual = enc.visual(inspect_image(args.image)[0])
        language = None
    else:
        visual = text_feature(*enc.vision, args.text, enc.device)
        language = enc.text(args.text, query=True)
    scores = []
    for row in collection_rows(args):
        if row["status"] != "ok" or any(str(row.get(k)) != v for k, v in filters.items()):
            continue
        if row["models"][1:] != [DEFAULT_MODEL, TEXT_MODEL]:
            raise ValueError("Embedding model mismatch")
        scores.append((row["source_path"], row["description"],
                       float(visual @ np.asarray(row["image_vector"])),
                       float(language @ np.asarray(row["text_vector"])) if language is not None else 0))
    if language is None:
        ranked = sorted(scores, key=lambda x: -x[2])
    else:
        fusion = dict.fromkeys(scores, 0.)
        for column in (2, 3):
            for rank, item in enumerate(sorted(scores, key=lambda x: -x[column]), 1):
                fusion[item] += 1 / (60 + rank)
        ranked = sorted(scores, key=lambda x: -fusion[x])
    for path, description, *_ in ranked[:args.k]:
        print(path, description, sep="\t")


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser("build")
    create.set_defaults(run=build)
    create.add_argument("source", type=Path)
    create.add_argument("output", type=Path)
    create.add_argument("--metadata", type=Path)
    create.add_argument("--index-vectors", action="store_true",
                        help="Also build the optional SQLite search index")
    create.add_argument("--model", default="qwen3.5:4b")
    create.add_argument("--reviewer", default="qwen3.5:9b",
                        help="Second vision model for uncertain observations, or off")
    find = commands.add_parser("search")
    find.set_defaults(run=search)
    find.add_argument("collection", type=Path)
    query = find.add_mutually_exclusive_group(required=True)
    query.add_argument("--image", type=Path)
    query.add_argument("--text")
    find.add_argument("--where", action="append", default=[], metavar="KEY=VALUE")
    find.add_argument("-k", type=int, default=5)
    for command in (create, find):
        command.add_argument("--store", type=Path, default=STORE)
        command.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    args = parser.parse_args(argv)
    args.run(args, Encoders(args.device))


if __name__ == "__main__":
    main()

