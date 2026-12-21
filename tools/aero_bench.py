"""Benchmark A/B: Legacy OCR vs AERO (V2) qua seam compat — Phase 11.

Chạy HAI đường đọc trên cùng một ảnh qua đúng seam công khai:
  - legacy: `open_ocr(mode, minimum, device)` nguyên bản (env tắt).
  - AERO:   `build_compat_ocr(legacy, ...)` với `SILVER_AERO_ENABLED=1` —
    chính object mà wiring open_ocr trả về khi opt-in, kể cả RowMapper và
    fallback per-image.

Đo: độ trễ cold/warm, RSS tiến trình (psutil), coverage (số dòng/ký tự/ảnh),
failure + fallback. CHÍNH XÁC (accuracy) chỉ tính khi có ground truth đã verify
(--gt) — không có GT thì accuracy = null kèm lý do, không bao giờ là 0.

Lệnh:
    python tools/aero_bench.py run <thư-mục-ảnh> [--out <dir>] [--passes 2]
    python tools/aero_bench.py evaluate --run <thư-mục> --gt <gt.jsonl>

Artifact (mặc định data/benchmarks/aero-ab-<thời điểm>/, ngoài Git):
    run_config.json  environment.json  per_image.jsonl  metrics.json  summary.md

Ghi chú phạm vi: chỉ ảnh raster (seam PDF của adapter delegate legacy —
V2-for-PDF là limitation Phase 11, không benchmark ở đây). Không sửa thuật
thuật; công cụ chỉ quan sát, đo và chấm điểm. Metric text dùng chung
normalize/CER/WER của tools/bench_ocr.py.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_ocr  # noqa: E402  (metric/GT/RSS helpers dùng chung)

from core.aero.compat import (AERO_ENABLED_ENV, BUNDLED_ENV,  # noqa: E402
                              build_compat_ocr, resolve_flags)
from core.ocr.ocr_router import open_ocr  # noqa: E402

HARNESS_VERSION = "11-0"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "benchmarks"


def _rows_text(rows) -> str:
    return bench_ocr.rows_text(rows or [])


def _measure(fn):
    """(kết quả, giây, rss_trước, rss_sau) — không bắt exception ở đây."""
    rss0 = bench_ocr.current_rss_mb()
    t0 = time.perf_counter()
    result = fn()
    elapsed = time.perf_counter() - t0
    return result, elapsed, rss0, bench_ocr.current_rss_mb()


def _engine_record(engine_name, ocr, item, passes: int, stats_snapshot=None):
    """Chạy một engine trên một ảnh `passes` lần; lần đầu = cold, còn lại warm."""
    record = {"engine": engine_name, "runs": passes, "failures": [],
              "cold_seconds": None, "warm_seconds": [], "rss_delta_mb": None,
              "rows": 0, "chars": 0, "text": ""}
    latencies, rss_deltas = [], []
    rows = []
    for i in range(max(1, passes)):
        try:
            rows, elapsed, rss0, rss1 = _measure(lambda: ocr.image(str(item.path)))
        except Exception as error:  # noqa: BLE001 — ghi nhận, không dừng benchmark
            record["failures"].append({"pass": i, "error": f"{type(error).__name__}: {error}"})
            continue
        latencies.append(elapsed)
        rss_deltas.append(max(0.0, (rss1 or 0.0) - (rss0 or 0.0)))
    if latencies:
        record["cold_seconds"] = round(latencies[0], 3)
        record["warm_seconds"] = [round(x, 3) for x in latencies[1:]]
        record["rss_delta_mb"] = round(max(rss_deltas), 1) if rss_deltas else None
        record["rows"] = len(rows)
        record["text"] = _rows_text(rows)
        record["chars"] = len(record["text"])
    return record


def cmd_run(args) -> int:
    source = Path(args.source)
    if not source.exists():
        print(f"Không thấy nguồn: {source}")
        return 2
    out_dir = Path(args.out) if args.out else DEFAULT_OUT_DIR / (
        f"aero-ab-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    items = bench_ocr.collect_items(source, include_pdf=False,
                                    exts=bench_ocr.IMAGE_EXTS, limit=args.limit)
    if not items:
        print(f"Không có ảnh nào trong {source}")
        return 2

    legacy_env = {}
    if args.legacy_gui_env:
        legacy_env = {"SILVER_OCR_REGIONS": "1", "SILVER_OCR_ENSEMBLE": "1",
                      "SILVER_OCR_NO_MARKS": "1"}
    saved_env = {k: os.environ.get(k) for k in legacy_env}
    os.environ.update(legacy_env)
    try:
        legacy_ocr = open_ocr(args.mode, args.minimum, args.device)
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    aero_env = {AERO_ENABLED_ENV: "1"}
    if args.no_deskew_first:
        aero_env["SILVER_AERO_NO_DESKEW"] = "1"
    aero_env["SILVER_AERO_LANGUAGE_ROUTING"] = "1" if args.language_routing else "0"
    flags = resolve_flags(aero_env)
    if not flags.enabled:
        print("Cấu hình bench không hợp lệ: AERO phải enabled.")
        return 2
    aero_ocr = build_compat_ocr(legacy_ocr, minimum=args.minimum, env=aero_env)

    per_image_path = out_dir / "per_image.jsonl"
    with per_image_path.open("w", encoding="utf-8") as stream:
        for index, item in enumerate(items, 1):
            stats0 = aero_ocr.stats() if hasattr(aero_ocr, "stats") else None
            legacy_rec = _engine_record("legacy", legacy_ocr, item, args.passes)
            stats1 = aero_ocr.stats() if hasattr(aero_ocr, "stats") else None
            aero_rec = _engine_record("aero", aero_ocr, item, args.passes)
            stats2 = aero_ocr.stats() if hasattr(aero_ocr, "stats") else None
            if stats0 is not None and stats2 is not None:
                aero_rec["fallbacks"] = stats2["fallbacks"] - stats1["fallbacks"]
                aero_rec["runs_reported"] = stats2["runs"] - stats1["runs"]
            entry = {"key": item.key, "path": str(item.path),
                     "legacy": legacy_rec, "aero": aero_rec}
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(f"[{index}/{len(items)}] {item.key} — "
                  f"legacy rows={legacy_rec['rows']} aero rows={aero_rec['rows']}"
                  + (f" fallbacks={aero_rec.get('fallbacks', 0)}" if "fallbacks" in aero_rec else ""))

    metrics = _aggregate(items, per_image_path)
    bench_ocr.write_json(out_dir / "metrics.json", metrics)
    bench_ocr.write_json(out_dir / "run_config.json", {
        "harness": HARNESS_VERSION, "source": str(source), "mode": args.mode,
        "minimum": args.minimum, "device": args.device, "passes": args.passes,
        "legacy_gui_env": bool(args.legacy_gui_env),
        "aero_env": aero_env, "aero_flags": flags.to_dict(),
        "recognition_options": {
            "policy": aero_ocr.recognition_options.policy,
            "primary_engine": aero_ocr.recognition_options.primary_engine,
            "fallback_engines": list(aero_ocr.recognition_options.fallback_engines),
            "deskew_first_angle_deg": aero_ocr.recognition_options.deskew_first_angle_deg,
            "language_routing": aero_ocr.recognition_options.language_routing,
        },
        "gt": None, "created_utc": datetime.now(timezone.utc).isoformat()})
    bench_ocr.write_json(out_dir / "environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "psutil": bench_ocr.current_rss_mb() is not None,
        "bundled_runtime": os.environ.get(BUNDLED_ENV) == "1",
        "created_utc": datetime.now(timezone.utc).isoformat()})
    _write_summary(out_dir, items, metrics)
    print(f"Xong. Artifact: {out_dir}")
    return 0


def _aggregate(items, per_image_path: Path) -> dict:
    per_image = [json.loads(line) for line in
                 per_image_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    engines = {}
    for name in ("legacy", "aero"):
        recs = [entry[name] for entry in per_image]
        cold = [r["cold_seconds"] for r in recs if r["cold_seconds"] is not None]
        warm = [s for r in recs for s in r["warm_seconds"]]
        rss = [r["rss_delta_mb"] for r in recs if r["rss_delta_mb"] is not None]
        failures = [f for r in recs for f in r["failures"]]
        engines[name] = {
            "images": len(recs),
            "latency_cold_seconds": bench_ocr.latency_stats(cold),
            "latency_warm_seconds": bench_ocr.latency_stats(warm),
            "rss_delta_mb": bench_ocr.latency_stats(rss),
            "coverage": {
                "non_empty_rate": round(sum(1 for r in recs if r["rows"] > 0) / len(recs), 3)
                                   if recs else None,
                "rows_per_image": round(sum(r["rows"] for r in recs) / len(recs), 2)
                                   if recs else None,
                "chars_per_image": round(sum(r["chars"] for r in recs) / len(recs), 1)
                                    if recs else None,
            },
            "failures": {"count": len(failures), "examples": failures[:5]},
            "accuracy": None,
            "accuracy_note": "chạy `evaluate --gt <gt.jsonl>` khi có ground truth đã verify",
        }
        if name == "aero":
            engines[name]["fallbacks"] = sum(r.get("fallbacks", 0) for r in recs)
    return {"engines": engines, "gt": None,
            "note": "accuracy null khi chưa có GT verify — không suy diễn từ coverage"}


def cmd_evaluate(args) -> int:
    run_dir = Path(args.run)
    per_image_path = run_dir / "per_image.jsonl"
    if not per_image_path.exists():
        print(f"Không thấy {per_image_path}")
        return 2
    gt_index, issues = bench_ocr.load_gt(Path(args.gt))
    for issue in issues:
        print(f"Cảnh báo GT: {issue}")
    per_image = [json.loads(line) for line in
                 per_image_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = {"engines": {"legacy": {"accuracy": None}, "aero": {"accuracy": None}},
               "gt": str(args.gt), "matched": 0}
    if not gt_index:
        metrics["note"] = "GT rỗng/không hợp lệ — accuracy null (không phải 0 lỗi)."
        bench_ocr.write_json(run_dir / "metrics_accuracy.json", metrics)
        print(metrics["note"])
        return 1
    per_engine = {"legacy": {"cer": [], "wer": [], "exact": 0},
                  "aero": {"cer": [], "wer": [], "exact": 0}}
    matched = 0
    for entry in per_image:
        record = gt_index.get(entry["key"])
        if record is None:
            continue
        matched += 1
        ref = bench_ocr.normalize_text(bench_ocr.gt_reference(record))
        for name in ("legacy", "aero"):
            hyp = bench_ocr.normalize_text(entry[name].get("text", ""))
            cer = bench_ocr.cer(ref, hyp)
            wer = bench_ocr.wer(ref, hyp)
            if cer is not None:
                per_engine[name]["cer"].append(cer)
            if wer is not None:
                per_engine[name]["wer"].append(wer)
            if bench_ocr.exact_match(ref, hyp):
                per_engine[name]["exact"] += 1
    for name, acc in per_engine.items():
        metrics["engines"][name] = {
            "matched_images": matched,
            "cer_mean": round(statistics.fmean(acc["cer"]), 4) if acc["cer"] else None,
            "wer_mean": round(statistics.fmean(acc["wer"]), 4) if acc["wer"] else None,
            "exact_match_rate": round(acc["exact"] / matched, 3) if matched else None,
        }
    metrics["matched"] = matched
    bench_ocr.write_json(run_dir / "metrics_accuracy.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


def _write_summary(out_dir: Path, items, metrics: dict) -> None:
    lines = [f"# AERO A/B benchmark — {len(items)} ảnh", ""]
    for name, m in metrics["engines"].items():
        cold = m["latency_cold_seconds"]["median"]
        warm = m["latency_warm_seconds"]["median"]
        lines.append(f"## {name}")
        lines.append(f"- latency cold median: {cold}s · warm median: {warm}s")
        lines.append(f"- coverage: non-empty {m['coverage']['non_empty_rate']}, "
                     f"rows/ảnh {m['coverage']['rows_per_image']}, "
                     f"ký tự/ảnh {m['coverage']['chars_per_image']}")
        lines.append(f"- failures: {m['failures']['count']}")
        if name == "aero":
            lines.append(f"- fallbacks legacy: {m['fallbacks']}")
        lines.append(f"- accuracy: {m['accuracy']} ({m['accuracy_note']})")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="A/B legacy vs AERO trên thư mục ảnh")
    p_run.add_argument("source")
    p_run.add_argument("--out", help="thư mục artifact (mặc định data/benchmarks/aero-ab-<ts>)")
    p_run.add_argument("--mode", default="paddle", choices=["paddle", "tesseract", "google", "fallback"])
    p_run.add_argument("--minimum", type=float, default=0.85,
                       help="ngưỡng tin cậy tối thiểu (mặc định 0.85 như pipeline)")
    p_run.add_argument("--device", default="cpu")
    p_run.add_argument("--passes", type=int, default=2,
                       help="số lần chạy mỗi engine/ảnh — lần đầu là cold, còn lại warm")
    p_run.add_argument("--limit", type=int, default=0)
    p_run.add_argument("--legacy-gui-env", action="store_true",
                       help="bật regions/ensemble/no_marks cho legacy như GUI mặc định")
    p_run.add_argument("--no-deskew-first", action="store_true")
    p_run.add_argument("--language-routing", action="store_true")
    p_run.set_defaults(func=cmd_run)
    p_eval = sub.add_parser("evaluate", help="tính accuracy từ per_image.jsonl + GT verify")
    p_eval.add_argument("--run", required=True)
    p_eval.add_argument("--gt", required=True)
    p_eval.set_defaults(func=cmd_evaluate)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
