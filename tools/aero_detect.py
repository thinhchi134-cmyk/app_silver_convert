"""CLI AERO — Phase 03 detection (độc lập với legacy OCR pipeline).

Lệnh:
    python tools/aero_detect.py detect <image> [--config <json>]
            [--detector-config <json>] [--out <json>] [--device gpu:0|cpu|auto]
            [--batch K] [--scales ctx,native,...] [--no-residual]
    python tools/aero_detect.py detect-manifest <manifest.json>
            [--out-dir data/benchmarks/phase03-sanity20]
            [--modes ctx_only,native,ctx_native,multiscale]
            [--config <json>] [--detector-config <json>] [--limit N]
            [--device gpu:0] [--batch K]

- `detect`: chạy detection MỘT ảnh (adapter thật PP-OCRv5_server_det, detection
  only — recognition model KHÔNG init), in DetectionResult JSON (metadata-only,
  không pixel) + ResidualReport foundation (trừ khi --no-residual).
- `detect-manifest`: benchmark 4 chế độ ĐỘC LẬP trên manifest (mặc định tái sử
  dụng sanity-20): ctx_only / native / ctx_native / multiscale. Mỗi chế độ một
  InferenceCache fresh (không warm lẫn nhau — so sánh trung thực); adapter dùng
  chung (init một lần, ghi nhận init latency). Artifact ghi vào --out-dir mới
  (mặc định data/benchmarks/phase03-sanity20 — THƯ MỤC RIÊNG, không sửa
  artifact phase00b/phase01/phase02). EMF → not_applicable, báo riêng.

So sánh với legacy: chỉ khi per_image.jsonl của run legacy tồn tại (rows) —
số candidate so với số dòng legacy là CHỈ SỐ SỐ LƯỢNG, không phải độ chính xác.
Không có GT ⇒ precision/recall/F1 = null. Nhiều candidate hơn ≠ recall tốt hơn.

Không có claim độ chính xác OCR; geometry legacy là neo tham chiếu tài liệu
hoá, không phải cấu hình validate tối ưu (DEVELOPMENT_RULES).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero import AERO_VERSION  # noqa: E402
from core.aero.imaging.metrics import summarize_region_values  # noqa: E402
from core.aero.types import AeroConfig, sha256_file  # noqa: E402

DEFAULT_OUT_DIR = Path("data/benchmarks/phase03-sanity20")
DEFAULT_MANIFEST = Path("data/benchmarks/sanity-20/manifest.json")
LEGACY_PER_IMAGE = Path("data/benchmarks/sanity-20/run/per_image.jsonl")

MODES = ("ctx_only", "native", "ctx_native", "multiscale")


def _safe_filename(key: str) -> str:
    import re
    return re.sub(r'[\\/:*?"<>|\s]+', "_", key).strip("_") or "entry"


def _load_config(path: str | None) -> AeroConfig:
    if not path:
        return AeroConfig()
    return AeroConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _load_detector_config(path: str | None, device: str):
    from core.aero.regions.detection import DetectorConfig
    if path:
        cfg = DetectorConfig.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8")))
    else:
        cfg = DetectorConfig()
    if device:
        cfg = DetectorConfig(**{**cfg.to_dict(), "device": device})
    return cfg


def _exp_scale_ids(config: AeroConfig) -> tuple:
    """scale_id của các experimental scale — khớp công thức resolution.py."""
    return tuple(f"exp_{i}_{float(v):g}"
                 for i, v in enumerate(tuple(getattr(config, "experimental_scales", ()) or ())))


def _mode_scale_ids(mode: str, config: AeroConfig) -> tuple | None:
    if mode == "ctx_only":
        return ("ctx",)
    if mode == "native":
        return ("native",)
    if mode == "ctx_native":
        return ("ctx", "native")
    if mode == "multiscale":
        return ("ctx", "native") + _exp_scale_ids(config)
    raise ValueError(f"mode không hỗ trợ: {mode}")


def _mode_config(mode: str, base: AeroConfig) -> AeroConfig:
    """Biến thể config Deterministic cho từng mode (chỉ hình học/scale, không
    threshold nào bị bịa thêm)."""
    from dataclasses import replace
    if mode == "ctx_only":
        return replace(base, context_enabled=True)
    if mode == "native":
        return replace(base, context_enabled=False)
    if mode == "multiscale":
        return replace(base, context_enabled=True, multiscale=True)
    return replace(base, context_enabled=True)


def _rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001
        return None


def _gpu_versions() -> dict:
    out = {}
    try:
        import paddleocr
        out["paddleocr"] = getattr(paddleocr, "__version__", None)
    except Exception:  # noqa: BLE001
        out["paddleocr"] = None
    try:
        from importlib.metadata import version
        out["paddlex"] = version("paddlex")
    except Exception:  # noqa: BLE001
        out["paddlex"] = None
    try:
        import paddle
        out["paddle"] = paddle.version.full_version
        out["cuda_compiled"] = bool(paddle.device.is_compiled_with_cuda())
        if out["cuda_compiled"]:
            out["cuda_devices"] = paddle.device.cuda.device_count()
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        out["torch"] = None
    return out


# ---------------------------------------------------------------------------
# detect — một ảnh
# ---------------------------------------------------------------------------

def _cmd_detect(args) -> int:
    from core.aero.controller import plan_from_outcome
    from core.aero.regions.det_paddle_ppocr import PaddlePPDetAdapter, SCORE_SEMANTICS
    from core.aero.regions.detect_stage import run_detection
    from core.aero.regions.detection import DetectorConfig
    from core.aero.recognizers.inference_cache import InferenceCache
    from core.aero.imaging.loader import load_image
    from core.aero.regions.residual import build_residual_report

    config = _load_config(args.config)
    detector_config = _load_detector_config(args.detector_config, args.device)
    scales = tuple(s.strip() for s in args.scales.split(",")) if args.scales else None

    adapter = PaddlePPDetAdapter(detector_config)
    t0 = time.perf_counter()
    try:
        result = run_detection(
            args.image, config=config, detector_config=detector_config,
            adapter=adapter, cache=InferenceCache(),
            inference_batch_size=max(1, args.batch or 1),
            score_semantics=SCORE_SEMANTICS, scale_ids=scales)
    finally:
        adapter.close()
    payload = {"detection": result.to_dict(), "total_seconds": round(time.perf_counter() - t0, 4)}
    if not args.no_residual:
        try:
            outcome = load_image(args.image, config)
            plan_result = plan_from_outcome(outcome, config)
            if plan_result.plan is not None:
                payload["residual"] = build_residual_report(result, plan_result.plan).to_dict()
            else:
                payload["residual"] = {"error": f"plan state={plan_result.state}"}
        except Exception as exc:  # noqa: BLE001 — residual là phần bổ trợ
            payload["residual"] = {"error": f"{type(exc).__name__}: {exc}"}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"state={result.state} -> {out}")
    else:
        print(text)
    return 0 if result.state in ("success", "partial", "not_applicable") else 1


# ---------------------------------------------------------------------------
# detect-manifest — benchmark 4 modes
# ---------------------------------------------------------------------------

def _entry_summary(res, latency: float, rss) -> dict:
    r = res.report
    return {
        "state": res.state, "latency_seconds": round(latency, 4), "rss_mb": rss,
        "planned_tiles": r.planned_tiles, "processed_tiles": r.processed_tiles,
        "unprocessed_tiles": list(r.unprocessed_tiles), "tiles_by_scale": r.tiles_by_scale,
        "accepted_candidates": r.accepted_candidates,
        "rejected_candidates": r.rejected_candidates, "score_stats": r.score_stats,
        "budget_status": r.budget_status, "limiting_budgets": list(r.limiting_budgets),
        "partial_reasons": list(r.partial_reasons), "gpu_memory_mb": r.gpu_memory_mb,
        "device": r.device, "init_seconds": r.init_seconds,
        "predict_seconds": r.predict_seconds, "n_batches": len(res.batches),
        "cache_hits_total": sum(b.cache_hits for b in res.batches),
    }


def _event_counts(results) -> dict:
    counts: dict = {}
    for res in results:
        for ev in res.events:
            d = ev.to_dict()
            key = f"{d['level']}:{d['code']}"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _mode_summary(entries: list, results: list, rss_samples: list) -> dict:
    states: dict = {}
    for e in entries:
        states[e["state"]] = states.get(e["state"], 0) + 1
    accepted = sum(e["accepted_candidates"] for e in entries if e["state"] != "not_applicable")
    rejected = sum(e["rejected_candidates"] for e in entries if e["state"] != "not_applicable")
    latencies = [e["latency_seconds"] for e in entries if e["state"] not in (None, "not_applicable")]
    predicts = [e["predict_seconds"] for e in entries
                if e["state"] not in (None, "not_applicable") and e["predict_seconds"]]
    gpu = [e["gpu_memory_mb"] for e in entries if e.get("gpu_memory_mb")]
    by_scale: dict = {}
    for e in entries:
        for sid, n in (e.get("tiles_by_scale") or {}).items():
            by_scale[sid] = by_scale.get(sid, 0) + n
    return {
        "state_counts": states,
        "accepted_candidates": accepted, "rejected_candidates": rejected,
        "tiles_processed_by_scale": by_scale,
        "latency_seconds": summarize_region_values(latencies) if latencies else None,
        "predict_seconds": summarize_region_values(predicts) if predicts else None,
        "gpu_memory_mb": ({
            "alloc_min": min(g["allocated"] for g in gpu),
            "alloc_max": max(g["allocated"] for g in gpu),
            "reserved_min": min(g["reserved"] for g in gpu),
            "reserved_max": max(g["reserved"] for g in gpu),
        } if gpu else None),
        "budget_exhausted": sum(1 for e in entries if e.get("budget_status") == "exhausted"),
        "partial": sum(1 for e in entries if e["state"] == "partial"),
        "failed": sum(1 for e in entries if e["state"] == "failed"),
        "event_code_counts": _event_counts(results),
        "rss_samples": rss_samples,
    }


def _legacy_rows() -> dict | None:
    """Số dòng OCR legacy theo key — chỉ đọc artifact Phase 00B sẵn có
    (KHÔNG chạy lại legacy, KHÔNG sửa artifact)."""
    if not LEGACY_PER_IMAGE.is_file():
        return None
    rows = {}
    for line in LEGACY_PER_IMAGE.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
            if item.get("key") is not None:
                rows[item["key"]] = item.get("rows")
        except json.JSONDecodeError:
            continue
    return rows or None


def _cmd_detect_manifest(args) -> int:
    from core.aero.regions.det_paddle_ppocr import PaddlePPDetAdapter, SCORE_SEMANTICS
    from core.aero.regions.detect_stage import run_detection
    from core.aero.recognizers.inference_cache import InferenceCache

    base_config = _load_config(args.config)
    detector_config = _load_detector_config(args.detector_config, args.device)
    modes = tuple(m.strip() for m in args.modes.split(",")) if args.modes else MODES
    for m in modes:
        if m not in MODES:
            print(f"mode không hỗ trợ: {m} (có: {','.join(MODES)})", file=sys.stderr)
            return 2

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("entries", [])
    if args.limit:
        entries = entries[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # adapter dùng chung — init MỘT lần (ghi nhận init latency; các mode sau
    # inference ở trạng thái warm model, ghi rõ trong report)
    from core.aero.regions.detectors import DetectorInitError
    adapter = PaddlePPDetAdapter(detector_config)
    try:
        adapter.initialize()
    except DetectorInitError as exc:
        print(json.dumps({"state": "failed", "error": exc.to_dict()}, ensure_ascii=False))
        return 1
    identity = adapter.identity
    init_seconds = adapter.init_seconds
    print(f"detector init: {init_seconds}s  model={identity.model_name}  "
          f"device={adapter.resolved_device}")

    t_start = time.perf_counter()
    mode_reports: dict = {}
    all_results: dict = {}
    try:
        for mode in modes:
            config = _mode_config(mode, base_config)
            scale_ids = _mode_scale_ids(mode, config)
            cache = InferenceCache(max_entries=64)   # fresh per mode — so sánh trung thực
            mode_dir = out_dir / f"mode_{mode}"
            mode_dir.mkdir(parents=True, exist_ok=True)
            mode_entries, mode_results, rss_samples = [], [], []
            print(f"\n=== mode {mode} (scale_ids={scale_ids}) ===")
            for i, entry in enumerate(entries, 1):
                key = entry.get("key") or f"entry_{i:03d}"
                path = entry.get("path")
                sha_ok = None
                if not path or not Path(path).is_file():
                    sha_ok = False
                    summary = {"state": "failed", "error": "file_missing"}
                    res = None
                else:
                    if entry.get("sha256"):
                        try:
                            sha_ok = sha256_file(path) == entry["sha256"]
                        except OSError:
                            sha_ok = False
                    if sha_ok is False:
                        summary = {"state": "failed", "error": "sha256_mismatch"}
                        res = None
                    else:
                        t0 = time.perf_counter()
                        res = run_detection(
                            path, config=config, detector_config=detector_config,
                            adapter=adapter, cache=cache,
                            inference_batch_size=max(1, args.batch or 1),
                            score_semantics=SCORE_SEMANTICS, scale_ids=scale_ids)
                        latency = time.perf_counter() - t0
                        rss = _rss_mb()
                        rss_samples.append({"key": key, "rss_mb": rss,
                                            "t_offset_s": round(time.perf_counter() - t_start, 1)})
                        summary = _entry_summary(res, latency, rss)
                        (mode_dir / f"{_safe_filename(key)}.json").write_text(
                            res.to_json(indent=2), encoding="utf-8")
                summary_with_key = {"key": key, "sha_verified": sha_ok, **summary}
                mode_entries.append(summary_with_key)
                if res is not None:
                    mode_results.append(res)
                print(f"[{i}/{len(entries)}] {mode} {key}: {summary['state']}"
                      + (f"  accepted={summary.get('accepted_candidates')}"
                         if summary.get("state") not in (None, "failed") else ""))
            mode_reports[mode] = {
                "config": config.to_dict(), "scale_ids": list(scale_ids or ()),
                "summary": _mode_summary(mode_entries, mode_results, rss_samples),
                "entries": mode_entries,
                "cache_final_stats": cache.stats(),
            }
            all_results[mode] = mode_results
    finally:
        adapter.close()

    legacy_rows = _legacy_rows()
    comparison = []
    for mode in modes:
        row = {"mode": mode}
        for e in mode_reports[mode]["entries"]:
            row[e["key"]] = {
                "state": e.get("state"),
                "accepted": e.get("accepted_candidates"),
                "rejected": e.get("rejected_candidates"),
                "legacy_rows": (legacy_rows or {}).get(e["key"]),
            }
        comparison.append(row)

    report = {
        "report_version": "phase03-detect-1",
        "aero_version": AERO_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path),
                     "entries_requested": len(entries)},
        "environment": {"python": sys.version.split()[0],
                        "platform": platform.platform(), **_gpu_versions()},
        "detector": {"identity": identity.to_dict(), "config": detector_config.to_dict(),
                     "capabilities": adapter.capabilities().to_dict(),
                     "init_seconds_cold": init_seconds,
                     "note": "adapter init MỘT lần dùng chung mọi mode; mode sau "
                             "inference ở trạng thái warm model — ghi nhận tường minh."},
        "modes": mode_reports,
        "mode_comparison_by_entry": comparison,
        "legacy_row_counts": (
            {"source": str(LEGACY_PER_IMAGE), "rows": legacy_rows,
             "note": "số dòng OCR legacy từ artifact Phase 00B (chỉ đọc); so sánh "
                     "candidate-vs-row là CHỈ SỐ SỐ LƯỢNG, không phải độ chính xác."}
            if legacy_rows else
            {"available": False, "reason": f"không tìm thấy {LEGACY_PER_IMAGE}"}),
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "disclaimer": (
            "Phase 03 detection-only benchmark. Không ground truth đã verify ⇒ "
            "precision/recall/F1 = null (không tính, không ước). Nhiều candidate "
            "hơn KHÔNG tự động nghĩa là recall tốt hơn. Output engine-filtered "
            "(raw probability map không public). Coverage hình học ≠ phát hiện đủ "
            "chữ. EMF: not_applicable (ngoài phạm vi raster). Metadata-only — "
            "không persist pixel/nội dung ảnh."),
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport -> {out_dir / 'report.json'}")
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_det = sub.add_parser("detect", help="detection một ảnh (adapter thật)")
    p_det.add_argument("image")
    p_det.add_argument("--config", help="file JSON cấu hình AeroConfig")
    p_det.add_argument("--detector-config", help="file JSON DetectorConfig")
    p_det.add_argument("--out", help="ghi JSON ra file thay vì stdout")
    p_det.add_argument("--device", default=None, help="gpu:0 | cpu | auto (mặc định auto)")
    p_det.add_argument("--batch", type=int, default=1, help="số tile mỗi lần inference")
    p_det.add_argument("--scales", help="chỉ chạy các scale này (vd: ctx,native)")
    p_det.add_argument("--no-residual", action="store_true", help="bỏ ResidualReport")
    p_det.set_defaults(func=_cmd_detect)

    p_man = sub.add_parser("detect-manifest", help="benchmark modes trên manifest")
    p_man.add_argument("manifest", nargs="?", default=str(DEFAULT_MANIFEST))
    p_man.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_man.add_argument("--modes", help=f"comma-separated: {','.join(MODES)}")
    p_man.add_argument("--config", help="file JSON cấu hình AeroConfig gốc")
    p_man.add_argument("--detector-config", help="file JSON DetectorConfig")
    p_man.add_argument("--limit", type=int, help="chỉ N entry đầu (smoke)")
    p_man.add_argument("--device", default=None)
    p_man.add_argument("--batch", type=int, default=1)
    p_man.set_defaults(func=_cmd_detect_manifest)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())