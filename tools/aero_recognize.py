"""CLI AERO — Phase 07 multi-engine recognition (độc lập legacy OCR pipeline).

Lệnh:
    python tools/aero_recognize.py recognize <image>
            [--policy primary_only|adaptive|bounded_compare]
            [--primary paddle_rec] [--engines tesseract_rec,vietocr_rec]
            [--device gpu:0|cpu|auto] [--config <json>]
            [--max-regions N] [--max-inference-calls N] [--out <json>]
    python tools/aero_recognize.py recognize-replay <phase05.json> --source <image>
            [các cờ như recognize]
    python tools/aero_recognize.py recognize-manifest [manifest.json]
            [--out-dir data/benchmarks/phase07-sanity20]
            [--modes primary_only,adaptive,bounded_compare] [--limit N]
            [--device gpu:0] [--config <json>]

- `recognize`: chạy full AERO flow (detect → arbitrate → reconstruct →
  preprocess → recognize) MỘT ảnh, in RecognitionResult JSON. Pixel chỉ sống
  in-process; JSON metadata-only.
- `recognize-replay`: offline replay từ artifact Phase 05 (arbitration JSON) +
  ảnh nguồn — bỏ qua detection. Artifact Phase 06 KHÔNG đủ để replay (buffer
  pixel không persist — Amendment 7), phải chạy lại preprocess từ Phase 05.
- `recognize-manifest`: benchmark 3 policy ĐỘC LẬP trên manifest (mặc định
  sanity-20). Detection+preprocess chạy MỘT lần mỗi ảnh (buffers dùng chung
  các mode — trung thực); mỗi mode một InferenceCache fresh. Adapter dùng
  chung trong mode (init một lần, ghi init latency). Artifact ghi vào
  --out-dir RIÊNG (mặc định data/benchmarks/phase07-sanity20), không sửa
  artifact phase cũ.

Không có GT ⇒ CER/WER = null trong report (A3) — không fabricate; so sánh
cross-engine chỉ bằng agreement/thống kê số lượng, KHÔNG so raw confidence.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero.recognizers.recognition import REC_POLICIES, RecognitionOptions  # noqa: E402
from core.aero.types import sha256_file  # noqa: E402

DEFAULT_OUT_DIR = Path("data/benchmarks/phase07-sanity20")
DEFAULT_MANIFEST = Path("data/benchmarks/sanity-20/manifest.json")
MODES = ("primary_only", "adaptive", "bounded_compare")


def _memory_sample():
    try:
        import psutil
        sample = psutil.Process().memory_info()
        return dict(rss_bytes=sample.rss,
                    peak_wset_bytes=getattr(sample, "peak_wset", None))
    except (ImportError, OSError):
        return None


def _load_options(args) -> RecognitionOptions:
    data = {}
    if args.config:
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    # recognize-manifest không có --policy (policy theo --modes từng vòng lặp)
    policy = getattr(args, "policy", None)
    if policy:
        data.setdefault("policy", policy)
    if args.primary:
        data["primary_engine"] = args.primary
    if args.engines:
        data["fallback_engines"] = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    return RecognitionOptions(**data)


def _build_adapters(names, device):
    """Tạo adapter inject cho các engine được yêu cầu. 'vietocr_rec' yêu cầu
    plug-in ngoài core/aero (isolation) — import tools.aero_rec_vietocr."""
    from core.aero.recognizers.rec_adapters import create_recognizer
    adapters = {}
    for name in names:
        if name == "vietocr_rec":
            from tools.aero_rec_vietocr import VietOcrRecAdapter
            adapters.setdefault(name, VietOcrRecAdapter())
            continue
        if name == "paddle_rec":
            from core.aero.recognizers.rec_paddle import PaddleRecAdapter, PaddleRecConfig
            adapters.setdefault(name, PaddleRecAdapter(PaddleRecConfig(device=device)))
            continue
        adapters.setdefault(name, create_recognizer(name))
    return adapters


def _close_adapters(adapters):
    for adapter in adapters.values():
        try:
            adapter.close()
        except Exception:  # noqa: BLE001 — cleanup không fail CLI
            pass


def _budget(args):
    from core.aero.recognizers.recognition import RecognitionBudget
    return RecognitionBudget(max_regions=args.max_regions,
                             max_inference_calls=args.max_inference_calls)


def _cmd_recognize(args) -> int:
    from core.aero.controller import detect_and_recognize
    options = _load_options(args)
    names = [options.primary_engine, *options.fallback_engines]
    adapters = _build_adapters(names, args.device)
    try:
        result = detect_and_recognize(Path(args.image), recognition_options=options,
                                      recognition_budget=_budget(args), adapters=adapters)
    finally:
        _close_adapters(adapters)
    payload = result.to_dict()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(json.dumps({"state": payload["state"], "out": args.out}, ensure_ascii=False))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    return 0 if payload["state"] in ("success", "partial") else 1


def _cmd_recognize_replay(args) -> int:
    from core.aero.imaging.preprocessing import PreprocessingConfig, preprocess
    from core.aero.recognizers.rec_stage import recognize_regions
    options = _load_options(args)
    names = [options.primary_engine, *options.fallback_engines]
    adapters = _build_adapters(names, args.device)
    try:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
        cfg = (PreprocessingConfig(**json.loads(Path(args.preprocessing_config).read_text()))
               if getattr(args, "preprocessing_config", None) else PreprocessingConfig())
        prepared = preprocess(data, Path(args.source), cfg)
        result = recognize_regions(prepared, options, _budget(args), adapters=adapters)
    finally:
        _close_adapters(adapters)
    payload = result.to_dict()
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(json.dumps({"state": payload["state"], "out": args.out}, ensure_ascii=False))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    return 0 if payload["state"] in ("success", "partial") else 1


def _cmd_recognize_manifest(args) -> int:
    from core.aero.controller import detect_and_preprocess
    from core.aero.recognizers.inference_cache import InferenceCache
    from core.aero.imaging.preprocessing import preprocess, PreprocessingConfig
    from core.aero.recognizers.rec_stage import recognize_regions

    modes = tuple(m.strip() for m in args.modes.split(",")) if args.modes else MODES
    for m in modes:
        if m not in MODES:
            print(f"mode không hỗ trợ: {m} (có: {','.join(MODES)})", file=sys.stderr)
            return 2
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = manifest.get("entries", [])
    if args.limit:
        entries = entries[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_options = _load_options(args)

    mode_reports: dict = {}
    for mode in modes:
        mode_dir = out_dir / f"mode_{mode}"
        mode_dir.mkdir(parents=True, exist_ok=True)
        options = RecognitionOptions(**{**base_options.to_dict(), "policy": mode})
        names = [options.primary_engine, *options.fallback_engines]
        adapters = _build_adapters(names, args.device)
        mode_entries = []
        first_engines = []
        t_mode = time.perf_counter()
        print(f"\n=== mode {mode} (engines={names}) ===")
        try:
            for i, entry in enumerate(entries, 1):
                key = entry.get("key") or f"entry_{i:03d}"
                path = entry.get("path")
                t0 = time.perf_counter()
                if not path or not Path(path).is_file():
                    mode_entries.append(dict(key=key, state="failed", error="file_missing"))
                    continue
                if entry.get("sha256"):
                    try:
                        if sha256_file(path) != entry["sha256"]:
                            mode_entries.append(dict(key=key, state="failed",
                                                     error="sha256_mismatch"))
                            continue
                    except OSError:
                        mode_entries.append(dict(key=key, state="failed",
                                                 error="sha256_unreadable"))
                        continue
                try:
                    prepared = detect_and_preprocess(Path(path))
                except Exception as exc:  # noqa: BLE001 — entry lỗi không sập harness
                    mode_entries.append(dict(key=key, state="failed",
                                             error=f"preprocess:{type(exc).__name__}:{exc}"))
                    continue
                cache = InferenceCache(max_entries=64)  # fresh per mode
                result = recognize_regions(prepared, options, _budget(args),
                                           cache=cache, adapters=adapters)
                if not first_engines:
                    first_engines = list(result.report.engines)
                payload = result.to_dict()
                target = mode_dir / f"{key}.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("w", encoding="utf-8") as stream:
                    json.dump(payload, stream, ensure_ascii=False, allow_nan=False)
                rep = payload["report"]
                mode_entries.append(dict(
                    key=key, state=payload["state"], seconds=round(time.perf_counter() - t0, 3),
                    regions=rep["regions_total"], recognized=rep["regions_recognized"],
                    unreadable=rep["regions_unreadable"], candidates=rep["candidates"],
                    agreement_groups=rep["agreement_groups"], cache=rep["cache"],
                    memory=_memory_sample(),
                    cer_wer=None,   # chưa có GT verified (A3) — không fabricate
                    out=target.name))
                print(f"[{i}/{len(entries)}] {key}: {payload['state']} "
                      f"recognized={rep['regions_recognized']}/{rep['regions_total']} "
                      f"candidates={rep['candidates']}")
        finally:
            _close_adapters(adapters)
        mode_reports[mode] = dict(
            engines=[dict(engine=e["engine"], model=e["model_name"],
                          checkpoint=e["checkpoint_sha256"])
                     for e in first_engines] if first_engines else [],
            entries=mode_entries, seconds=round(time.perf_counter() - t_mode, 3),
            states={s: sum(1 for e in mode_entries if e.get("state") == s)
                    for s in ("success", "partial", "failed", "not_applicable")},
            note=("CER/WER=null: chưa có GT verified (A3). So sánh cross-engine chỉ "
                  "dùng agreement/số lượng — raw confidence chưa calibration, "
                  "cấm so trực tiếp (spec Phase 07 §1)."))
    summary = dict(version="aero-recognition-07-cli", modes=modes,
                   manifest=str(args.manifest), limit=args.limit,
                   gt_status="unavailable (A3) — cer/wer null",
                   **{m: dict(seconds=r["seconds"], states=r["states"],
                              entries=len(r["entries"]))
                      for m, r in mode_reports.items()})
    report_path = out_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(dict(summary=summary, modes=mode_reports), stream,
                  ensure_ascii=False, indent=1, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--policy", default="primary_only", choices=list(REC_POLICIES))
        p.add_argument("--primary", default="paddle_rec")
        p.add_argument("--engines", default=None,
                       help="fallback engines, comma-separated (vd: tesseract_rec,"
                            "vietocr_rec). Mặc định: tesseract_rec")
        p.add_argument("--device", default="auto", help="device cho paddle rec")
        p.add_argument("--config", help="file JSON RecognitionOptions (flags override)")
        p.add_argument("--max-regions", type=int, default=None)
        p.add_argument("--max-inference-calls", type=int, default=None)
        p.add_argument("--out", help="ghi JSON ra file thay vì stdout")

    p_rec = sub.add_parser("recognize", help="full AERO flow một ảnh")
    p_rec.add_argument("image")
    common(p_rec)
    p_rec.set_defaults(fn=_cmd_recognize)

    p_rep = sub.add_parser("recognize-replay", help="replay từ Phase 05 JSON + source")
    p_rep.add_argument("input")
    p_rep.add_argument("--source", required=True, help="ảnh nguồn đã verify sha")
    p_rep.add_argument("--preprocessing-config", help="file JSON PreprocessingConfig")
    common(p_rep)
    p_rep.set_defaults(fn=_cmd_recognize_replay)

    p_man = sub.add_parser("recognize-manifest", help="benchmark 3 policy trên manifest")
    p_man.add_argument("manifest", nargs="?", default=str(DEFAULT_MANIFEST))
    p_man.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_man.add_argument("--modes", help=f"comma-separated: {','.join(MODES)}")
    p_man.add_argument("--limit", type=int)
    p_man.add_argument("--primary", default="paddle_rec")
    p_man.add_argument("--engines", default=None)
    p_man.add_argument("--device", default="auto")
    p_man.add_argument("--config", help="file JSON RecognitionOptions (flags override)")
    p_man.add_argument("--max-regions", type=int, default=None)
    p_man.add_argument("--max-inference-calls", type=int, default=None)
    p_man.set_defaults(fn=_cmd_recognize_manifest)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())