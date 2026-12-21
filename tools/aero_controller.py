"""CLI AERO — Phase 10 Global Controller & Layout (độc lập legacy OCR pipeline).

Lệnh:
    python tools/aero_controller.py run <image>
            [--rec-policy primary_only|adaptive|bounded_compare]
            [--primary paddle_rec] [--engines tesseract_rec,vietocr_rec]
            [--device gpu:0|cpu|auto] [--rec-config <recognition.json>]
            [--config <recovery-options.json>] [--verify-config <verify.json>]
            [--max-regions N] [--max-inference-calls N]
            [--global-inference-calls N] [--max-recovery-attempts N]
            [--max-total-pixels N] [--stage-attempts-limit N]
            [--no-verify] [--no-recovery] [--no-layout] [--no-redetect]
            [--hints <gap-hints.json>] [--out <json>]
    python tools/aero_controller.py run-manifest [manifest.json]
            [--out-dir data/benchmarks/phase10-controller] [--limit N]
            [các cờ như run]

- `run`: full AERO flow HỢP NHẤT một ảnh qua `controller.run_ocr`
  (detect → preprocess → recognize → verify → recover → layout → final rows)
  với state machine + global HARD budgets + cancel/timeout tại stage boundary.
  Khác `aero_recover recover`: reverify PHẢI chạy được (closure tự dựng khi có
  adapters) — recovery candidate có thể đạt `verified` qua cross-engine re-read
  (Amendment 3); layout/reading order UNCALIBRATED (P12) đi kèm uncertainty.
- `run-manifest`: BENCHMARK ENTRY POINT — chạy `run_ocr` trên manifest, ghi
  artifact + report.json vào --out-dir RIÊNG. CHỈ operator chạy (agent không
  chạy benchmark); CER/WER=null (chưa có GT verified — A3).

Bất biến Phase 10: controller là module DUY YẤT ghi final rows; text engine
không bị sửa (verified không overwrite — D13; proposals chỉ nằm ở
`alternatives`); evidence pack metadata-only mặc định (Amendment 7);
hashes ổn định (latency không nằm trong hash); không LLM (llm_calls=0);
không import legacy; output deterministic với cùng input.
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

from core.aero.budgets import GlobalBudgets  # noqa: E402
from core.aero.controller import ControllerOptions, run_ocr  # noqa: E402
from core.aero.recognizers.recognition import REC_POLICIES  # noqa: E402
from core.aero.types import sha256_file  # noqa: E402
from tools.aero_recover import (  # noqa: E402
    _build_det_pool,
    _emit,
    _json_default,
    _load_gap_hints,
    _load_rec_options,
    _load_recovery_options,
    _load_source_array,
    _rec_budget,
)
from tools.aero_recognize import _build_adapters, _close_adapters  # noqa: E402

DEFAULT_MANIFEST = Path("data/benchmarks/sanity-20/manifest.json")
DEFAULT_OUT_DIR = Path("data/benchmarks/phase10-controller")
OK_STATES = ("success", "partial", "degraded", "not_applicable")


def _load_verify_options(args):
    """VerifyOptions từ --verify-config JSON; llm_calls ép 0 (không LLM)."""
    from core.aero.quality.verification import VerifyOptions
    data = {}
    if getattr(args, "verify_config", None):
        data = json.loads(Path(args.verify_config).read_text(encoding="utf-8"))
    data.pop("llm_calls", None)
    return VerifyOptions(**data)


def _global_budgets(args) -> GlobalBudgets:
    return GlobalBudgets(max_inference_calls=args.global_inference_calls,
                         max_recovery_attempts=args.max_recovery_attempts,
                         max_total_pixels=args.max_total_pixels,
                         stage_attempts_limit=args.stage_attempts_limit)


def _controller_options(args) -> ControllerOptions:
    return ControllerOptions(run_verify=not args.no_verify,
                             run_recovery=not args.no_recovery,
                             run_layout=not args.no_layout,
                             global_budgets=_global_budgets(args))


def _close_all(adapters, det_adapters):
    _close_adapters(adapters)
    for adapter in (det_adapters or {}).values():
        try:
            adapter.close()
        except Exception:  # noqa: BLE001 — cleanup không fail CLI
            pass


def _with_language_routing(args, rec_options):
    """--language-routing (policy operator 18/12): bật routing và đảm bảo hai
    engine routing (probe vi + non-vi) được inject vào pool adapters — rec_stage
    chỉ dùng chúng khi được inject (caller owns). Trả về (options, names)."""
    names = [rec_options.primary_engine, *rec_options.fallback_engines]
    if not getattr(args, "language_routing", False):
        return rec_options, names
    from dataclasses import replace
    rec_options = replace(rec_options, language_routing=True)
    # Plug-in VietOCR living ngoài core/aero (isolation C29) — phải được import
    # để đăng ký registry trước khi rec_stage tạo adapter probe.
    try:
        import tools.aero_rec_vietocr  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"--language-routing cần plug-in VietOCR (tools/aero_rec_vietocr.py): {exc}")
    for extra in (rec_options.routing_probe_engine,
                  rec_options.routing_nonvi_engine):
        if extra not in names:
            names.append(extra)
    return rec_options, names


def _with_deskew_first(args, rec_options):
    """--no-deskew-first: tắt rectify-first ladder (C38) — original luôn đứng
    đầu ladder kể cả khi nghiêng đo được. Mặc định deskew-first BẬT
    (deskew_first_angle_deg=2.0) để read nghiêng không bị original chặn."""
    from dataclasses import replace
    if getattr(args, "no_deskew_first", False):
        return replace(rec_options, deskew_first_angle_deg=None)
    return rec_options


def _with_upscale_first(args, rec_options):
    """--no-upscale-first: tắt small-text-first ladder (C40) — original đứng
    đầu kể cả khi chữ nhỏ. Mặc định BẬT (upscale_first_height_px=24.0) để
    rung upscale/context không bị garbage-read của original chặn (cùng lỗi
    cấu trúc C38, trục chiều cao)."""
    from dataclasses import replace
    if getattr(args, "no_upscale_first", False):
        return replace(rec_options, upscale_first_height_px=None)
    return rec_options


def _cmd_run(args) -> int:
    rec_options = _load_rec_options(args)
    rec_options, names = _with_language_routing(args, rec_options)
    rec_options = _with_deskew_first(args, rec_options)
    rec_options = _with_upscale_first(args, rec_options)
    recovery_options = _load_recovery_options(args)
    verify_options = _load_verify_options(args)
    gap_hints = _load_gap_hints(args)
    adapters = _build_adapters(names, args.device)
    det_adapters = None
    source_array = None
    try:
        if not args.no_redetect:
            det_adapters = _build_det_pool(args.device)
            source_array = _load_source_array(args.image)
        result = run_ocr(Path(args.image), options=_controller_options(args),
                         recognition_options=rec_options,
                         recognition_budget=_rec_budget(args),
                         verify_options=verify_options,
                         recovery_options=recovery_options,
                         adapters=adapters, det_adapters=det_adapters,
                         source_array=source_array, gap_hints=gap_hints)
    finally:
        _close_all(adapters, det_adapters)
    payload = result.to_dict()
    _emit(payload, args.out)
    return 0 if payload["state"] in OK_STATES else 1


def _cmd_run_manifest(args) -> int:
    from core.aero.recognizers.inference_cache import InferenceCache

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    entries = manifest.get("entries", [])
    if args.limit:
        entries = entries[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rec_options = _load_rec_options(args)
    rec_options, names = _with_language_routing(args, rec_options)
    rec_options = _with_deskew_first(args, rec_options)
    rec_options = _with_upscale_first(args, rec_options)
    recovery_options = _load_recovery_options(args)
    verify_options = _load_verify_options(args)
    gap_hints = _load_gap_hints(args)
    adapters = _build_adapters(names, args.device)
    det_adapters = None
    print(f"\n=== run-manifest ({len(entries)} entries, engines={names}) ===")
    manifest_entries = []
    t_all = time.perf_counter()
    try:
        if not args.no_redetect:
            det_adapters = _build_det_pool(args.device)
        for i, entry in enumerate(entries, 1):
            key = entry.get("key") or f"entry_{i:03d}"
            path = entry.get("path")
            t0 = time.perf_counter()
            if not path or not Path(path).is_file():
                manifest_entries.append(dict(key=key, state="failed",
                                             error="file_missing"))
                continue
            if entry.get("sha256"):
                try:
                    if sha256_file(path) != entry["sha256"]:
                        manifest_entries.append(dict(key=key, state="failed",
                                                     error="sha256_mismatch"))
                        continue
                except OSError:
                    manifest_entries.append(dict(key=key, state="failed",
                                                 error="sha256_unreadable"))
                    continue
            source_array = None
            if not args.no_redetect:
                source_array = _load_source_array(path)
            try:
                result = run_ocr(Path(path), options=_controller_options(args),
                                 recognition_options=rec_options,
                                 recognition_budget=_rec_budget(args),
                                 verify_options=verify_options,
                                 recovery_options=recovery_options,
                                 adapters=adapters, det_adapters=det_adapters,
                                 source_array=source_array, gap_hints=gap_hints,
                                 cache=InferenceCache(max_entries=64))
            except Exception as exc:  # noqa: BLE001 — entry lỗi không sập harness
                manifest_entries.append(dict(
                    key=key, state="failed",
                    error=f"run_ocr:{type(exc).__name__}:{exc}"))
                continue
            payload = result.to_dict()
            target = out_dir / f"{key}.json"
            with target.open("w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=1,
                          default=_json_default, allow_nan=False)
            rep = payload["report"]
            manifest_entries.append(dict(
                key=key, state=payload["state"],
                seconds=round(time.perf_counter() - t0, 3),
                rows=rep["rows_total"], rows_by_state=rep["rows_by_state"],
                order_basis=rep["stages"].get("layout", {}).get("order_basis"),
                cer_wer=None,  # chưa có GT verified (A3) — không fabricate
                out=target.name))
            print(f"[{i}/{len(entries)}] {key}: {payload['state']} "
                  f"rows={rep['rows_total']}")
    finally:
        _close_all(adapters, det_adapters)
    summary = dict(version="aero-controller-10-cli",
                   manifest=str(args.manifest), limit=args.limit,
                   gt_status="unavailable (A3) — cer/wer null",
                   states={s: sum(1 for e in manifest_entries
                                  if e.get("state") == s)
                           for s in ("success", "partial", "degraded", "aborted",
                                     "failed", "not_applicable")},
                   entries=len(manifest_entries),
                   seconds=round(time.perf_counter() - t_all, 3),
                   note=("run-manifest: benchmark entry point — CHỈ operator chạy. "
                         "Layout UNCALIBRATED (P12); CER/WER=null; không sửa "
                         "artifact phase cũ."))
    report_path = out_dir / "report.json"
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(dict(summary=summary, entries=manifest_entries), stream,
                  ensure_ascii=False, indent=1, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--rec-policy", default="adaptive",
                       choices=list(REC_POLICIES))
        p.add_argument("--primary", default="paddle_rec")
        p.add_argument("--engines", default=None,
                       help="fallback engines, comma-separated")
        p.add_argument("--device", default="auto")
        p.add_argument("--language-routing", action="store_true",
                       help="routing ngôn ngữ sau consensus: text CÓ dấu của "
                           "routing_probe_engine (mặc định vietocr_rec) quyết "
                           "region 'vie' dùng text của probe, còn lại dùng "
                           "routing_nonvi_engine (mặc định tesseract_rec); "
                           "thiếu adapter ⇒ giữ consensus + event")
        p.add_argument("--no-deskew-first", action="store_true",
                       help="tắt rectify-first ladder (C38): original đứng đầu "
                           "kể cả khi nghiêng đo được (A/B baseline)")
        p.add_argument("--no-upscale-first", action="store_true",
                       help="tắt small-text-first ladder (C40): original đứng "
                           "đầu kể cả khi chữ nhỏ (A/B baseline)")
        p.add_argument("--rec-config", help="file JSON RecognitionOptions")
        p.add_argument("--config", help="file JSON RecoveryOptions")
        p.add_argument("--verify-config", help="file JSON VerifyOptions (llm ép 0)")
        p.add_argument("--max-regions", type=int, default=None)
        p.add_argument("--max-inference-calls", type=int, default=None,
                       help="recognition budget (stage)")
        p.add_argument("--global-inference-calls", type=int, default=None,
                       help="GlobalBudgets HARD: tổng inference toàn pipeline")
        p.add_argument("--max-recovery-attempts", type=int, default=None,
                       help="GlobalBudgets HARD: trần attempt recovery")
        p.add_argument("--max-total-pixels", type=int, default=None,
                       help="GlobalBudgets HARD: trần pixel consumer tùy chọn")
        p.add_argument("--stage-attempts-limit", type=int, default=1,
                       help="mỗi stage chạy tối đa N lần (mặc định 1 — không retry)")
        p.add_argument("--no-verify", action="store_true")
        p.add_argument("--no-recovery", action="store_true")
        p.add_argument("--no-layout", action="store_true")
        p.add_argument("--no-redetect", action="store_true",
                       help="không build det pool / không load source pixels")
        p.add_argument("--hints", help="file JSON gap hints")

    p_run = sub.add_parser("run", help="full run_ocr flow MỘT ảnh")
    p_run.add_argument("image")
    p_run.add_argument("--out", help="ghi JSON ra file thay vì stdout")
    common(p_run)
    p_run.set_defaults(fn=_cmd_run)

    p_man = sub.add_parser("run-manifest",
                           help="benchmark entry point trên manifest (operator)")
    p_man.add_argument("manifest", nargs="?", default=str(DEFAULT_MANIFEST))
    p_man.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_man.add_argument("--limit", type=int)
    common(p_man)
    p_man.set_defaults(fn=_cmd_run_manifest)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())