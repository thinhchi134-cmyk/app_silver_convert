"""CLI AERO — Phase 08 text quality & verification (độc lập legacy OCR pipeline).

Lệnh:
    python tools/aero_verify.py verify <image>
            [--rec-policy primary_only|adaptive|bounded_compare]
            [--primary paddle_rec] [--engines tesseract_rec,vietocr_rec]
            [--device gpu:0|cpu|auto] [--rec-config <recognition.json>]
            [--config <verify-options.json>]
            [--max-regions N] [--max-inference-calls N] [--out <json>]
    python tools/aero_verify.py verify-replay <phase07.json>
            [--config <verify-options.json>] [--out <json>]

- `verify`: full AERO flow (detect → arbitrate → reconstruct → preprocess →
  recognize → verify). Cross-engine re-read dùng buffer Phase 06 (engine khác
  engine đã nhận dạng, trên chính variant buffer của candidate) — nguồn
  evidence "reread_crop" DUY NHẤT cho trạng thái `verified`.
- `verify-replay`: offline từ artifact Phase 07 (JSON metadata-only, không
  pixel) — chỉ chạy gates lexical/unicode/protection/vote; KHÔNG thể đạt
  `verified` (event reread_unavailable).

Không GT ⇒ không fabricate: proposals chỉ để review, raw text bất biến,
CER/WER không tính. Không LLM (llm_calls=0 ép cứng; semantic gate chờ O3).
Engine agreement / dictionary match không bao giờ tự nâng verified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero.recognizers.recognition import REC_POLICIES  # noqa: E402

DEFAULT_VERIFY_CONFIG = None


def _load_rec_options(args):
    """RecognitionOptions từ flags (policy/primary/engines) + --rec-config."""
    from core.aero.recognizers.recognition import RecognitionOptions
    data = {}
    if getattr(args, "rec_config", None):
        data = json.loads(Path(args.rec_config).read_text(encoding="utf-8"))
    data.setdefault("policy", args.rec_policy)
    if args.primary:
        data["primary_engine"] = args.primary
    if args.engines:
        data["fallback_engines"] = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    return RecognitionOptions(**data)


def _load_verify_options(args):
    """VerifyOptions từ --config JSON; llm_calls ép 0 (Phase 08 không LLM)."""
    from core.aero.quality.verification import VerifyOptions
    data = {}
    if getattr(args, "config", None):
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data.pop("llm_calls", None)
    data["llm_calls"] = 0
    return VerifyOptions(**data)


def _rec_budget(args):
    from core.aero.recognizers.recognition import RecognitionBudget
    return RecognitionBudget(max_regions=args.max_regions,
                             max_inference_calls=args.max_inference_calls)


def _emit(payload, out_path):
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
        print(json.dumps({"state": payload["state"], "out": out_path}, ensure_ascii=False))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=1))


def _cmd_verify(args) -> int:
    from core.aero.controller import detect_and_verify
    from tools.aero_recognize import _build_adapters, _close_adapters
    rec_options = _load_rec_options(args)
    verify_options = _load_verify_options(args)
    names = [rec_options.primary_engine, *rec_options.fallback_engines]
    adapters = _build_adapters(names, args.device)
    try:
        result = detect_and_verify(Path(args.image), recognition_options=rec_options,
                                   recognition_budget=_rec_budget(args),
                                   verify_options=verify_options, adapters=adapters)
    finally:
        _close_adapters(adapters)
    payload = result.to_dict()
    _emit(payload, args.out)
    return 0 if payload["state"] in ("success", "partial") else 1


def _cmd_verify_replay(args) -> int:
    from core.aero.quality.verify_stage import verify_regions
    verify_options = _load_verify_options(args)
    payload_in = json.loads(Path(args.input).read_text(encoding="utf-8"))
    result = verify_regions(payload_in, verify_options)  # dict payload — không pixel
    payload = result.to_dict()
    payload["replay_note"] = ("verify-replay: artifact Phase 07 metadata-only, không có "
                              "pixel — không thể đạt verified (cần re-read ảnh engine khác).")
    _emit(payload, args.out)
    return 0 if payload["state"] in ("success", "partial", "not_applicable") else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="full AERO flow một ảnh (có re-read ảnh)")
    p_ver.add_argument("image")
    p_ver.add_argument("--rec-policy", default="adaptive", choices=list(REC_POLICIES))
    p_ver.add_argument("--primary", default="paddle_rec")
    p_ver.add_argument("--engines", default=None,
                       help="fallback engines, comma-separated (vd: tesseract_rec,"
                            "vietocr_rec). Mặc định: tesseract_rec")
    p_ver.add_argument("--device", default="auto", help="device cho paddle rec")
    p_ver.add_argument("--rec-config", help="file JSON RecognitionOptions (flags override)")
    p_ver.add_argument("--config", help="file JSON VerifyOptions")
    p_ver.add_argument("--max-regions", type=int, default=None)
    p_ver.add_argument("--max-inference-calls", type=int, default=None)
    p_ver.add_argument("--out", help="ghi JSON ra file thay vì stdout")
    p_ver.set_defaults(fn=_cmd_verify)

    p_rep = sub.add_parser("verify-replay", help="verify từ artifact Phase 07 (không pixel)")
    p_rep.add_argument("input", help="JSON RecognitionResult của Phase 07")
    p_rep.add_argument("--config", help="file JSON VerifyOptions")
    p_rep.add_argument("--out", help="ghi JSON ra file thay vì stdout")
    p_rep.set_defaults(fn=_cmd_verify_replay)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())