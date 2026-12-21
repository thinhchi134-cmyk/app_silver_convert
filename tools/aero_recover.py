"""CLI AERO — Phase 09 occlusion & missing text recovery (độc lập legacy OCR pipeline).

Lệnh:
    python tools/aero_recover.py recover <image>
            [--rec-policy primary_only|adaptive|bounded_compare]
            [--primary paddle_rec] [--engines tesseract_rec,vietocr_rec]
            [--device gpu:0|cpu|auto] [--rec-config <recognition.json>]
            [--config <recovery-options.json>]
            [--max-regions N] [--max-inference-calls N]
            [--no-redetect] [--hints <gap-hints.json>] [--out <json>]
    python tools/aero_recover.py recover-replay <phase08.json>
            --recognition <phase07.json>
            [--config <recovery-options.json>] [--hints <gap-hints.json>]
            [--out <json>]

- `recover`: full AERO flow (detect → preprocess → recognize → verify →
  recover). Redetection cục bộ cần source pixels + detector adapter pool
  (PaddlePP-OCR det); variant retry dùng buffer Phase 06. Candidates dừng ở
  `inferred` (pixel-grounded, chưa verified) — đường DUY NHẤT lên `verified`
  là inject reverify (Phase 08 verify trên buffer thật) qua Python API, cần
  mapping evidence→buffer; ngoài phạm vi CLI tối thiểu.
- `recover-replay`: offline từ artifact Phase 08 (verify JSON) + Phase 07
  (recognition JSON) — metadata-only, KHÔNG pixel → không attempt retry,
  không thể đạt verified; gap ghi review_required trung thực.

Bất biến Phase 09: empty detection ≠ "không có chữ" (X7); opaque occlusion
không "nhìn xuyên"; không sinh text (không contextual reconstruction, không
LLM — llm_calls=0 ép cứng); budget cứng chống retry loop; text gốc bất biến,
recovery candidates là additions có provenance.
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


def _load_recovery_options(args):
    """RecoveryOptions từ --config JSON; llm ép 0 (Phase 09 không LLM)."""
    from core.aero.quality.recovery import RecoveryOptions
    data = {}
    if getattr(args, "config", None):
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    data.pop("llm_calls", None)
    return RecoveryOptions(**data)


def _load_gap_hints(args):
    """Gap hints từ --hints JSON: list[{expected_text, box, region, note}]."""
    if not getattr(args, "hints", None):
        return ()
    data = json.loads(Path(args.hints).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("hints", [])
    return tuple(data)


def _rec_budget(args):
    from core.aero.recognizers.recognition import RecognitionBudget
    return RecognitionBudget(max_regions=args.max_regions,
                             max_inference_calls=args.max_inference_calls)


def _build_det_pool(device):
    """Detector adapter pool cho local redetection (spec §5) — PaddlePP-OCR det,
    cùng construction pattern với tools/aero_detect.py."""
    from core.aero.regions.detection import DetectorConfig
    from core.aero.regions.det_paddle_ppocr import PaddlePPDetAdapter
    cfg = DetectorConfig()
    if device:
        cfg = DetectorConfig(**{**cfg.to_dict(), "device": device})
    return {"paddle_det": PaddlePPDetAdapter(cfg)}


def _load_source_array(image_path):
    """uint8 HxWx3 qua loader chuẩn hóa (EXIF + mode) — cùng đường load Phase 01;
    None nếu không đọc được (recovery vẫn chạy, redetect = no_pixels)."""
    import numpy as np
    from core.aero.imaging.loader import load_image
    outcome = load_image(Path(image_path))
    if outcome.image is None:
        return None
    return np.asarray(outcome.image.convert("RGB"), dtype=np.uint8)


def _emit(payload, out_path):
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(payload, ensure_ascii=False, indent=1,
                                             default=_json_default),
                                  encoding="utf-8")
        print(json.dumps({"state": payload["state"], "out": out_path}, ensure_ascii=False))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=1, default=_json_default))


def _json_default(obj):
    """bbox/polygon tuple → list; numpy array không bao giờ lọt vào payload."""
    if isinstance(obj, (tuple, set)):
        return list(obj)
    raise TypeError(f"not JSON serializable: {type(obj).__name__}")


def _cmd_recover(args) -> int:
    from core.aero.controller import detect_and_recover
    from tools.aero_recognize import _build_adapters, _close_adapters
    rec_options = _load_rec_options(args)
    recovery_options = _load_recovery_options(args)
    gap_hints = _load_gap_hints(args)
    names = [rec_options.primary_engine, *rec_options.fallback_engines]
    adapters = _build_adapters(names, args.device)
    det_adapters = None
    source_array = None
    try:
        if not args.no_redetect:
            det_adapters = _build_det_pool(args.device)
            source_array = _load_source_array(args.image)
        # reverify=None mặc định trong full-chain CLI → candidates dừng ở
        # `inferred` (pixel-grounded, chưa verified). Muốn verified cần inject
        # reverify (Phase 08 verify trên buffer thật) qua Python API — ngoài
        # phạm vi CLI tối thiểu (Amendment 3: verified chỉ từ re-read độc lập).
        result = detect_and_recover(Path(args.image), recognition_options=rec_options,
                                    recognition_budget=_rec_budget(args),
                                    recovery_options=recovery_options, adapters=adapters,
                                    det_adapters=det_adapters, source_array=source_array,
                                    reverify=None, gap_hints=gap_hints)
    finally:
        _close_adapters(adapters)
        if det_adapters:
            for adapter in det_adapters.values():
                try:
                    adapter.close()
                except Exception:  # noqa: BLE001 — cleanup không fail CLI
                    pass
    payload = result.to_dict()
    _emit(payload, args.out)
    return 0 if payload["state"] in ("success", "partial") else 1


def _cmd_recover_replay(args) -> int:
    from core.aero.quality.recovery_stage import recover
    recovery_options = _load_recovery_options(args)
    gap_hints = _load_gap_hints(args)
    verification_payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    recognition_payload = json.loads(Path(args.recognition).read_text(encoding="utf-8"))
    result = recover(recognition_payload, verification_payload, recovery_options,
                     gap_hints=gap_hints)  # dict payloads — không pixel
    payload = result.to_dict()
    payload["replay_note"] = ("recover-replay: artifact Phase 07/08 metadata-only, không có "
                              "pixel/buffer — không retry attempt được; gap "
                              "review_required trung thực; verified bất khả (cần re-read "
                              "ảnh + evidence độc lập).")
    _emit(payload, args.out)
    return 0 if payload["state"] in ("success", "partial", "not_applicable") else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_rec = sub.add_parser("recover", help="full AERO flow một ảnh (có redetection)")
    p_rec.add_argument("image")
    p_rec.add_argument("--rec-policy", default="adaptive", choices=list(REC_POLICIES))
    p_rec.add_argument("--primary", default="paddle_rec")
    p_rec.add_argument("--engines", default=None,
                       help="fallback engines, comma-separated (vd: tesseract_rec,"
                            "vietocr_rec). Mặc định: tesseract_rec")
    p_rec.add_argument("--device", default="auto", help="device cho paddle rec/det")
    p_rec.add_argument("--rec-config", help="file JSON RecognitionOptions (flags override)")
    p_rec.add_argument("--config", help="file JSON RecoveryOptions (budgets...)")
    p_rec.add_argument("--max-regions", type=int, default=None)
    p_rec.add_argument("--max-inference-calls", type=int, default=None)
    p_rec.add_argument("--no-redetect", action="store_true",
                       help="không build det pool / không load source pixels")
    p_rec.add_argument("--hints", help="file JSON gap hints: [{expected_text,box,region}]")
    p_rec.add_argument("--out", help="ghi JSON ra file thay vì stdout")
    p_rec.set_defaults(fn=_cmd_recover)

    p_rep = sub.add_parser("recover-replay",
                           help="recovery từ artifact Phase 08 + 07 (không pixel)")
    p_rep.add_argument("input", help="JSON VerificationResult của Phase 08")
    p_rep.add_argument("--recognition", required=True,
                       help="JSON RecognitionResult của Phase 07 (regions/candidates)")
    p_rep.add_argument("--config", help="file JSON RecoveryOptions (budgets...)")
    p_rep.add_argument("--hints", help="file JSON gap hints: [{expected_text,box,region}]")
    p_rep.add_argument("--out", help="ghi JSON ra file thay vì stdout")
    p_rep.set_defaults(fn=_cmd_recover_replay)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())