"""CLI AERO — Phase 01 profiling + Phase 02 planning (độc lập với legacy).

Lệnh:
    python tools/aero_profile.py profile <image> [--config <json>] [--out <json>]
    python tools/aero_profile.py manifest <manifest.json> [--out-dir DIR]
            [--config <json>] [--limit N]
    python tools/aero_profile.py plan <image> [--config <json>] [--out <json>]
    python tools/aero_profile.py plan-manifest <manifest.json> [--out-dir DIR]
            [--config <json>] [--limit N] [--materialize K]
    python tools/aero_profile.py coords-diagnose <image> [--config <json>]
            [--max-tiles N]
    python tools/aero_profile.py tile-bench <image> [--config <json>]
            [--tiles N] [--batch B]

- `profile`/`manifest`: Phase 01 — ImageProfile JSON (metadata-only), ghi vào
  --out-dir (mặc định data/benchmarks/phase01-sanity20). KHÔNG sửa artifact sẵn có.
- `plan`: Phase 02 — ResolutionPlan + CoverageReport (metadata-only, không pixel).
- `plan-manifest`: batch plan theo manifest; --materialize K materialize tối đa
  K tile/scale để đo materialization latency (mảng chỉ sống in-process).
- `coords-diagnose`: kiểm tra round-trip tọa độ của các tile trong plan
  (chain inverse, rasterization overshoot ≤ 1px, mapper exact-nguyên, bounds).
- `tile-bench`: đo materialization bounded (batch) trên một ảnh.

Không có claim độ chính xác OCR; geometry legacy là điểm neo tham chiếu tài
liệu hóa, không phải cấu hình đã validate tối ưu (DEVELOPMENT_RULES).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero import AERO_VERSION  # noqa: E402
from core.aero.controller import AERO_PROFILE_VERSION, profile_image  # noqa: E402
from core.aero.imaging.metrics import summarize_region_values  # noqa: E402
from core.aero.types import AeroConfig, ProcessingState, sha256_file  # noqa: E402

DEFAULT_OUT_DIR = Path("data/benchmarks/phase01-sanity20")


def _safe_filename(key: str) -> str:
    """Key manifest có thể chứa '/' (đường dẫn tương đối) — chuẩn hóa thành tên file."""
    import re
    return re.sub(r'[\\/:*?"<>|\s]+', "_", key).strip("_") or "entry"


def _load_config(path: str | None) -> AeroConfig:
    if not path:
        return AeroConfig()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return AeroConfig.from_dict(data)


def _cmd_profile(args) -> int:
    config = _load_config(args.config)
    result = profile_image(args.image, config)
    payload = result.to_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"state={payload['state']} -> {out}")
    else:
        print(text)
    return 0 if payload["state"] in ("success", "partial", "not_applicable") else 1


@dataclass
class BatchCollector:
    entries: list = field(default_factory=list)
    rss_samples: list = field(default_factory=list)
    t0: float = 0.0

    def sample_rss(self) -> None:
        try:
            import psutil
            rss = psutil.Process().memory_info().rss / (1024 * 1024)
            self.rss_samples.append({"t_offset_s": round(time.perf_counter() - self.t0, 3),
                                     "rss_mb": round(rss, 1)})
        except Exception:  # noqa: BLE001 — resource sampling là tùy chọn
            pass


def _event_code_counts(entries: list) -> dict:
    """Đếm event code — chỉ tính một nguồn: profile.events nếu có profile,
    ngược lại result.events (tránh đếm trùng vì ProfileResult và ImageProfile
    mang cùng danh sách events)."""
    counts: dict = {}
    for item in entries:
        result = item["result"] or {}
        profile = result.get("profile")
        events = profile.get("events", []) if profile else result.get("events", [])
        for ev in events:
            key = f"{ev.get('level')}:{ev.get('code')}"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _stage_latency_stats(entries: list) -> dict:
    per_stage: dict = {}
    totals = []
    for item in entries:
        result = item["result"] or {}
        profile = result.get("profile") or {}
        for lat in profile.get("stage_latencies", []):
            per_stage.setdefault(lat["stage"], []).append(lat["seconds"])
        budgets = profile.get("budgets") or {}
        if budgets.get("total_seconds") is not None:
            totals.append(budgets["total_seconds"])
        elif item.get("latency_seconds") is not None:
            totals.append(item["latency_seconds"])
    stats = {stage: summarize_region_values(vals) for stage, vals in sorted(per_stage.items())}
    if totals:
        stats["__total__"] = summarize_region_values(totals)
    return stats


def _metric_distributions(entries: list) -> dict:
    blur, noise, bright, contrast, ink = [], [], [], [], []
    sizes, aspects = [], []
    for item in entries:
        profile = (item["result"] or {}).get("profile") or {}
        gq = profile.get("global_quality") or {}
        if gq.get("blur", {}).get("value") is not None:
            blur.append(gq["blur"]["value"])
        if gq.get("noise", {}).get("value") is not None:
            noise.append(gq["noise"]["value"])
        if gq.get("brightness", {}).get("mean") is not None:
            bright.append(gq["brightness"]["mean"])
        if gq.get("contrast", {}).get("std") is not None:
            contrast.append(gq["contrast"]["std"])
        th = profile.get("text_presence_hints") or {}
        if th.get("status") == "heuristic" and th.get("ink_fraction") is not None:
            ink.append(th["ink_fraction"])
        ev = profile.get("evidence") or {}
        ns = ev.get("normalized_size")
        if ns:
            sizes.append({"width": ns[0], "height": ns[1]})
            if ns[1]:
                aspects.append(round(ns[0] / ns[1], 4))
    return {
        "blur_variance": summarize_region_values(blur),
        "noise_estimate": summarize_region_values(noise),
        "brightness_mean": summarize_region_values(bright),
        "contrast_std": summarize_region_values(contrast),
        "ink_fraction": summarize_region_values(ink),
        "normalized_sizes": sizes,
        "aspect_ratios": summarize_region_values(aspects),
        "note": "None/unavailable không được tính là 0; phân phối chỉ mô tả mẫu này.",
    }


def _cmd_manifest(args) -> int:
    config = _load_config(args.config)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("entries", [])
    if args.limit:
        entries = entries[: args.limit]

    out_dir = Path(args.out_dir)
    profiles_dir = out_dir / "profiles"
    profiles_dir.mkdir(parents=True, exist_ok=True)

    collector = BatchCollector()
    collector.t0 = time.perf_counter()
    state_counts: dict = {}
    failures = 0
    for i, entry in enumerate(entries, 1):
        key = entry.get("key") or f"entry_{i:03d}"
        path = entry.get("path")
        sha_ok = None
        if not path or not Path(path).is_file():
            sha_ok = False
            payload = {"state": ProcessingState.FAILED.value, "profile": None,
                       "events": [{"stage": "cli", "level": "error",
                                   "code": "file_missing",
                                   "message": f"đường dẫn trong manifest không tồn tại: {path}"}]}
        else:
            if entry.get("sha256"):
                try:
                    sha_ok = sha256_file(path) == entry["sha256"]
                except OSError:
                    sha_ok = False
            if sha_ok is False:
                payload = {"state": ProcessingState.FAILED.value, "profile": None,
                           "events": [{"stage": "cli", "level": "error",
                                       "code": "sha256_mismatch",
                                       "message": "sha256 không khớp manifest — bỏ qua, không profile."}]}
            else:
                t0 = time.perf_counter()
                result = profile_image(path, config)
                latency = time.perf_counter() - t0
                payload = result.to_dict()
                collector.sample_rss()
                (profiles_dir / f"{_safe_filename(key)}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                collector.entries.append({"entry": {"key": key, "path": path},
                                          "sha_verified": sha_ok,
                                          "state": payload.get("state"),
                                          "latency_seconds": round(latency, 4),
                                          "result": payload})
                state_counts[payload.get("state")] = state_counts.get(payload.get("state"), 0) + 1
                print(f"[{i}/{len(entries)}] {key}: {payload.get('state')} "
                      f"({latency:.3f}s)")
                if payload.get("state") == ProcessingState.FAILED.value:
                    failures += 1
                continue
        collector.entries.append({"entry": {"key": key, "path": path},
                                  "sha_verified": sha_ok,
                                  "state": payload.get("state"),
                                  "latency_seconds": None, "result": payload})
        state_counts[payload.get("state")] = state_counts.get(payload.get("state"), 0) + 1
        print(f"[{i}/{len(entries)}] {key}: {payload.get('state')}")

    import numpy as np
    try:
        from PIL import __version__ as pil_version
    except ImportError:
        pil_version = None

    report = {
        "report_version": "phase01-1",
        "aero_version": AERO_VERSION,
        "profile_version": AERO_PROFILE_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path),
                     "entries_requested": len(entries)},
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pillow": pil_version,
            "numpy": np.__version__,
        },
        "config": config.to_dict(),
        "state_counts": state_counts,
        "n_failed": failures,
        "metric_distributions": _metric_distributions(collector.entries),
        "stage_latency_seconds": _stage_latency_stats(collector.entries),
        "event_code_counts": _event_code_counts(collector.entries),
        "resource_usage": {
            "note": "RSS samples theo thời điểm (không phải peak tuyệt đối); "
                    "psutil có thể thiếu -> danh sách trống.",
            "rss_samples": collector.rss_samples,
        },
        "entries": [{"key": e["entry"].get("key"), "path": e["entry"].get("path"),
                     "sha_verified": e["sha_verified"], "state": e["state"],
                     "latency_seconds": e["latency_seconds"]}
                    for e in collector.entries],
        "disclaimer": "Phase 01 chỉ đo đặc tính ảnh (quality/geometry/hints). "
                      "Không có đánh giá độ chính xác OCR; không threshold phân loại được bịa.",
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport -> {out_dir / 'report.json'}  (profiles -> {profiles_dir})")
    return 0


# ---------------------------------------------------------------------------
# Phase 02 — plan / plan-manifest / coords-diagnose / tile-bench
# ---------------------------------------------------------------------------

PLAN_OK_STATES = ("success", "partial", "not_applicable")


def _plan_summary(payload: dict) -> dict | None:
    """Tóm tắt metadata của một PlanResult payload (không mang pixel)."""
    plan = payload.get("plan")
    if not plan:
        return None
    tiles = plan.get("tiles", [])
    planned_px = sum(int(t["output_size"][0]) * int(t["output_size"][1]) for t in tiles)
    per_scale: dict = {}
    for t in tiles:
        per_scale[t["scale_id"]] = per_scale.get(t["scale_id"], 0) + 1
    return {
        "scales": [s["scale_id"] for s in plan.get("scales", [])],
        "tiles_total": len(tiles),
        "tiles_per_scale": per_scale,
        "planned_pixels": planned_px,
        "estimated_buffer_bytes": planned_px * 3,   # uint8 RGB — ƯỚC TÍNH từ contract
        "legacy_geometry": plan.get("legacy_geometry"),
        "degradation": bool(plan.get("degradation")),
        "coverage": [
            {"scale_id": c.get("scale_id"), "fully_covered": c.get("fully_covered"),
             "coverage_fraction": c.get("coverage_fraction"),
             "uncovered": len(c.get("uncovered", [])),
             "overlap_stats": c.get("overlap_stats")}
            for c in payload.get("coverage_reports", [])
        ],
    }


def _materialize_tiles(result, image, k: int) -> dict:
    """Materialize tối đa k tile/scale từ PlanResult (đối tượng) + ảnh normalized.
    Mảng numpy chỉ sống in-process; chỉ metadata được trả về."""
    from core.aero.imaging.tile_provider import TileProvider

    plan = result.plan
    if plan is None:
        return {"attempted": False, "reason": "không có plan"}
    if image is None:
        return {"attempted": False, "reason": "provider cần ảnh normalized"}
    provider = TileProvider(image)
    records: list = []
    errors: list = []
    for scale in plan.scales:
        specs = [t for t in plan.tiles if t.scale_id == scale.scale_id][:k]
        for spec in specs:
            try:
                mat = provider.materialize(spec, scale)
                records.append({"tile_id": spec.tile_id, "scale_id": scale.scale_id,
                                "shape": list(mat.shape), "dtype": mat.dtype,
                                "seconds": round(mat.seconds, 6)})
            except Exception as exc:  # noqa: BLE001 — ghi tường minh, không substitute
                errors.append({"tile_id": spec.tile_id,
                               "error": f"{type(exc).__name__}: {exc}"})
    stats = provider.stats()
    provider.close()
    return {"attempted": True, "materialized": len(records), "tiles": records,
            "errors": errors, "provider_stats": stats}


def _cmd_plan(args) -> int:
    from core.aero.controller import plan_image

    config = _load_config(args.config)
    result = plan_image(args.image, config)
    payload = result.to_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"state={payload['state']} -> {out}")
    else:
        print(text)
    return 0 if payload["state"] in PLAN_OK_STATES else 1


def _cmd_plan_manifest(args) -> int:
    from core.aero.controller import plan_image
    from core.aero.imaging.loader import load_image

    materialize_k = max(0, int(args.materialize or 0))
    config = _load_config(args.config)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("entries", [])
    if args.limit:
        entries = entries[: args.limit]

    out_dir = Path(args.out_dir)
    plans_dir = out_dir / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    collector = BatchCollector()
    collector.t0 = time.perf_counter()
    state_counts: dict = {}
    event_counts: dict = {}

    def _count_events(events):
        for ev in events:
            key = f"{ev.get('level')}:{ev.get('code')}"
            event_counts[key] = event_counts.get(key, 0) + 1

    for i, entry in enumerate(entries, 1):
        key = entry.get("key") or f"entry_{i:03d}"
        path = entry.get("path")
        sha_ok = None
        item = {"key": key, "path": path, "sha_verified": None,
                "state": None, "plan_latency_seconds": None,
                "plan_summary": None, "materialization": None}
        if not path or not Path(path).is_file():
            sha_ok = False
            payload = {"state": ProcessingState.FAILED.value, "plan": None,
                       "coverage_reports": [],
                       "events": [{"stage": "cli", "level": "error",
                                   "code": "file_missing",
                                   "message": f"đường dẫn manifest không tồn tại: {path}"}]}
        else:
            if entry.get("sha256"):
                try:
                    sha_ok = sha256_file(path) == entry["sha256"]
                except OSError:
                    sha_ok = False
            item["sha_verified"] = sha_ok
            if sha_ok is False:
                payload = {"state": ProcessingState.FAILED.value, "plan": None,
                           "coverage_reports": [],
                           "events": [{"stage": "cli", "level": "error",
                                       "code": "sha256_mismatch",
                                       "message": "sha256 không khớp manifest — bỏ qua."}]}
            else:
                t0 = time.perf_counter()
                result = plan_image(path, config)
                item["plan_latency_seconds"] = round(time.perf_counter() - t0, 4)
                payload = result.to_dict()
                if materialize_k > 0 and result.plan is not None:
                    outcome = load_image(path, config)
                    item["materialization"] = _materialize_tiles(
                        result, outcome.image, materialize_k)
                collector.sample_rss()
                (plans_dir / f"{_safe_filename(key)}.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        item["state"] = payload.get("state")
        item["plan_summary"] = _plan_summary(payload)
        _count_events(payload.get("events", []))
        state_counts[item["state"]] = state_counts.get(item["state"], 0) + 1
        collector.entries.append(item)
        print(f"[{i}/{len(entries)}] {key}: {item['state']} "
              f"(plan {item['plan_latency_seconds']}s)")

    import numpy as np
    try:
        from PIL import __version__ as pil_version
    except ImportError:
        pil_version = None

    plan_latencies = [e["plan_latency_seconds"] for e in collector.entries
                      if e["plan_latency_seconds"] is not None]
    planned_pixels = [e["plan_summary"]["planned_pixels"]
                      for e in collector.entries if e["plan_summary"]]
    mat_latencies = [t["seconds"] for e in collector.entries
                     for t in ((e.get("materialization") or {}).get("tiles", []))]
    report = {
        "report_version": "phase02-plan-1",
        "aero_version": AERO_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path),
                     "entries_requested": len(entries)},
        "environment": {"python": sys.version.split()[0],
                        "platform": platform.platform(),
                        "pillow": pil_version, "numpy": np.__version__},
        "config": config.to_dict(),
        "state_counts": state_counts,
        "plan_latency_seconds": summarize_region_values(plan_latencies),
        "planned_pixels": summarize_region_values(planned_pixels),
        "materialization_latency_seconds": (summarize_region_values(mat_latencies)
                                            if mat_latencies else None),
        "event_code_counts": dict(sorted(event_counts.items())),
        "resource_usage": {
            "note": "estimated_buffer_bytes là ƯỚC TÍNH từ contract; RSS là số đo "
                    "quan sát được — hai đại lượng này không thay thế nhau.",
            "rss_samples": collector.rss_samples,
        },
        "entries": collector.entries,
        "disclaimer": "Phase 02 chỉ lập kế hoạch + validate coverage hình học. "
                      "Không detection/recognition; geometry legacy là neo tham "
                      "chiếu, không phải cấu hình validate tối ưu; context coverage "
                      "hình học không chứng minh chữ nhỏ còn phân biệt được.",
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nreport -> {out_dir / 'report.json'}  (plans -> {plans_dir})")
    return 0


def _cmd_coords_diagnose(args) -> int:
    """Kiểm tra round-trip tọa độ tile: chain inverse, raster overshoot, mapper."""
    from core.aero.controller import plan_from_outcome
    from core.aero.imaging.geometry import CoordinateMapper
    from core.aero.imaging.loader import load_image
    from core.aero.imaging.transforms import TransformChain

    config = _load_config(args.config)
    outcome = load_image(args.image, config)
    if outcome.image is None or outcome.evidence is None:
        print(json.dumps({"state": outcome.state.value,
                          "error": "không load được ảnh"}, ensure_ascii=False))
        return 1
    result = plan_from_outcome(outcome, config)
    ev = outcome.evidence
    mapper = CoordinateMapper(ev.source_size[0], ev.source_size[1], ev.exif_orientation)
    w, h = ev.normalized_size

    diagnostics = []
    tiles = (result.plan.tiles if result.plan else ())[: (args.max_tiles or 10**9)]
    for tile in tiles:
        chain = TransformChain.from_dict(tile.transform_chain)
        sb = tile.source_box
        pb = tile.processing_box
        pad = int((tile.padding or {}).get("px", 0) or 0)
        # 1) chain forward: source_box (normalized) → padded tile-local
        pad_box = (pb[0] + pad, pb[1] + pad, pb[2] + pad, pb[3] + pad)
        fwd = chain.box(sb)
        fwd_err = max(abs(a - b) for a, b in zip(fwd, pad_box))
        # 2) chain inverse: padded tile-local → source_box
        inv = chain.box_inverse(pad_box)
        inv_err = max(abs(a - b) for a, b in zip(inv, sb))
        # 3) rasterization: raster_box (tuyệt đối) phải BỌC box liên tục tuyệt đối
        #    (= processing_box + origin, origin recover từ step tile_origin)
        #    với overshoot ≤ 1px mỗi cạnh (single rounding).
        origin = next((-m[4], -m[5]) for name, m in chain.steps
                      if name == "tile_origin")
        cont = (pb[0] + origin[0], pb[1] + origin[1],
                pb[2] + origin[0], pb[3] + origin[1])
        rx0, ry0, rx1, ry1 = (int(v) for v in tile.raster_box)
        contains = (rx0 <= cont[0] + 1e-6 and ry0 <= cont[1] + 1e-6
                    and rx1 >= cont[2] - 1e-6 and ry1 >= cont[3] - 1e-6)
        # slack mỗi cạnh = mức raster extends beyond box liên tục, ∈ [0, 1)
        overshoot = max(cont[0] - rx0, cont[1] - ry0, rx1 - cont[2], ry1 - cont[3])
        half_open = rx1 > rx0 and ry1 > ry0
        # 4) mapper exact-nguyên: round-trip integer = 0 trên mẫu điểm
        pts = [(rx0, ry0), (rx1 - 1, ry1 - 1), ((rx0 + rx1) // 2, (ry0 + ry1) // 2)]
        rt_err = max(max(abs(a - x) for a, x in zip(mapper.roundtrip(px, py), (px, py)))
                     for px, py in pts)
        # 5) bounds: source_box trong [0,w]×[0,h]; raster box map về source trong bounds
        in_norm = sb[0] >= -1e-6 and sb[1] >= -1e-6 and sb[2] <= w + 1e-6 and sb[3] <= h + 1e-6
        src_box = mapper.box_to_source((rx0, ry0, rx1, ry1))
        sw, sh = ev.source_size
        in_src = (0 <= src_box[0] and 0 <= src_box[1]
                  and src_box[2] <= sw and src_box[3] <= sh)
        diagnostics.append({
            "tile_id": tile.tile_id, "scale_id": tile.scale_id,
            "forward_error_norm_px": round(fwd_err, 9),
            "inverse_error_norm_px": round(inv_err, 9),
            "raster_contains_continuous": contains,
            "raster_slack_px": round(max(overshoot, 0.0), 6),
            "half_open": half_open,
            "mapper_roundtrip_error_px": rt_err,
            "source_box_within_normalized": in_norm,
            "raster_box_within_source": in_src,
        })

    failures = [d for d in diagnostics
                if d["forward_error_norm_px"] > 1e-6 or d["inverse_error_norm_px"] > 1e-6
                or not d["raster_contains_continuous"]
                or d["raster_slack_px"] > 1.0 + 1e-9 or not d["half_open"]
                or d["mapper_roundtrip_error_px"] != 0
                or not d["source_box_within_normalized"] or not d["raster_box_within_source"]]
    payload = {
        "state": "success" if not failures else "partial",
        "image_sha256": ev.input.sha256,
        "source_size": list(ev.source_size),
        "normalized_size": list(ev.normalized_size),
        "exif_orientation": ev.exif_orientation,
        "plan_state": result.state,
        "tiles_checked": len(diagnostics),
        "tiles_failed": len(failures),
        "failures": failures[:20],
        "checks": {
            "chain_forward_inverse": "sai số ≤ 1e-6 px normalized",
            "raster_slack": "raster_box ⊇ box liên tục tuyệt đối; slack ≤ 1px/cạnh "
                            "(single rounding, superset half-open)",
            "mapper_roundtrip": "exact-nguyên, sai số phải = 0",
            "bounds": "source_box ⊂ normalized; raster box ⊂ source",
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


def _cmd_tile_bench(args) -> int:
    """Đo materialization bounded (batch) trên một ảnh — metadata-only."""
    from core.aero.controller import plan_from_outcome
    from core.aero.imaging.loader import load_image
    from core.aero.imaging.tile_provider import TileProvider

    config = _load_config(args.config)
    outcome = load_image(args.image, config)
    if outcome.image is None:
        print(json.dumps({"state": outcome.state.value, "error": "không load được ảnh"},
                         ensure_ascii=False))
        return 1
    result = plan_from_outcome(outcome, config)
    if result.plan is None:
        print(json.dumps({"state": result.state, "error": "không có plan để materialize"},
                         ensure_ascii=False))
        return 1

    def _rss():
        try:
            import psutil
            return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)
        except Exception:  # noqa: BLE001
            return None

    rss_before = _rss()
    provider = TileProvider(outcome.image,
                            max_cached_scales=1,
                            materialization_time_budget_seconds=None)
    from core.aero.imaging.resolution import execution_order

    scales_by_id = {s.scale_id: s for s in result.plan.scales}
    order = getattr(args, "order", "grouped")
    if order == "grouped":
        # Planned execution mặc định (C26): materialize theo BLOCK liên tục mỗi
        # scale (execution_order grouped) để giảm thiểu eviction ở single-slot
        # cache. --tiles được phân bổ công bằng cho các scale (bàn đầu nhận
        # phần dư), mỗi scale cap theo số tile có sẵn; thiếu thì bù liên tiếp.
        ordered = execution_order(result.plan, grouped=True)
        per_scale: dict = {}
        for t in ordered:
            per_scale.setdefault(t.scale_id, []).append(t)
        active = [s.scale_id for s in result.plan.scales if per_scale.get(s.scale_id)]
        selected: list = []
        if active:
            # phân bổ --tiles theo scale TRƯỚC (bàn đầu nhận phần dư, cap theo
            # số tile có sẵn), rồi nối block liên tục — không chèn block mới
            # giữa chừng (giữ đúng semantics: mỗi scale một block, evictions
            # = số scale được chọn - 1).
            alloc = {sid: 0 for sid in active}
            remaining = max(0, args.tiles)
            base, rem = divmod(remaining, len(active))
            for i, sid in enumerate(active):
                alloc[sid] = min(len(per_scale[sid]), base + (1 if i < rem else 0))
            deficit = remaining - sum(alloc.values())
            idx = 0
            while deficit > 0 and idx <= 4 * remaining + 4 * len(active):
                sid = active[idx % len(active)]
                if alloc[sid] < len(per_scale[sid]):
                    alloc[sid] += 1
                    deficit -= 1
                idx += 1
            for sid in active:
                selected.extend(per_scale[sid][:alloc[sid]])
    else:
        # round-robin (chế độ đối chứng): xáo trộn thứ tự scale để đo chi phí
        # eviction khi cache single-slot phải đổi scale liên tục
        by_scale = {s.scale_id: [] for s in result.plan.scales}
        for t in result.plan.tiles:
            by_scale[t.scale_id].append(t)
        selected = []
        idx = 0
        while len(selected) < args.tiles and any(by_scale.values()):
            for sid in list(by_scale):
                if by_scale[sid] and len(selected) < args.tiles:
                    selected.append(by_scale[sid].pop(0))
            idx += 1
            if idx > args.tiles:
                break
    batch_size = args.batch or config.materialization_batch_size
    records = []
    errors = []
    try:
        for mat in provider.materialize_batch(selected, scales_by_id, batch_size):
            records.append({**mat.to_dict(), "chunk": mat.chunk})
    except Exception as exc:  # noqa: BLE001 — lỗi materialize ghi tường minh
        errors.append({"error": f"{type(exc).__name__}: {exc}"})
    rss_after = _rss()
    peak_wset = None
    try:
        import psutil
        peak_wset = getattr(psutil.Process().memory_full_info(), "peak_wset", None)
        if peak_wset:
            peak_wset = round(peak_wset / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001
        pass
    provider.close()
    payload = {
        "state": "success" if not errors else "partial",
        "image_sha256": result.plan.image_sha256,
        "normalized_size": list(result.plan.normalized_size),
        "tiles_requested": args.tiles,
        "order": order,
        "tiles_materialized": len(records),
        "batch_size": batch_size,
        "tiles": records,
        "errors": errors,
        "provider_stats": provider.stats(),
        "rss_mb_before": rss_before,
        "rss_mb_after": rss_after,
        "peak_wset_mb": peak_wset,
        "note": "Mảng pixel chỉ sống in-process, không persist; RSS là số đo quan "
                "sát được, khác estimated_buffer_bytes của contract.",
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_profile = sub.add_parser("profile", help="profile một ảnh")
    p_profile.add_argument("image")
    p_profile.add_argument("--config", help="file JSON cấu hình AeroConfig")
    p_profile.add_argument("--out", help="ghi JSON ra file thay vì stdout")
    p_profile.set_defaults(func=_cmd_profile)

    p_manifest = sub.add_parser("manifest", help="batch theo manifest")
    p_manifest.add_argument("manifest")
    p_manifest.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_manifest.add_argument("--config", help="file JSON cấu hình AeroConfig")
    p_manifest.add_argument("--limit", type=int, help="chỉ N entry đầu (smoke test)")
    p_manifest.set_defaults(func=_cmd_manifest)

    p_plan = sub.add_parser("plan", help="lập ResolutionPlan cho một ảnh")
    p_plan.add_argument("image")
    p_plan.add_argument("--config", help="file JSON cấu hình AeroConfig")
    p_plan.add_argument("--out", help="ghi JSON ra file thay vì stdout")
    p_plan.set_defaults(func=_cmd_plan)

    p_planman = sub.add_parser("plan-manifest", help="batch plan theo manifest")
    p_planman.add_argument("manifest")
    p_planman.add_argument("--out-dir", default="data/benchmarks/phase02-sanity20")
    p_planman.add_argument("--config", help="file JSON cấu hình AeroConfig")
    p_planman.add_argument("--limit", type=int, help="chỉ N entry đầu (smoke test)")
    p_planman.add_argument("--materialize", type=int, default=0,
                           help="materialize tối đa K tile/scale để đo latency (0 = tắt)")
    p_planman.set_defaults(func=_cmd_plan_manifest)

    p_coords = sub.add_parser("coords-diagnose", help="kiểm tra round-trip tọa độ tile")
    p_coords.add_argument("image")
    p_coords.add_argument("--config", help="file JSON cấu hình AeroConfig")
    p_coords.add_argument("--max-tiles", type=int, default=0,
                          help="giới hạn số tile kiểm tra (0 = tất cả)")
    p_coords.set_defaults(func=_cmd_coords_diagnose)

    p_tb = sub.add_parser("tile-bench", help="đo materialization bounded trên một ảnh")
    p_tb.add_argument("image")
    p_tb.add_argument("--config", help="file JSON cấu hình AeroConfig")
    p_tb.add_argument("--tiles", type=int, default=8)
    p_tb.add_argument("--batch", type=int, default=0)
    p_tb.add_argument("--order", choices=("grouped", "roundrobin"), default="grouped",
                      help="grouped = block liên tục theo scale (mặc định, ít eviction); "
                           "roundrobin = đối chứng xáo trộn scale")
    p_tb.set_defaults(func=_cmd_tile_bench)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())