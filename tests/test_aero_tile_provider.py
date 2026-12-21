"""Unit tests cho TileProvider (Phase 02) + CLI Phase 02 commands.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import dataclasses
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import aero_profile  # noqa: E402
from core.aero.imaging.resolution import PlannerInput, plan_resolution  # noqa: E402
from core.aero.imaging.tile_provider import TileProvider  # noqa: E402
from core.aero.types import AeroConfig, sha256_file  # noqa: E402

SHA = "cd" * 32


def pattern_image(w: int = 300, h: int = 200) -> Image.Image:
    """Ảnh sáng, không có pixel 0 — dễ kiểm tra padding fill."""
    rng = np.random.default_rng(3)
    arr = np.full((h, w, 3), 200, np.int16)
    arr += rng.integers(-30, 56, (h, w, 1)).astype(np.int16)
    arr[::17, :, 0] = 20
    return Image.fromarray(np.clip(arr, 1, 255).astype(np.uint8), "RGB")


def plan_for(size, config):
    inp = PlannerInput(image_sha256=SHA, normalized_size=size)
    result = plan_resolution(inp, config)
    assert result.plan is not None, result.state
    return result.plan


class TileProviderTests(unittest.TestCase):
    def setUp(self):
        self.img = pattern_image()
        self.original = np.array(self.img)

    def scales_by_id(self, plan):
        return {s.scale_id: s for s in plan.scales}

    def test_native_crop_content_matches_source(self):
        # scale 1.0, origin nguyên → crop phải khớp đúng vùng nguồn
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        for spec in plan.tiles:
            mat = provider.materialize(spec, scales[spec.scale_id])
            self.assertEqual(mat.dtype, "uint8")
            x0, y0, x1, y1 = (int(round(v)) for v in spec.source_box)
            expected = self.original[y0:y1, x0:x1, :]
            self.assertEqual(mat.shape, expected.shape)
            np.testing.assert_array_equal(mat.array, expected)

    def test_output_sizes_match_spec(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        for spec in plan.tiles:
            mat = provider.materialize(spec, scales[spec.scale_id])
            self.assertEqual(mat.shape[:2], tuple(reversed(spec.output_size)))

    def test_padding_applied_with_fill(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, tile_padding=8,
                         context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        for spec in plan.tiles:
            mat = provider.materialize(spec, scales[spec.scale_id])
            self.assertEqual(mat.shape[0], spec.output_size[1])
            self.assertEqual(mat.shape[1], spec.output_size[0])
            self.assertTrue(mat.padded)
            # viền padding = fill (0); ảnh pattern không có pixel 0
            self.assertEqual(int(mat.array[:8].max()), 0)
            self.assertEqual(int(mat.array[-8:].max()), 0)
            self.assertEqual(int(mat.array[:, :8].max()), 0)
            self.assertEqual(int(mat.array[:, -8:].max()), 0)

    def test_context_scale_resize_and_cache_eviction(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=True,
                         context_max_side=100)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        ctx = next(t for t in plan.tiles if t.scale_id == "ctx")
        mat = provider.materialize(ctx, scales["ctx"])
        self.assertEqual(mat.shape, (67, 100, 3))     # 300x200 → 100x67 (round)
        self.assertEqual(provider.cached_scale_id, "ctx")
        nat = next(t for t in plan.tiles if t.scale_id == "native")
        provider.materialize(nat, scales["native"])
        self.assertEqual(provider.cache_evictions, 1)  # single-slot cache
        self.assertEqual(provider.cached_scale_id, "native")

    def test_batch_generator_lazy_and_chunked(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        gen = provider.materialize_batch(plan.tiles, scales, batch_size=2)
        first = next(gen)
        self.assertEqual(provider.materialized_count, 1)   # lazy: không pre-allocate
        self.assertEqual(first.chunk, 0)
        chunks = [first.chunk] + [m.chunk for m in gen]
        self.assertEqual(chunks, [0, 0, 1, 1, 2, 2])       # 6 tiles, batch 2

    def test_original_image_never_mutated(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, tile_padding=4,
                         context_enabled=True, context_max_side=100)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        for spec in plan.tiles:
            provider.materialize(spec, scales[spec.scale_id])
        provider.close()
        np.testing.assert_array_equal(np.array(self.img), self.original)

    def test_metadata_only_serialization(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        mat = provider.materialize(plan.tiles[0], scales[plan.tiles[0].scale_id])
        self.assertNotIn("array", mat.to_dict())
        self.assertNotIn("pixels", json.dumps(mat.to_dict()))

    def test_scale_mismatch_raises(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        ctx_scale = dataclasses.replace(scales["native"], scale_id="khac")
        with self.assertRaises(ValueError):
            provider.materialize(plan.tiles[0], ctx_scale)

    def test_out_of_bounds_raster_box_raises_no_silent_crop(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        bad = dataclasses.replace(plan.tiles[0], raster_box=(0, 0, 99999, 99999))
        with self.assertRaises(ValueError):
            provider.materialize(bad, scales["native"])
        # zero/negative-area raster box cũng phải raise
        bad2 = dataclasses.replace(plan.tiles[0], raster_box=(10, 10, 10, 50))
        with self.assertRaises(ValueError):
            provider.materialize(bad2, scales["native"])

    def test_unsupported_resample_raises_no_substitution(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        scales = self.scales_by_id(plan)
        bad_scale = dataclasses.replace(scales["native"], resample="bicubic")
        with self.assertRaises(ValueError):
            provider.materialize(plan.tiles[0], bad_scale)

    def test_invalid_constructor_and_batch_args(self):
        with self.assertRaises(TypeError):
            TileProvider("not an image")
        with self.assertRaises(ValueError):
            TileProvider(self.img, max_cached_scales=0)
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        with self.assertRaises(ValueError):
            list(provider.materialize_batch(plan.tiles, self.scales_by_id(plan), 0))
        with self.assertRaises(ValueError):
            list(provider.materialize_batch(plan.tiles, {}, 2))

    def test_close_releases_cache(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, context_enabled=False)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img)
        provider.materialize(plan.tiles[0], self.scales_by_id(plan)["native"])
        provider.close()
        self.assertIsNone(provider.cached_scale_id)
        self.assertEqual(provider.stats()["dedup_entries"], 0)

    # --- C26: dedup nội dung (ctx == native trên ảnh nhỏ) ----------------------
    def _identical_plan(self):
        # ảnh 300x200 < context_max_side 1600 → ctx target == source == native;
        # tile_size 512 → 1 tile native phủ toàn ảnh ⇒ cùng content_key
        cfg = AeroConfig(tile_size=512, tile_overlap=64)
        plan = plan_for((300, 200), cfg)
        ctx = next(t for t in plan.tiles if t.scale_id == "ctx")
        nat = next(t for t in plan.tiles if t.scale_id == "native")
        self.assertEqual(ctx.content_key, nat.content_key)
        return plan, ctx, nat

    def test_dedup_reuses_identical_inference_input(self):
        plan, ctx, nat = self._identical_plan()
        scales = self.scales_by_id(plan)
        provider = TileProvider(self.img)
        m1 = provider.materialize(ctx, scales["ctx"])
        m2 = provider.materialize(nat, scales["native"])
        self.assertFalse(m1.dedup_hit)
        self.assertTrue(m2.dedup_hit)
        self.assertIs(m2.array, m1.array)          # tham chiếu chia sẻ, không copy
        np.testing.assert_array_equal(m1.array, self.original)
        self.assertEqual(provider.dedup_hits, 1)
        self.assertEqual(provider.materialized_count, 2)
        stats = provider.stats()
        self.assertEqual(stats["dedup_hits"], 1)
        self.assertEqual(stats["dedup_max_entries"], 4)

    def test_dedup_metadata_kept_for_both_tiles(self):
        # metadata của cả hai tile được GIỮ trong plan; tile hit vẫn mang
        # tile_id/scale_id của chính nó (consumer trace được cả hai)
        plan, ctx, nat = self._identical_plan()
        scales = self.scales_by_id(plan)
        provider = TileProvider(self.img)
        provider.materialize(ctx, scales["ctx"])
        m2 = provider.materialize(nat, scales["native"])
        self.assertEqual(m2.tile_id, nat.tile_id)
        self.assertEqual(m2.scale_id, "native")
        self.assertEqual(len([t for t in plan.tiles if t.scale_id == "ctx"]), 1)
        self.assertEqual(len([t for t in plan.tiles if t.scale_id == "native"]), 1)

    def test_dedup_disabled_no_hits(self):
        plan, ctx, nat = self._identical_plan()
        scales = self.scales_by_id(plan)
        provider = TileProvider(self.img, dedup_max_entries=0)
        m1 = provider.materialize(ctx, scales["ctx"])
        m2 = provider.materialize(nat, scales["native"])
        self.assertFalse(m1.dedup_hit)
        self.assertFalse(m2.dedup_hit)
        self.assertIsNot(m1.array, m2.array)       # không reuse: hai mảng độc lập
        self.assertEqual(provider.dedup_hits, 0)

    def test_dedup_bounded_entries(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32)
        plan = plan_for((300, 200), cfg)
        scales = self.scales_by_id(plan)
        provider = TileProvider(self.img, dedup_max_entries=2)
        for spec in plan.tiles:
            provider.materialize(spec, scales[spec.scale_id])
        self.assertLessEqual(provider.stats()["dedup_entries"], 2)
        with self.assertRaises(ValueError):
            TileProvider(self.img, dedup_max_entries=-1)

    # --- C26: kiểm tra ngân sách/contract TRƯỚC cấp phát pixel ----------------
    def test_validation_raises_before_resize_allocation(self):
        cfg = AeroConfig(tile_size=512, tile_overlap=64, context_max_side=100)
        plan = plan_for((300, 200), cfg)
        ctx_scale = plan.scales[0]                 # target (100, 67) ≠ source
        ctx_tile = next(t for t in plan.tiles if t.scale_id == "ctx")
        self.assertEqual(tuple(ctx_scale.target_size), (100, 67))
        provider = TileProvider(self.img)
        bad_resample = dataclasses.replace(ctx_scale, resample="bicubic")
        with mock.patch.object(Image.Image, "resize",
                               side_effect=AssertionError("alloc trước validate")):
            with self.assertRaises(ValueError):
                provider.materialize(ctx_tile, bad_resample)
        bad_target = dataclasses.replace(ctx_scale, target_size=(0, 67))
        with mock.patch.object(Image.Image, "resize",
                               side_effect=AssertionError("alloc trước validate")):
            with self.assertRaises(ValueError):
                provider.materialize(ctx_tile, bad_target)

    def test_native_identity_skips_resize_allocation(self):
        cfg = AeroConfig(tile_size=512, tile_overlap=64)
        plan = plan_for((300, 200), cfg)
        provider = TileProvider(self.img, dedup_max_entries=0)
        nat = next(t for t in plan.tiles if t.scale_id == "native")
        with mock.patch.object(Image.Image, "resize",
                               side_effect=AssertionError("identity phải skip resize")):
            mat = provider.materialize(nat, self.scales_by_id(plan)["native"])
        np.testing.assert_array_equal(mat.array, self.original)
        # identity path: không có resize allocation (latency ~ 0)
        self.assertLess(provider.stats()["scale_latencies_seconds"]["native"], 0.001)

    def test_scale_cache_reused_without_reallocation(self):
        cfg = AeroConfig(tile_size=128, tile_overlap=32, multiscale=True,
                         experimental_scales=(0.5,), max_scales=3)
        plan = plan_for((300, 200), cfg)
        exp_scale = next(s for s in plan.scales if s.experimental)
        exp_tiles = [t for t in plan.tiles if t.scale_id == exp_scale.scale_id]
        self.assertGreaterEqual(len(exp_tiles), 2)
        provider = TileProvider(self.img, dedup_max_entries=0)
        calls = {"n": 0}
        orig_resize = Image.Image.resize

        def counting_resize(self, size, resample, *a, **k):
            calls["n"] += 1
            return orig_resize(self, size, resample, *a, **k)

        with mock.patch.object(Image.Image, "resize", counting_resize):
            provider.materialize(exp_tiles[0], exp_scale)
            provider.materialize(exp_tiles[1], exp_scale)
        self.assertEqual(calls["n"], 1)            # tile 2 dùng lại scale cache
        self.assertEqual(provider.cache_evictions, 0)

    # --- C26: grouped execution order giảm eviction -----------------------------
    def test_grouped_order_reduces_cache_evictions(self):
        from core.aero.imaging.resolution import execution_order
        cfg = AeroConfig(tile_size=128, tile_overlap=32, multiscale=True,
                         experimental_scales=(0.5,), max_scales=3)
        plan = plan_for((300, 200), cfg)
        scales = self.scales_by_id(plan)
        grouped = TileProvider(self.img, dedup_max_entries=0)
        for t in execution_order(plan, grouped=True):
            grouped.materialize(t, scales[t.scale_id])
        self.assertEqual(grouped.cache_evictions, len(plan.scales) - 1)
        # đối chứng: round-robin giữa các scale (kiểu selection cũ của CLI)
        by_scale = {s.scale_id: [t for t in plan.tiles if t.scale_id == s.scale_id]
                    for s in plan.scales}
        interleaved = []
        while any(by_scale.values()):
            for sid in list(by_scale):
                if by_scale[sid]:
                    interleaved.append(by_scale[sid].pop(0))
        rr = TileProvider(self.img, dedup_max_entries=0)
        for t in interleaved:
            rr.materialize(t, scales[t.scale_id])
        self.assertGreater(rr.cache_evictions, grouped.cache_evictions)


class Phase02CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.img = self.tmp / "mau.png"
        rng = np.random.default_rng(9)
        arr = np.full((160, 120, 3), 220, np.uint8)
        arr -= rng.integers(0, 60, (160, 120, 1)).astype(np.uint8)
        Image.fromarray(arr).save(self.img)

    def run_cli(self, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = aero_profile.main(argv)
        return rc, buf.getvalue()

    def test_plan_command_stdout_and_out(self):
        rc, out = self.run_cli(["plan", str(self.img)])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["state"], "success")
        self.assertIsNotNone(data["plan"])
        out_file = self.tmp / "plan.json"
        rc, _ = self.run_cli(["plan", str(self.img), "--out", str(out_file)])
        self.assertEqual(rc, 0)
        self.assertTrue(out_file.is_file())

    def test_plan_missing_file_failed(self):
        rc, out = self.run_cli(["plan", str(self.tmp / "khong_co.png")])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out)["state"], "failed")

    def test_plan_emf_not_applicable(self):
        emf = self.tmp / "anh.emf"
        emf.write_bytes(b"fake emf bytes")
        rc, out = self.run_cli(["plan", str(emf)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out)["state"], "not_applicable")

    def test_plan_manifest_mini_with_materialize(self):
        other = self.tmp / "khac.png"
        Image.fromarray(np.full((50, 50, 3), 128, np.uint8)).save(other)
        manifest = {"entries": [
            {"key": "ok", "path": str(self.img), "sha256": sha256_file(self.img)},
            {"key": "sai_sha", "path": str(other), "sha256": "0" * 64},
            {"key": "thieu", "path": str(self.tmp / "khong_co.png")},
        ]}
        mpath = self.tmp / "manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        out_dir = self.tmp / "bench02"
        rc, _ = self.run_cli(["plan-manifest", str(mpath), "--out-dir", str(out_dir),
                              "--materialize", "1"])
        self.assertEqual(rc, 0)
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["report_version"], "phase02-plan-1")
        self.assertEqual(report["state_counts"].get("success"), 1)
        self.assertEqual(report["state_counts"].get("failed"), 2)
        entries = {e["key"]: e for e in report["entries"]}
        self.assertTrue(entries["sai_sha"]["sha_verified"] is False)
        ok = entries["ok"]
        self.assertTrue((out_dir / "plans" / "ok.json").exists())
        self.assertFalse((out_dir / "plans" / "sai_sha.json").exists())
        self.assertIsNotNone(ok["plan_summary"])
        self.assertGreater(ok["plan_summary"]["tiles_total"], 0)
        self.assertEqual(ok["plan_summary"]["estimated_buffer_bytes"],
                         ok["plan_summary"]["planned_pixels"] * 3)
        self.assertTrue(all(c["fully_covered"] for c in ok["plan_summary"]["coverage"]))
        mat = ok["materialization"]
        self.assertTrue(mat["attempted"])
        self.assertEqual(mat["errors"], [])
        self.assertIn("disclaimer", report)

    def test_coords_diagnose_success(self):
        rc, out = self.run_cli(["coords-diagnose", str(self.img)])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["state"], "success")
        self.assertEqual(data["tiles_failed"], 0)
        self.assertGreaterEqual(data["tiles_checked"], 1)

    def test_tile_bench_success(self):
        rc, out = self.run_cli(["tile-bench", str(self.img), "--tiles", "2",
                                "--batch", "1"])
        self.assertEqual(rc, 0)
        data = json.loads(out)
        self.assertEqual(data["state"], "success")
        self.assertEqual(data["tiles_materialized"], 2)
        self.assertEqual(data["batch_size"], 1)
        for t in data["tiles"]:
            self.assertEqual(t["dtype"], "uint8")
            self.assertEqual(len(t["shape"]), 3)
        self.assertEqual(data["errors"], [])
        self.assertIn("rss_mb_before", data)

    def test_phase01_profile_command_still_works(self):
        rc, out = self.run_cli(["profile", str(self.img),
                                "--out", str(self.tmp / "p.json")])
        self.assertEqual(rc, 0)
        data = json.loads((self.tmp / "p.json").read_text(encoding="utf-8"))
        self.assertEqual(data["state"], "success")


if __name__ == "__main__":
    unittest.main()