"""Unit tests cho Phase 02: tile grid, planner (quyết định + budget),
coverage slab-interval, AeroConfig Phase 02 fields.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.aero.regions.coverage import validate_coverage  # noqa: E402
from core.aero.imaging.resolution import (  # noqa: E402
    BUDGET_ENFORCEMENT, LEGACY_TILE_OVERLAP, LEGACY_TILE_SIZE, PlannerInput,
    ResolutionBudget, execution_order, generate_tile_grid, plan_resolution,
    tile_content_key,
)
from core.aero.imaging.transforms import TransformChain  # noqa: E402
from core.aero.types import AeroConfig  # noqa: E402

SHA = "ab" * 32


def fake_tile(scale_id, box, applied=False):
    return SimpleNamespace(scale_id=scale_id, source_box=box,
                           padding={"px": 0, "applied": applied})


class TileGridTests(unittest.TestCase):
    def test_invalid_params_raise(self):
        for tile, overlap, padding in [(0, 0, 0), (-5, 0, 0), (500, 500, 0),
                                       (500, 600, 0), (500, -1, 0), (500, 0, -1)]:
            with self.assertRaises(ValueError, msg=f"tile={tile} overlap={overlap}"):
                generate_tile_grid(1000, 1000, tile, overlap, padding)

    def test_randomized_invariants(self):
        rng = np.random.default_rng(101)
        for _ in range(40):
            w = int(rng.integers(1, 12000))
            h = int(rng.integers(1, 12000))
            tile = int(rng.integers(64, 3000))
            overlap = int(rng.integers(0, tile))
            tiles = generate_tile_grid(w, h, tile, overlap)
            origins = set()
            covered_x = []
            for t in tiles:
                self.assertGreaterEqual(t.x0, 0)
                self.assertGreaterEqual(t.y0, 0)
                self.assertLessEqual(t.x1, w)
                self.assertLessEqual(t.y1, h)
                self.assertGreater(t.x1, t.x0)          # không zero-area
                self.assertGreater(t.y1, t.y0)
                self.assertLessEqual(t.x1 - t.x0, tile)
                self.assertLessEqual(t.y1 - t.y0, tile)
                key = (t.x0, t.y0)
                self.assertNotIn(key, origins, "tile trùng origin")
                origins.add(key)
                covered_x.append((t.x0, t.x1))
            # row-major: index tăng thì (row, col) tăng theo thứ tự từ điển
            keys = [(t.row, t.col) for t in tiles]
            self.assertEqual(keys, sorted(keys))
            # phủ hết chiều rộng: max x1 == w, min x0 == 0
            self.assertEqual(min(x0 for x0, _ in covered_x), 0)
            self.assertEqual(max(x1 for _, x1 in covered_x), w)
            # stride <= tile: không có khe giữa 2 tile cùng hàng liền nhau
            xs = sorted({x0 for x0, _ in covered_x})
            for a, b in zip(xs, xs[1:]):
                self.assertLess(b - a, tile)

    def test_coverage_via_validator_random(self):
        rng = np.random.default_rng(103)
        for _ in range(15):
            w = int(rng.integers(100, 9000))
            h = int(rng.integers(100, 9000))
            tile = int(rng.integers(200, 2600))
            overlap = int(rng.integers(0, min(240, tile - 1)))
            grid = generate_tile_grid(w, h, tile, overlap)
            tiles = [fake_tile("s", (t.x0, t.y0, t.x1, t.y1)) for t in grid]
            rep = validate_coverage((w, h), tiles)
            self.assertTrue(rep.fully_covered, f"{w}x{h} tile={tile}")
            self.assertAlmostEqual(rep.coverage_fraction, 1.0, places=6)
            self.assertEqual(rep.uncovered, ())

    def test_exact_multiple_no_duplicate_edge_tile(self):
        # w đúng bội stride+tile: không thêm origin clamped trùng
        tiles = generate_tile_grid(4800, 2400, 2400, 240)
        xs = sorted({t.x0 for t in tiles})
        self.assertEqual(len(xs), len(set(xs)))
        self.assertEqual(max(t.x1 for t in tiles), 4800)

    def test_small_image_single_origin(self):
        tiles = generate_tile_grid(100, 50, 2400, 240)
        self.assertEqual(len(tiles), 1)
        self.assertEqual((tiles[0].x0, tiles[0].y0, tiles[0].x1, tiles[0].y1),
                         (0.0, 0.0, 100.0, 50.0))


class PlannerTests(unittest.TestCase):
    def plan(self, size=(5000, 3000), config=None, budgets=None, quality=None):
        inp = PlannerInput(image_sha256=SHA, normalized_size=size,
                           quality_summary=quality)
        return plan_resolution(inp, config or AeroConfig(), budgets)

    def codes(self, result):
        return [e.code for e in result.events]

    def test_deterministic_same_plan(self):
        r1 = self.plan()
        r2 = self.plan()
        self.assertEqual(r1.plan.to_dict(), r2.plan.to_dict())
        self.assertEqual(r1.plan.to_json(), r2.plan.to_json())
        self.assertEqual([c.to_dict() for c in r1.coverage_reports],
                         [c.to_dict() for c in r2.coverage_reports])

    def test_default_plan_shape_and_legacy_flag(self):
        r = self.plan()
        self.assertEqual(r.state, "success")
        p = r.plan
        self.assertEqual([s.scale_id for s in p.scales], ["ctx", "native"])
        self.assertTrue(p.legacy_geometry)
        self.assertFalse(p.geometry_reference["validated_optimal"])
        self.assertEqual(p.geometry_reference["legacy_anchor"]["tile_size"],
                         LEGACY_TILE_SIZE)
        self.assertEqual(p.plan_version, "aero-resolution-02")

    def test_context_is_exactly_one_tile(self):
        r = self.plan(size=(9000, 7000))
        ctx = [t for t in r.plan.tiles if t.scale_id == "ctx"]
        self.assertEqual(len(ctx), 1)
        self.assertEqual(ctx[0].source_box, (0.0, 0.0, 9000.0, 7000.0))
        self.assertTrue(r.plan.context_pass["enabled"])

    def test_tile_ids_unique_and_patterned(self):
        r = self.plan()
        ids = [t.tile_id for t in r.plan.tiles]
        self.assertEqual(len(ids), len(set(ids)))
        for t in r.plan.tiles:
            self.assertTrue(t.tile_id.startswith(SHA[:12]))
            self.assertIn(t.scale_id, t.tile_id)

    def test_small_image_plan(self):
        r = self.plan(size=(100, 50))
        native = [t for t in r.plan.tiles if t.scale_id == "native"]
        self.assertEqual(len(native), 1)
        self.assertEqual(native[0].output_size, (100, 50))
        self.assertEqual(native[0].processing_box, (0.0, 0.0, 100.0, 50.0))

    def test_extreme_aspect_ratios(self):
        for size in [(10000, 10), (10, 10000), (1, 1), (2, 9999)]:
            r = self.plan(size=size)
            self.assertEqual(r.state, "success", f"size={size}")
            for rep in r.coverage_reports:
                self.assertTrue(rep.fully_covered, f"size={size}")

    def test_zero_size_failed(self):
        r = self.plan(size=(0, 100))
        self.assertEqual(r.state, "failed")
        self.assertIsNone(r.plan)
        self.assertIn("plan_invalid_size", self.codes(r))

    def test_invalid_experimental_scale_failed(self):
        for bad in [(0,), (-0.5,), (float("nan"),)]:
            cfg = AeroConfig(multiscale=True, experimental_scales=bad)
            r = self.plan(config=cfg)
            self.assertEqual(r.state, "failed")
            self.assertIn("plan_failed", self.codes(r))

    def test_multiscale_flag_and_experimental_scales(self):
        cfg = AeroConfig(multiscale=True, experimental_scales=(0.5, 0.25), max_scales=4)
        r = self.plan(config=cfg)
        self.assertFalse(r.plan.legacy_geometry)
        exp = [s for s in r.plan.scales if s.experimental]
        self.assertEqual(len(exp), 2)
        # scale_id mang hệ số thực; target_size <= max_side yêu cầu
        for s in exp:
            self.assertLessEqual(max(s.target_size), s.requested_max_side)

    def test_effective_scale_from_actual_dims(self):
        # 5000x3000 → ctx max_side 1600: 1600x960 exact; dùng size lẻ để có số thực
        r = self.plan(size=(5001, 3001), config=AeroConfig(context_max_side=1000))
        ctx = next(s for s in r.plan.scales if s.role == "context")
        self.assertAlmostEqual(ctx.effective_scale_x, ctx.target_size[0] / 5001)
        self.assertAlmostEqual(ctx.effective_scale_y, ctx.target_size[1] / 3001)

    def test_quality_is_context_only_not_routing(self):
        q_blurry = {"blur": 0.01, "note": "mờ giả định"}
        q_sharp = {"blur": 9999.0, "note": "sắc giả định"}
        r1 = self.plan(quality=q_blurry)
        r2 = self.plan(quality=q_sharp)
        self.assertEqual(r1.state, "success")     # không reject vì hint yếu
        self.assertEqual([t.tile_id for t in r1.plan.tiles],
                         [t.tile_id for t in r2.plan.tiles])
        self.assertEqual(r1.plan.quality_context, q_blurry)
        self.assertEqual(r2.plan.quality_context, q_sharp)

    def test_budget_max_pixels_per_tile_shrinks_tile(self):
        budgets = ResolutionBudget(max_pixels_per_tile=1_000_000)  # → tile 1000
        r = self.plan(budgets=budgets)
        self.assertEqual(r.state, "success")
        self.assertEqual(r.plan.geometry_reference["tile_size"], 1000)
        acts = r.plan.degradation["actions"]
        self.assertEqual(acts[0]["budget"], "max_pixels_per_tile")
        for rep in r.coverage_reports:
            self.assertTrue(rep.fully_covered)

    def test_budget_max_scales_priority(self):
        cfg = AeroConfig(multiscale=True, experimental_scales=(0.5, 0.25))
        # 4 scales: ctx, native, exp0, exp1
        r3 = self.plan(config=cfg, budgets=ResolutionBudget(max_scales=3))
        self.assertEqual([s.scale_id for s in r3.plan.scales],
                         ["native", "ctx", "exp_0_0.5"])
        r2 = self.plan(config=cfg, budgets=ResolutionBudget(max_scales=2))
        self.assertEqual([s.scale_id for s in r2.plan.scales], ["native", "ctx"])
        r1 = self.plan(config=cfg, budgets=ResolutionBudget(max_scales=1))
        self.assertEqual([s.scale_id for s in r1.plan.scales], ["native"])
        self.assertIn("max_scales", r1.plan.degradation["limiting_budgets"])
        # native không bao giờ bị bỏ
        self.assertIn("native", [s.scale_id for s in r1.plan.scales])

    def test_budget_max_scales_zero_failed(self):
        r = self.plan(budgets=ResolutionBudget(max_scales=0))
        self.assertEqual(r.state, "failed")

    def test_budget_max_tiles_hard_compliance_keeps_native(self):
        # C26: 5000x3000 cần 6 tile detail > 2 → hard budget tuân thủ bằng cách
        # TĂNG tile_size (2400→3000, bước 1px tất định); native GIỮ nguyên
        # (hết mâu thuẫn với nguyên tắc bảo toàn native của max_scales),
        # không cắt tile, coverage đầy đủ.
        r = self.plan(budgets=ResolutionBudget(max_tiles_per_scale=2))
        self.assertEqual(r.state, "success")
        self.assertEqual([s.scale_id for s in r.plan.scales], ["ctx", "native"])
        self.assertEqual(r.plan.geometry_reference["tile_size"], 3000)
        detail = [t for t in r.plan.tiles if t.scale_id == "native"]
        self.assertEqual(len(detail), 2)
        self.assertIn("budget_max_tiles_complied", self.codes(r))
        act = next(a for a in r.plan.degradation["actions"]
                   if a["budget"] == "max_tiles_per_scale")
        self.assertEqual(act["enforcement"], "hard")
        self.assertTrue(all(rep.fully_covered for rep in r.coverage_reports))

    def test_budget_max_tiles_without_context_hard_compliance(self):
        cfg = AeroConfig(context_enabled=False)
        r = self.plan(config=cfg, budgets=ResolutionBudget(max_tiles_per_scale=2))
        self.assertEqual([s.scale_id for s in r.plan.scales], ["native"])
        self.assertEqual(r.plan.geometry_reference["tile_size"], 3000)
        self.assertEqual(len(r.plan.tiles), 2)
        act = next(a for a in r.plan.degradation["actions"]
                   if a["budget"] == "max_tiles_per_scale")
        self.assertEqual(act["enforcement"], "hard")

    def test_budget_hard_infeasible_failed(self):
        # max_tiles=1 cần tile_size >= 5000 nhưng max_pixels_per_tile=2400^2
        # chặn trần → hai hard budget không đồng thời thỏa → FAILED tường minh
        budgets = ResolutionBudget(max_tiles_per_scale=1,
                                   max_pixels_per_tile=LEGACY_TILE_SIZE ** 2)
        r = self.plan(budgets=budgets)
        self.assertEqual(r.state, "failed")
        self.assertIn("plan_infeasible", self.codes(r))

    def test_budget_max_tiles_zero_failed(self):
        r = self.plan(budgets=ResolutionBudget(max_tiles_per_scale=0))
        self.assertEqual(r.state, "failed")

    def test_budget_enforcement_classification_in_plan(self):
        r = self.plan(budgets=ResolutionBudget(max_total_planned_pixels=10_000))
        enf = r.plan.budgets["enforcement"]
        self.assertEqual(enf, BUDGET_ENFORCEMENT)
        for hard in ("max_scales", "max_tiles_per_scale", "max_pixels_per_tile"):
            self.assertEqual(enf[hard], "hard")
        self.assertEqual(enf["max_total_planned_pixels"], "advisory")
        self.assertEqual(enf["planning_time_budget_seconds"], "advisory")
        # mọi action trong degradation đều mang enforcement tag
        for act in r.plan.degradation["actions"]:
            self.assertIn(act["enforcement"], ("hard", "advisory"))
        adv = next(a for a in r.plan.degradation["actions"]
                   if a["budget"] == "max_total_planned_pixels")
        self.assertEqual(adv["enforcement"], "advisory")

    def test_content_key_identical_for_ctx_native_small_image(self):
        # ảnh nhỏ: ctx target == native target == source → cùng nội dung pixel
        r = self.plan(size=(186, 126))
        ctx = [t for t in r.plan.tiles if t.scale_id == "ctx"]
        nat = [t for t in r.plan.tiles if t.scale_id == "native"]
        self.assertEqual(len(ctx), 1)
        self.assertEqual(len(nat), 1)
        self.assertEqual(ctx[0].content_key, nat[0].content_key)
        self.assertEqual(ctx[0].source_box, nat[0].source_box)
        # khóa nằm trong serialization, không chứa scale_id/tile_id
        self.assertNotIn("ctx", ctx[0].content_key)
        self.assertIn(ctx[0].content_key, json.dumps(ctx[0].to_dict()))

    def test_content_key_differs_across_different_content(self):
        r = self.plan(size=(5000, 3000))
        ctx = next(t for t in r.plan.tiles if t.scale_id == "ctx")
        nat = next(t for t in r.plan.tiles if t.scale_id == "native")
        self.assertNotEqual(ctx.content_key, nat.content_key)
        # cùng scale, tile khác raster_box → khóa khác
        detail = [t for t in r.plan.tiles if t.scale_id == "native"]
        keys = [t.content_key for t in detail]
        self.assertEqual(len(keys), len(set(keys)))

    def test_tile_content_key_function_matches_spec(self):
        r = self.plan(size=(186, 126))
        t = r.plan.tiles[0]
        scale = next(s for s in r.plan.scales if s.scale_id == t.scale_id)
        self.assertEqual(
            t.content_key,
            tile_content_key(scale.target_size, scale.resample, t.raster_box,
                             int(t.padding["px"]), t.output_size))

    def test_raster_box_clamped_within_scale_target(self):
        # C26 regression (brotex 10503x5904 @0.5): composition float64 từng đẩy
        # ceil() vượt 1px biên ảnh (tile exp r000c004 có raster x1=5253 > 5252)
        # → provider raise. Mọi raster_box phải nằm trong target của scale,
        # half-open, và proc_size khớp raster theo construction.
        cfg = AeroConfig(multiscale=True, experimental_scales=(0.5,), max_scales=3)
        r = self.plan(size=(10503, 5904), config=cfg)
        self.assertEqual(r.state, "success")
        by_id = {s.scale_id: s for s in r.plan.scales}
        self.assertEqual(by_id["exp_0_0.5"].target_size[0], 5252)
        for t in r.plan.tiles:
            tw, th = by_id[t.scale_id].target_size
            rx0, ry0, rx1, ry1 = t.raster_box
            self.assertGreaterEqual(rx0, 0, t.tile_id)
            self.assertGreaterEqual(ry0, 0, t.tile_id)
            self.assertLessEqual(rx1, tw, t.tile_id)
            self.assertLessEqual(ry1, th, t.tile_id)
            self.assertGreater(rx1, rx0, t.tile_id)
            self.assertGreater(ry1, ry0, t.tile_id)
            self.assertEqual((rx1 - rx0, ry1 - ry0), tuple(t.processing_size),
                             t.tile_id)
            self.assertEqual((t.output_size[0], t.output_size[1]),
                             (rx1 - rx0, ry1 - ry0), t.tile_id)  # padding=0 mặc định

    def test_execution_order_grouped_and_plan_order(self):
        cfg = AeroConfig(multiscale=True, experimental_scales=(0.5,), max_scales=3)
        r = self.plan(config=cfg)
        plan_tiles = list(r.plan.tiles)
        grouped = execution_order(r.plan, grouped=True)
        # cùng tập tile, không mất/không trùng
        self.assertEqual(sorted(t.tile_id for t in grouped),
                         sorted(t.tile_id for t in plan_tiles))
        # grouped: block liên tục theo scale, đúng thứ tự plan.scales
        sids = [t.scale_id for t in grouped]
        blocks = [s for i, s in enumerate(sids) if i == 0 or s != sids[i - 1]]
        self.assertEqual(len(blocks), len(set(sids)))
        scale_order = [s.scale_id for s in r.plan.scales]
        self.assertEqual(blocks, [s for s in scale_order if s in set(sids)])
        # grouped=False: nguyên thứ tự plan (controller tự do lập lịch)
        self.assertEqual(execution_order(r.plan, grouped=False), tuple(plan_tiles))

    def test_budget_total_pixels_violation_recorded_not_cut(self):
        budgets = ResolutionBudget(max_total_planned_pixels=10_000)
        r_full = self.plan()
        r = self.plan(budgets=budgets)
        self.assertEqual(len(r.plan.tiles), len(r_full.plan.tiles))  # không cắt tile
        self.assertIn("budget_total_pixels_exceeded", self.codes(r))
        act = next(a for a in r.plan.degradation["actions"]
                   if a["budget"] == "max_total_planned_pixels")
        self.assertTrue(act["exceeded"])

    def test_transform_chains_reconstructible_and_consistent(self):
        r = self.plan()
        for t in r.plan.tiles:
            chain = TransformChain.from_dict(t.transform_chain)  # không raise
            pad = t.padding["px"]
            padded_box = (t.processing_box[0] + pad, t.processing_box[1] + pad,
                          t.processing_box[2] + pad, t.processing_box[3] + pad)
            fwd = chain.box(t.source_box)
            for a, b in zip(fwd, padded_box):
                self.assertAlmostEqual(a, b, delta=1e-6)
            back = chain.box_inverse(padded_box)
            for a, b in zip(back, t.source_box):
                self.assertAlmostEqual(a, b, delta=1e-6)

    def test_raster_box_consistent_with_boxes(self):
        """raster_box (int, tuyệt đối) phải bọc box liên tục tuyệt đối
        (= processing_box + origin) với slack ≤ 1px/cạnh, và kích thước khớp
        processing_size/output_size theo construction — kể cả scale lẻ có
        origin phân số (multiscale 0.5)."""
        cfg = AeroConfig(context_max_side=1000, multiscale=True,
                         experimental_scales=(0.5,), max_scales=4)
        r = self.plan(size=(5001, 3001), config=cfg)
        fractional_origins = 0
        for t in r.plan.tiles:
            chain = TransformChain.from_dict(t.transform_chain)
            origin = next((-m[4], -m[5]) for name, m in chain.steps
                          if name == "tile_origin")
            if origin != (0.0, 0.0):
                fractional_origins += 1
            pb = t.processing_box
            cont = (pb[0] + origin[0], pb[1] + origin[1],
                    pb[2] + origin[0], pb[3] + origin[1])
            rx0, ry0, rx1, ry1 = t.raster_box
            self.assertLessEqual(rx0, cont[0] + 1e-6)
            self.assertLessEqual(ry0, cont[1] + 1e-6)
            self.assertGreaterEqual(rx1, cont[2] - 1e-6)
            self.assertGreaterEqual(ry1, cont[3] - 1e-6)
            self.assertLessEqual(max(cont[0] - rx0, cont[1] - ry0,
                                     rx1 - cont[2], ry1 - cont[3]), 1.0 + 1e-6)
            self.assertEqual((rx1 - rx0, ry1 - ry0), tuple(t.processing_size))
            pad = t.padding["px"]
            self.assertEqual(tuple(t.output_size),
                             (rx1 - rx0 + 2 * pad, ry1 - ry0 + 2 * pad))
        self.assertGreater(fractional_origins, 0, "phải có tile origin phân số để test")

    def test_overlap_recorded_for_detail_tiles(self):
        r = self.plan()
        detail = sorted((t for t in r.plan.tiles if t.scale_id == "native"),
                        key=lambda t: (t.row, t.col))
        second_col = next(t for t in detail if t.col == 1)
        self.assertAlmostEqual(second_col.overlap["left"], float(LEGACY_TILE_OVERLAP))
        first_col = next(t for t in detail if t.col == 0)
        self.assertEqual(first_col.overlap["left"], 0.0)

    def test_plan_serialization_json_safe(self):
        r = self.plan()
        data = json.loads(r.plan.to_json())
        self.assertIn("scales", data)
        self.assertIn("tiles", data)
        json.dumps(r.to_dict())  # PlanResult serializable

    def test_no_pixels_in_plan(self):
        r = self.plan()
        text = r.plan.to_json()
        for forbidden in ("array", "pixels", "base64", "numpy"):
            self.assertNotIn(f"\"{forbidden}\"", text)


class CoverageTests(unittest.TestCase):
    def test_full_coverage_single_tile(self):
        rep = validate_coverage((100, 100), [fake_tile("s", (0, 0, 100, 100))])
        self.assertTrue(rep.fully_covered)
        self.assertAlmostEqual(rep.coverage_fraction, 1.0)
        self.assertEqual(rep.uncovered, ())
        self.assertEqual(rep.method, "slab_interval_v1")
        self.assertEqual(rep.edge_tiles, 1)

    def test_known_vertical_gap(self):
        tiles = [fake_tile("s", (0, 0, 40, 100)), fake_tile("s", (60, 0, 100, 100))]
        rep = validate_coverage((100, 100), tiles)
        self.assertFalse(rep.fully_covered)
        self.assertAlmostEqual(rep.coverage_fraction, 0.8)   # 40% + 40%
        self.assertEqual(rep.uncovered, ((40.0, 0.0, 60.0, 100.0),))
        self.assertIn("khe chưa phủ", rep.incomplete_reason)

    def test_gap_merge_across_slabs(self):
        # cùng một khe hở y kéo qua 2 slab x liền kề phải gộp thành 1 rect gọn
        tiles = [fake_tile("s", (0, 0, 40, 40)), fake_tile("s", (40, 0, 100, 40))]
        rep = validate_coverage((100, 100), tiles)
        self.assertFalse(rep.fully_covered)
        self.assertAlmostEqual(rep.coverage_fraction, 0.4)
        self.assertEqual(rep.uncovered, ((0.0, 40.0, 100.0, 100.0),))

    def test_zero_area_and_invalid_tiles_counted(self):
        tiles = [fake_tile("s", (0, 0, 50, 50)),       # phủ 1/4
                 fake_tile("s", (50, 50, 50, 90)),      # zero-area
                 fake_tile("s", (-10, 0, 20, 20))]      # tràn bounds trái
        rep = validate_coverage((100, 100), tiles)
        self.assertEqual(rep.zero_area_tiles, 1)
        self.assertGreaterEqual(rep.invalid_bounds_tiles, 2)
        self.assertFalse(rep.fully_covered)

    def test_no_tiles(self):
        rep = validate_coverage((100, 100), [])
        self.assertFalse(rep.fully_covered)
        self.assertEqual(rep.incomplete_reason, "không có tile nào")

    def test_mixed_scale_raises(self):
        with self.assertRaises(ValueError):
            validate_coverage((100, 100), [fake_tile("a", (0, 0, 10, 10)),
                                           fake_tile("b", (0, 0, 10, 10))])

    def test_invalid_image_size_raises(self):
        with self.assertRaises(ValueError):
            validate_coverage((0, 100), [])

    def test_overlap_stats(self):
        # 2 tile chồng nhau 10px trên ảnh 100x100
        tiles = [fake_tile("s", (0, 0, 60, 100)), fake_tile("s", (50, 0, 100, 100))]
        rep = validate_coverage((100, 100), tiles)
        self.assertTrue(rep.fully_covered)
        stats = rep.overlap_stats
        self.assertAlmostEqual(stats["sum_tile_area"], 11000.0)
        self.assertAlmostEqual(stats["union_area"], 10000.0)
        self.assertAlmostEqual(stats["overlap_area"], 1000.0)
        self.assertAlmostEqual(stats["overlap_fraction_of_sum"], 1000 / 11000, places=6)

    def test_notes_distinguish_geometric_vs_resolution(self):
        rep_ctx = validate_coverage((1000, 1000), [fake_tile("s", (0, 0, 1000, 1000))],
                                    effective_resolution=(250, 250), role="context")
        self.assertIn("KHÔNG chứng minh", rep_ctx.effective_resolution_note)
        rep_nat = validate_coverage((1000, 1000), [fake_tile("s", (0, 0, 1000, 1000))],
                                    effective_resolution=(1000, 1000), role="detail")
        self.assertIn("native", rep_nat.effective_resolution_note)

    def test_padded_tiles_counted(self):
        tiles = [fake_tile("s", (0, 0, 10, 10), applied=True)]
        rep = validate_coverage((10, 10), tiles)
        self.assertEqual(rep.padded_tiles, 1)

    def test_randomized_planner_tiles_all_covered(self):
        rng = np.random.default_rng(107)
        for _ in range(10):
            w = int(rng.integers(500, 8000))
            h = int(rng.integers(500, 8000))
            r = plan_resolution(PlannerInput(image_sha256=SHA, normalized_size=(w, h)),
                                AeroConfig(tile_size=int(rng.integers(300, 3000)),
                                           tile_overlap=int(rng.integers(0, 240))))
            self.assertEqual(r.state, "success")
            for rep in r.coverage_reports:
                self.assertTrue(rep.fully_covered, f"{w}x{h}")
                self.assertAlmostEqual(rep.coverage_fraction, 1.0, places=6)


class AeroConfigPhase02Tests(unittest.TestCase):
    def test_defaults_are_safe_legacy_anchor(self):
        cfg = AeroConfig()
        self.assertEqual(cfg.tile_size, 2400)
        self.assertEqual(cfg.tile_overlap, 240)
        self.assertEqual(cfg.tile_padding, 0)
        self.assertFalse(cfg.multiscale)
        self.assertTrue(cfg.context_enabled)
        self.assertFalse(cfg.enabled)          # kill-switch vẫn mặc định False
        self.assertFalse(cfg.persist_content)  # Amendment 7

    def test_from_dict_normalizes_tuple_fields(self):
        cfg = AeroConfig.from_dict({"experimental_scales": [0.5, 0.25],
                                    "multiscale": True, "unknown_field": 1})
        self.assertEqual(cfg.experimental_scales, (0.5, 0.25))
        self.assertIsInstance(cfg.experimental_scales, tuple)
        self.assertTrue(cfg.multiscale)

    def test_to_dict_json_safe(self):
        json.dumps(AeroConfig().to_dict())


if __name__ == "__main__":
    unittest.main()