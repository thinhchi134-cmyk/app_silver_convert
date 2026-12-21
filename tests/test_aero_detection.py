"""Unit tests Phase 03 — detection contracts (Task 2). Mock thuần, không paddle.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import json
import unittest

from core.aero.regions.detection import (
    DETECTION_VERSION,
    PASS_ROLE_PRIMARY,
    RAW_ACCESS_ENGINE_FILTERED,
    STATUS_ACCEPTED,
    STATUS_REJECTED,
    DetectionBatch,
    DetectionBudget,
    DetectionCandidate,
    DetectorConfig,
    DetectionExecutionReport,
    DetectionResult,
    DetectorCapabilities,
    DetectorIdentity,
    EngineDetections,
    build_candidate,
    detection_cache_key,
    normalized_to_source_chain,
    polygon_bbox,
    validate_engine_polygon,
)
from core.aero.imaging.geometry import CoordinateMapper
from core.aero.imaging.resolution import PlannerInput, plan_resolution
from core.aero.types import AeroConfig

QUAD = ((10.0, 20.0), (110.0, 20.0), (110.0, 50.0), (10.0, 50.0))


def make_engine(**over):
    base = dict(
        image_sha256="a" * 64, frame_id=0, scale_id="native", tile_id="t0",
        content_key="ck", detector_key="d" * 32, config_hash="c" * 32,
        device="cpu", polygons=(QUAD,), scores=(0.91,), input_size=(1500, 1500),
        seconds=0.1)
    base.update(over)
    return EngineDetections(**base)


def make_tile_dict(output_size=(1500, 1500), overlap_left=0.0, overlap_top=0.0,
                   padding_px=0):
    inp = PlannerInput(image_sha256="a" * 64, normalized_size=(3000, 2000), frame_id=0)
    pr = plan_resolution(inp, AeroConfig(tile_size=1500, context_enabled=False))
    tile = pr.plan.tiles[0]
    td = tile.to_dict()
    td["overlap"] = {**td["overlap"], "left": overlap_left, "top": overlap_top}
    td["padding"] = {"px": padding_px, "applied": padding_px > 0}
    td["output_size"] = list(output_size)
    return td


IDENT_DICT = DetectorIdentity(detector="fake_det", model_name="fake",
                              framework="fake").to_dict()


class DetectorConfigTests(unittest.TestCase):
    def test_defaults_verified_anchors(self):
        cfg = DetectorConfig()
        # neo đã xác minh: legacy TILE + DBPostProcess defaults (inference.yml)
        self.assertEqual((cfg.limit_side_len, cfg.limit_type), (2400, "max"))
        self.assertEqual((cfg.thresh, cfg.box_thresh, cfg.unclip_ratio), (0.3, 0.6, 1.5))
        self.assertEqual(cfg.model_name, "PP-OCRv5_server_det")
        self.assertIsNone(cfg.model_dir)

    def test_config_hash_stable_and_discriminating(self):
        self.assertEqual(DetectorConfig().config_hash(), DetectorConfig().config_hash())
        self.assertNotEqual(DetectorConfig(thresh=0.1).config_hash(),
                            DetectorConfig().config_hash())
        self.assertNotEqual(DetectorConfig(device="cpu").config_hash(),
                            DetectorConfig(device="gpu:0").config_hash())

    def test_identity_key_and_dict(self):
        ident = DetectorIdentity(detector="paddle_ppocr_det", model_name="PP-OCRv5_server_det",
                                 framework="paddleocr", framework_version="3.7.0")
        self.assertEqual(ident.identity_key(), ident.identity_key())
        d = ident.to_dict()
        self.assertEqual(d["raw_access"], RAW_ACCESS_ENGINE_FILTERED)
        self.assertIsNone(d["checkpoint_sha256"])   # không fabricate hash

    def test_from_dict_filters_unknown(self):
        cfg = DetectorConfig.from_dict({"thresh": 0.2, "khong_lae": 1})
        self.assertEqual(cfg.thresh, 0.2)

    def test_capabilities_json(self):
        caps = DetectorCapabilities(inputs=("ndarray",), batch_support=True,
                                    max_batch_size=None, devices=("cpu",),
                                    raw_access=RAW_ACCESS_ENGINE_FILTERED,
                                    engine_filtering=True)
        json.loads(json.dumps(caps.to_dict()))


class CacheKeyTests(unittest.TestCase):
    def test_all_dimensions_discriminate(self):
        base = dict(image_sha256="a" * 64, frame_id=0, content_key="ck",
                    detector_key="d" * 32, config_hash="c" * 32, device="cpu")
        k0 = detection_cache_key(**base)
        for field, value in [("image_sha256", "b" * 64), ("frame_id", 1),
                             ("content_key", "ck2"), ("detector_key", "e" * 32),
                             ("config_hash", "f" * 32), ("device", "gpu:0")]:
            other = dict(base)
            other[field] = value
            self.assertNotEqual(k0, detection_cache_key(**other),
                                f"cache key không phân biệt {field}")


class PolygonValidationTests(unittest.TestCase):
    def test_accepts_quad(self):
        ok, reason = validate_engine_polygon(QUAD)
        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_rejects_too_few_points(self):
        ok, reason = validate_engine_polygon(((0.0, 0.0), (1.0, 1.0)))
        self.assertFalse(ok)
        self.assertIn("2 điểm", reason)

    def test_rejects_non_finite(self):
        ok, reason = validate_engine_polygon(
            ((0.0, 0.0), (float("nan"), 1.0), (2.0, 2.0), (0.0, 2.0)))
        self.assertFalse(ok)
        self.assertIn("hữu hạn", reason)

    def test_rejects_degenerate(self):
        ok, reason = validate_engine_polygon(
            ((0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (5.0, 0.0)))
        self.assertFalse(ok)
        self.assertIn("degenerate", reason)

    def test_polygon_bbox(self):
        self.assertEqual(polygon_bbox(QUAD), (10.0, 20.0, 110.0, 50.0))
        self.assertIsNone(polygon_bbox(()))


class BuildCandidateTests(unittest.TestCase):
    def test_identity_transform_native_orientation1(self):
        td = make_tile_dict()
        c = build_candidate(make_engine(), 0, 0.91, "sem", td, IDENT_DICT,
                            source_w=3000, source_h=2000, orientation=1)
        self.assertEqual(c.status, STATUS_ACCEPTED)
        self.assertEqual(c.source_polygon, tuple(QUAD))       # 1:1, không EXIF đổi
        self.assertEqual(c.source_bbox, (10.0, 20.0, 110.0, 50.0))
        self.assertEqual(c.raw_access, RAW_ACCESS_ENGINE_FILTERED)
        self.assertEqual(c.pass_role, PASS_ROLE_PRIMARY)
        self.assertEqual(c.kind, "det")

    def test_candidate_id_deterministic(self):
        td = make_tile_dict()
        args = (make_engine(), 0, 0.9, "s", td, IDENT_DICT, 3000, 2000, 1)
        c1, c2 = build_candidate(*args), build_candidate(*args)
        self.assertEqual(c1.candidate_id, c2.candidate_id)
        # index khác ⇒ id khác
        eng2 = make_engine(polygons=(QUAD, QUAD), scores=(0.9, 0.8))
        c3 = build_candidate(eng2, 1, 0.8, "s", td, IDENT_DICT, 3000, 2000, 1)
        self.assertNotEqual(c1.candidate_id, c3.candidate_id)

    def test_orientation6_matches_hand_computation(self):
        # engine poly (10,20)-(110,50) tile-local; o=6: source = (y, h_src - x)
        td = make_tile_dict()
        c = build_candidate(make_engine(), 0, 0.9, None, td, IDENT_DICT,
                            source_w=3000, source_h=2000, orientation=6)
        expected = tuple((y, 2000.0 - x) for x, y in QUAD)
        self.assertEqual(c.source_polygon, expected)

    def test_exif_continuous_matches_int_mapper_centers(self):
        for o in range(1, 9):
            m = CoordinateMapper(3000, 2000, o)
            chain = normalized_to_source_chain(3000, 2000, o)
            for (i, j) in ((0, 0), (123, 456), (2999, 1999)):
                xn, yn = m.to_normalized(i, j)
                fx, fy = chain.point_inverse(xn + 0.5, yn + 0.5)
                self.assertAlmostEqual(fx, i + 0.5, places=9)
                self.assertAlmostEqual(fy, j + 0.5, places=9)

    def test_malformed_kept_as_rejected_with_reason(self):
        td = make_tile_dict()
        bad = make_engine(polygons=(((0.0, 0.0), (1.0, 1.0)),), scores=(None,))
        c = build_candidate(bad, 0, None, None, td, IDENT_DICT, 3000, 2000, 1)
        self.assertEqual(c.status, STATUS_REJECTED)
        self.assertIsNotNone(c.rejection_reason)
        self.assertEqual(c.engine_polygon, ((0.0, 0.0), (1.0, 1.0)))  # giữ bằng chứng
        self.assertEqual(c.normalized_polygon, ())                    # không bịa tọa độ

    def test_index_out_of_range(self):
        td = make_tile_dict()
        with self.assertRaises(IndexError):
            build_candidate(make_engine(), 5, 0.9, None, td, IDENT_DICT, 3000, 2000, 1)

    def test_to_dict_json_safe(self):
        td = make_tile_dict()
        c = build_candidate(make_engine(), 0, 0.91, "sem", td, IDENT_DICT,
                            3000, 2000, 1)
        d = c.to_dict()
        s = json.dumps(d, ensure_ascii=False)
        self.assertIn("candidate_id", json.loads(s))
        self.assertEqual(DETECTION_VERSION, "aero-detection-03.1")

    def test_boundary_flags_from_overlap(self):
        td = make_tile_dict(overlap_left=120.0, overlap_top=0.0)
        td["overlap"]["touches_right"] = True
        c = build_candidate(make_engine(), 0, 0.9, None, td, IDENT_DICT,
                            3000, 2000, 1)
        self.assertFalse(c.boundary["touches_left"])    # overlap > 0
        self.assertFalse(c.boundary["touches_top"])     # polygon starts at y=20
        self.assertFalse(c.boundary["touches_right"])


class ResultContractTests(unittest.TestCase):
    def _result(self):
        td = make_tile_dict()
        c = build_candidate(make_engine(), 0, 0.91, "sem", td, IDENT_DICT,
                            3000, 2000, 1)
        budget = DetectionBudget(max_tiles_per_image=8)
        report = DetectionExecutionReport(
            state="success", image_sha256="a" * 64, frame_id=0, detector=IDENT_DICT,
            planned_tiles=1, processed_tiles=1, unprocessed_tiles=(),
            tiles_by_scale={"native": 1}, accepted_candidates=1, rejected_candidates=0,
            score_stats={"n": 1, "min": 0.91, "max": 0.91, "mean": 0.91},
            budget=budget.to_dict(), budget_status="not_limited",
            limiting_budgets=(), partial_reasons=(), init_seconds=None,
            predict_seconds=0.1, device="cpu", gpu_memory_mb=None)
        batch = DetectionBatch(batch_id="b0", detector="fake_det", device="cpu",
                               tile_ids=("t0",), n_tiles=1, n_candidates=1,
                               seconds=0.1, cache_hits=0)
        return DetectionResult(state="success", image_sha256="a" * 64, frame_id=0,
                               candidates=(c,), rejected=(), batches=(batch,),
                               report=report)

    def test_result_json_roundtrip(self):
        d = self._result().to_dict()
        s = json.dumps(d, ensure_ascii=False)
        back = json.loads(s)
        self.assertEqual(back["report"]["accepted_candidates"], 1)
        self.assertEqual(back["candidates"][0]["status"], STATUS_ACCEPTED)

    def test_budget_enforcement_documented(self):
        det = DetectionBudget().to_dict()["enforcement"]
        self.assertEqual(det["max_tiles_per_image"], "hard")
        self.assertEqual(det["max_inference_calls"], "hard")
        self.assertEqual(det["inference_time_budget_seconds"], "advisory")


if __name__ == "__main__":
    unittest.main()
