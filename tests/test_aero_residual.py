"""Unit tests Phase 03 — residual search foundation (Task 9). Fake detector.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from core.aero.controller import plan_from_outcome
from core.aero.regions.detection import (
    DetectionBudget,
    DetectorCapabilities,
    DetectorConfig,
    DetectorIdentity,
)
from core.aero.regions.detect_stage import run_detection
from core.aero.regions.detectors import BaseDetectorAdapter, DetectorRawResult
from core.aero.recognizers.inference_cache import InferenceCache
from core.aero.imaging.loader import load_image
from core.aero.regions.residual import build_residual_report
from core.aero.types import AeroConfig

FAR_BOX = ((50.0, 50.0), (90.0, 50.0), (90.0, 70.0), (50.0, 70.0))
EDGE_BOX = ((0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (0.0, 20.0))


class FakeResidualDetector(BaseDetectorAdapter):
    name = "fake_residual_det"

    def __init__(self, box=FAR_BOX, fail_on_call=None):
        super().__init__(DetectorConfig())
        self.box = box
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.init_seconds = 0.0
        self._identity = None

    @property
    def resolved_device(self):
        return "cpu"

    def capabilities(self):
        return DetectorCapabilities(
            inputs=("ndarray",), batch_support=True, max_batch_size=None,
            devices=("cpu",), raw_access="engine-filtered", engine_filtering=True,
            score_available=True)

    def initialize(self):
        if self._identity is None:
            self._identity = DetectorIdentity(detector=self.name, model_name="fake",
                                              framework="fake")
        return self._identity

    def run_batch(self, inputs):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            from core.aero.regions.detectors import DetectorInferenceError
            raise DetectorInferenceError("fake_oom", "giả lập")
        return [DetectorRawResult(key=i.key, polygons=(self.box,), scores=(0.9,),
                                  input_size=(int(i.array.shape[1]),
                                              int(i.array.shape[0])), seconds=0.001)
                for i in inputs]

    def close(self):
        pass


class ResidualTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.img_path = Path(self.tmp.name) / "syn.png"
        Image.new("RGB", (240, 320), "white").save(self.img_path)

    def plan_for(self, config):
        outcome = load_image(str(self.img_path), config)
        return plan_from_outcome(outcome, config).plan

    def run_with(self, config, adapter, budget=None, cache=None, batch=1):
        return run_detection(str(self.img_path), config=config,
                             detector_config=DetectorConfig(), budget=budget,
                             cache=cache or InferenceCache(), adapter=adapter,
                             inference_batch_size=batch)


class BoundaryCandidateTests(ResidualTestBase):
    def test_no_boundary_when_box_interior(self):
        config = AeroConfig(tile_size=160, tile_overlap=32, context_enabled=False)
        res = self.run_with(config, FakeResidualDetector(box=FAR_BOX))
        rep = build_residual_report(res, self.plan_for(config))
        self.assertEqual(rep.boundary_candidates, ())
        self.assertEqual(rep.escalation_requests, ())     # defer, không thực thi

    def test_edge_touching_box_flagged(self):
        config = AeroConfig(tile_size=160, tile_overlap=32, context_enabled=False)
        res = self.run_with(config, FakeResidualDetector(box=EDGE_BOX))
        rep = build_residual_report(res, self.plan_for(config))
        # tile gốc (0,0) nhận box chạm trái+trên; các tile khác box cũng chạm trái/trên
        # của input tile mình ⇒ mọi tile đều có edge left/top
        self.assertTrue(len(rep.boundary_candidates) >= 1)
        edges = {e for b in rep.boundary_candidates for e in b["edges"]}
        self.assertIn("left", edges)
        self.assertIn("top", edges)
        self.assertTrue(all("right" not in b["edges"] and "bottom" not in b["edges"]
                            for b in rep.boundary_candidates))


class UnprocessedRegionTests(ResidualTestBase):
    def test_budget_regions(self):
        config = AeroConfig(tile_size=160, tile_overlap=32, context_enabled=False)
        res = self.run_with(config, FakeResidualDetector(),
                            budget=DetectionBudget(max_tiles_per_image=2))
        rep = build_residual_report(res, self.plan_for(config))
        self.assertEqual(len(rep.unprocessed_regions), 4)
        self.assertTrue(all(r["reason"] == "budget_or_stopped"
                            for r in rep.unprocessed_regions))
        self.assertTrue(all(len(r["normalized_box"]) == 4 for r in rep.unprocessed_regions))

    def test_engine_failed_regions(self):
        config = AeroConfig(tile_size=160, tile_overlap=32, context_enabled=False)
        # batch=6 ⇒ 1 call duy nhất fail ⇒ toàn bộ 6 tile engine_failed
        res = self.run_with(config, FakeResidualDetector(fail_on_call=1), batch=6)
        rep = build_residual_report(res, self.plan_for(config))
        self.assertEqual(len(rep.unprocessed_regions), 6)
        self.assertTrue(all(r["reason"] == "engine_failed" for r in rep.unprocessed_regions))


class CtxNativeDiffTests(ResidualTestBase):
    def test_diff_structure(self):
        config = AeroConfig(tile_size=160, tile_overlap=32, context_enabled=True,
                            context_max_side=120)
        res = self.run_with(config, FakeResidualDetector())
        rep = build_residual_report(res, self.plan_for(config))
        diff = rep.ctx_native_diff
        self.assertIn("method", diff)
        self.assertIn("bbox_iou_proxy", diff["method"])
        # ctx: 1 tile phủ toàn ảnh; fake trả 1 candidate/tile ⇒ ctx_candidates == 1
        self.assertEqual(diff["ctx_candidates"], 1)
        self.assertEqual(diff["native_candidates"], 6)
        self.assertIsInstance(diff["ctx_only_regions"], list)

    def test_score_proxy_per_scale(self):
        config = AeroConfig(tile_size=160, tile_overlap=32, context_enabled=True,
                            context_max_side=120)
        res = self.run_with(config, FakeResidualDetector())
        rep = build_residual_report(res, self.plan_for(config))
        proxy = rep.score_quality_proxy
        self.assertIn("ctx", proxy)
        self.assertIn("native", proxy)
        self.assertEqual(proxy["ctx"]["n"], 1)
        self.assertEqual(proxy["native"]["n"], 6)
        json.loads(json.dumps(rep.to_dict()))


if __name__ == "__main__":
    unittest.main()