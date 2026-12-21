"""Unit tests Phase 03 — detect stage với FakeDetector (Task 5/7, spec §12).

Bất biến kiểm chứng (spec Phase 03 §12):
- engine chỉ được gọi khi thật sự cần (cache/dedup) — "không phải detector nào
  cũng chạy trên mọi ảnh";
- hard budget không bị vượt (số engine call ≤ ngân sách);
- lỗi adapter ⇒ event có cấu trúc, KHÔNG exception thoát khỏi pipeline;
- geometry candidate nằm trong biên ảnh source;
- reuse kết quả vẫn ghi from_cache/cache_hits tường minh.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from core.aero.regions.detection import (
    STATUS_ACCEPTED,
    DetectionBudget,
    DetectorCapabilities,
    DetectorConfig,
    DetectorIdentity,
)
from core.aero.regions.detectors import (
    BaseDetectorAdapter,
    DetectorInferenceError,
    DetectorInput,
    DetectorRawResult,
)
from core.aero.regions.detect_stage import run_detection
from core.aero.recognizers.inference_cache import InferenceCache
from core.aero.types import AeroConfig

QUAD = ((5.0, 5.0), (40.0, 5.0), (40.0, 25.0), (5.0, 25.0))


class FakeDetectorAdapter(BaseDetectorAdapter):
    """Mock deterministic: mỗi input → 1 polygon cố định, score 0.9."""

    name = "fake_stage_det"

    def __init__(self, fail_on_call=None):
        super().__init__(DetectorConfig())
        self.calls = 0
        self.inputs_seen = []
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
        self.inputs_seen.append([i.key for i in inputs])
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise DetectorInferenceError("fake_oom", "hết VRAM (giả lập)")
        return [DetectorRawResult(key=i.key, polygons=(QUAD,), scores=(0.9,),
                                  input_size=(int(i.array.shape[1]),
                                              int(i.array.shape[0])),
                                  seconds=0.001) for i in inputs]

    def close(self):
        pass


class StageTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.img_path = Path(self.tmp.name) / "syn.png"
        img = Image.new("RGB", (240, 320), "white")
        img.save(self.img_path)
        self.config = AeroConfig(tile_size=160, tile_overlap=32, context_enabled=False)

    def run_stage(self, adapter=None, cache=None, budget=None, batch=1, **kw):
        return run_detection(str(self.img_path), config=self.config,
                             detector_config=DetectorConfig(), budget=budget,
                             cache=cache, adapter=adapter,
                             inference_batch_size=batch, **kw)


class StageSuccessTests(StageTestBase):
    def test_full_run_success(self):
        ad = FakeDetectorAdapter()
        res = self.run_stage(adapter=ad)
        self.assertEqual(res.state, "success")
        r = res.report
        # 240x320, tile 160 stride 128 ⇒ x:[0,80], y:[0,128] ⇒ 2x3 = 6 tile
        self.assertEqual(r.planned_tiles, 6)
        self.assertEqual(r.processed_tiles, 6)
        self.assertEqual(r.unprocessed_tiles, ())
        self.assertEqual(r.accepted_candidates, 6)
        self.assertEqual(r.rejected_candidates, 0)
        self.assertEqual(r.score_stats["n"], 6)
        self.assertEqual(r.budget_status, "not_limited")
        self.assertEqual(ad.calls, 6)          # mỗi tile 1 engine call (batch=1)

    def test_geometry_within_source_bounds(self):
        res = self.run_stage(adapter=FakeDetectorAdapter())
        for c in res.candidates:
            self.assertEqual(c.status, STATUS_ACCEPTED)
            b = c.source_bbox
            self.assertIsNotNone(b)
            self.assertGreaterEqual(b[0], -1.0)
            self.assertGreaterEqual(b[1], -1.0)
            self.assertLessEqual(b[2], 241.0)
            self.assertLessEqual(b[3], 321.0)
        self.assertTrue(all(c.score_semantics is None for c in res.candidates))

    def test_score_semantics_and_evidence_passthrough(self):
        res = self.run_stage(adapter=FakeDetectorAdapter(),
                             score_semantics="db_score_test")
        self.assertTrue(all(c.score_semantics == "db_score_test" for c in res.candidates))
        self.assertTrue(all(c.evidence_refs for c in res.candidates))
        self.assertEqual(res.candidates[0].evidence_refs[0]["kind"], "image_sha")

    def test_batch_grouping(self):
        ad = FakeDetectorAdapter()
        res = self.run_stage(adapter=ad, batch=2)
        self.assertEqual(ad.calls, 3)                       # 6 tile / batch 2
        self.assertTrue(all(len(call) == 2 for call in ad.inputs_seen))
        self.assertEqual(len(res.batches), 3)

    def test_result_json_serializable(self):
        res = self.run_stage(adapter=FakeDetectorAdapter())
        json.loads(res.to_json())


class StageCacheTests(StageTestBase):
    def test_second_run_uses_cache_no_engine_calls(self):
        ad = FakeDetectorAdapter()
        cache = InferenceCache(max_entries=16)
        res1 = self.run_stage(adapter=ad, cache=cache)
        calls_after_first = ad.calls
        res2 = self.run_stage(adapter=ad, cache=cache)
        # engine KHÔNG được gọi thêm cho run 2 (toàn cache hit)
        self.assertEqual(ad.calls, calls_after_first)
        self.assertEqual(len(res2.candidates), len(res1.candidates))
        self.assertGreater(cache.hits, 0)
        # reuse vẫn tường minh: batch ghi cache_hits
        self.assertTrue(all(b.cache_hits > 0 for b in res2.batches))

    def test_cache_distinguishes_config(self):
        ad = FakeDetectorAdapter()
        cache = InferenceCache(max_entries=16)
        self.run_stage(adapter=ad, cache=cache)
        calls = ad.calls
        # detector_config khác ⇒ config_hash khác ⇒ không reuse (engine gọi lại)
        ad.config = DetectorConfig(thresh=0.1)
        run_detection(str(self.img_path), config=self.config,
                      detector_config=DetectorConfig(thresh=0.1),
                      cache=cache, adapter=ad, inference_batch_size=1)
        self.assertGreater(ad.calls, calls)


class StageBudgetTests(StageTestBase):
    def test_hard_budget_tiles_truncates(self):
        ad = FakeDetectorAdapter()
        res = self.run_stage(adapter=ad, cache=InferenceCache(),
                             budget=DetectionBudget(max_tiles_per_image=2))
        r = res.report
        self.assertEqual(res.state, "partial")
        self.assertEqual(r.processed_tiles, 2)
        self.assertEqual(len(r.unprocessed_tiles), 4)
        self.assertEqual(r.budget_status, "exhausted")
        self.assertEqual(r.limiting_budgets, ("max_tiles_per_image",))
        self.assertEqual(ad.calls, 2)          # không vượt hard budget

    def test_hard_budget_calls_stops(self):
        ad = FakeDetectorAdapter()
        res = self.run_stage(adapter=ad, cache=InferenceCache(),
                             budget=DetectionBudget(max_inference_calls=1))
        r = res.report
        self.assertEqual(res.state, "partial")
        self.assertEqual(ad.calls, 1)
        self.assertEqual(r.limiting_budgets, ("max_inference_calls",))
        self.assertEqual(r.processed_tiles, 1)
        self.assertEqual(len(r.unprocessed_tiles), 5)

    def test_advisory_time_budget_records_only(self):
        ad = FakeDetectorAdapter()
        res = self.run_stage(adapter=ad, cache=InferenceCache(),
                             budget=DetectionBudget(inference_time_budget_seconds=0.0))
        self.assertEqual(res.state, "success")          # không cắt coverage
        self.assertEqual(res.report.limiting_budgets, ("inference_time_budget_seconds",))
        self.assertEqual(res.report.budget_status, "within")


class StageErrorTests(StageTestBase):
    def test_all_batches_fail_is_failed_no_exception(self):
        ad = FakeDetectorAdapter(fail_on_call=1)
        res = self.run_stage(adapter=ad, cache=InferenceCache(), batch=6)
        self.assertEqual(res.state, "failed")
        self.assertEqual(res.report.processed_tiles, 0)
        codes = [e.code for e in res.events]
        self.assertTrue(any(c.startswith("inference_failed:") for c in codes))
        self.assertEqual(len(res.report.unprocessed_tiles), 6)

    def test_one_batch_fails_is_partial_and_continues(self):
        ad = FakeDetectorAdapter(fail_on_call=2)
        res = self.run_stage(adapter=ad, cache=InferenceCache(), batch=1)
        self.assertEqual(res.state, "partial")
        self.assertEqual(res.report.processed_tiles, 5)   # 6 tile, 1 batch lỗi
        self.assertEqual(len(res.report.unprocessed_tiles), 1)
        self.assertTrue(any("inference_failed" in r for r in res.report.partial_reasons))
        self.assertEqual(ad.calls, 6)                    # tiếp tục sau lỗi

    def test_load_failure_is_failed(self):
        bad = Path(self.tmp.name) / "garbage.png"
        bad.write_bytes(b"khong phai anh")
        res = run_detection(str(bad), config=self.config,
                            detector_config=DetectorConfig(),
                            adapter=FakeDetectorAdapter())
        self.assertEqual(res.state, "failed")
        self.assertTrue(any(e.code == "load_failed" for e in res.events))


if __name__ == "__main__":
    unittest.main()
