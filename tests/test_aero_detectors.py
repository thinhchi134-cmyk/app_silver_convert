"""Unit tests Phase 03 — adapter interface (Task 3) + InferenceCache (Task 6).
Mock thuần (FakeDetector), không paddle.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import unittest

import numpy as np
from PIL import Image

from core.aero.regions.detection import (
    RAW_ACCESS_ENGINE_FILTERED,
    DetectorCapabilities,
    DetectorIdentity,
)
from core.aero.regions.detectors import (
    BaseDetectorAdapter,
    DetectorError,
    DetectorInferenceError,
    DetectorInitError,
    DetectorInput,
    DetectorRawResult,
    UnsupportedInputError,
    available_detectors,
    create_detector,
    register_detector,
)
from core.aero.recognizers.inference_cache import InferenceCache, RawDetections


def gray(w=64, h=48, value=200):
    return np.full((h, w, 3), value, np.uint8)


class FakeDetectorAdapter(BaseDetectorAdapter):
    """Adapter mock deterministic — đếm số lần load/inference."""

    name = "fake_det_test"

    def __init__(self, config=None, fail_on_call=None, box=None):
        super().__init__(config)
        self.load_count = 0
        self.calls = 0
        self.inputs_seen = []
        self.fail_on_call = fail_on_call     # lần gọi (1-based) sẽ fail
        self.box = box or ((5.0, 5.0), (40.0, 5.0), (40.0, 25.0), (5.0, 25.0))
        self.init_seconds = 0.0
        self.closed = 0

    @property
    def resolved_device(self):
        return "cpu"

    def capabilities(self):
        return DetectorCapabilities(
            inputs=("ndarray",), batch_support=True, max_batch_size=None,
            devices=("cpu",), raw_access=RAW_ACCESS_ENGINE_FILTERED,
            engine_filtering=True, score_available=True)

    def initialize(self):
        if self._identity is None:
            self.load_count += 1
            self._identity = DetectorIdentity(detector=self.name, model_name="fake",
                                              framework="fake", framework_version="0")
        return self._identity

    def run_batch(self, inputs):
        self.calls += 1
        self.inputs_seen.append([i.key for i in inputs])
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise DetectorInferenceError("fake_oom", "hết VRAM (giả lập)")
        out = []
        for item in inputs:
            h, w = int(item.array.shape[0]), int(item.array.shape[1])
            out.append(DetectorRawResult(key=item.key, polygons=(self.box,),
                                         scores=(0.9,), input_size=(w, h), seconds=0.001))
        return out

    def close(self):
        self.closed += 1


class DetectorInputContractTests(unittest.TestCase):
    def test_accepts_uint8_rgb(self):
        item = DetectorInput(key="k", array=gray())
        self.assertEqual(item.key, "k")

    def test_rejects_pil(self):
        # paddlex ignore PIL silent ⇒ adapter contract refuse ngay từ đầu
        with self.assertRaises(UnsupportedInputError) as ctx:
            DetectorInput(key="k", array=Image.new("RGB", (10, 10)))
        self.assertEqual(ctx.exception.code, "unsupported_input")

    def test_rejects_wrong_dtype(self):
        with self.assertRaises(UnsupportedInputError):
            DetectorInput(key="k", array=np.zeros((4, 4, 3), np.float32))

    def test_rejects_wrong_shape(self):
        with self.assertRaises(UnsupportedInputError):
            DetectorInput(key="k", array=np.zeros((4, 4), np.uint8))
        with self.assertRaises(UnsupportedInputError):
            DetectorInput(key="k", array=np.zeros((4, 4, 4), np.uint8))


class RegistryTests(unittest.TestCase):
    def test_unknown_detector(self):
        with self.assertRaises(DetectorInitError) as ctx:
            create_detector("khong_ton_tai")
        self.assertEqual(ctx.exception.code, "unknown_detector")

    def test_register_rejects_non_adapter_and_empty_name(self):
        with self.assertRaises(TypeError):
            register_detector(object)

        class NoName(BaseDetectorAdapter):
            name = ""
            def capabilities(self): ...
            def initialize(self): ...
            def detect_batch(self, inputs): ...
            def close(self): ...

        with self.assertRaises(ValueError):
            register_detector(NoName)

    def test_paddle_adapter_registered(self):
        import core.aero.regions.det_paddle_ppocr  # noqa: F401 — đăng ký vào registry
        self.assertIn("paddle_ppocr_det", available_detectors())

    def test_duplicate_name_conflict(self):
        register_detector(FakeDetectorAdapter)     # chiếm tên "fake_det_test"
        class Dup(BaseDetectorAdapter):
            name = "fake_det_test"
            def capabilities(self): ...
            def initialize(self): ...
            def run_batch(self, inputs): ...
            def close(self): ...
        with self.assertRaises(ValueError):
            register_detector(Dup)


class FakeAdapterBehaviorTests(unittest.TestCase):
    def test_init_idempotent_and_identity_guard(self):
        ad = FakeDetectorAdapter()
        with self.assertRaises(DetectorInitError):
            _ = ad.identity            # chưa init ⇒ lỗi có cấu trúc
        i1 = ad.initialize()
        i2 = ad.initialize()
        self.assertEqual(ad.load_count, 1)   # không load lại model
        self.assertEqual(i1, i2)
        self.assertTrue(ad.is_initialized)

    def test_detect_preserves_order_and_keys(self):
        ad = FakeDetectorAdapter()
        ad.initialize()
        inputs = [DetectorInput(key=f"t{i}", array=gray()) for i in range(3)]
        results = ad.detect_batch(inputs)
        self.assertEqual([r.key for r in results], ["t0", "t1", "t2"])
        self.assertEqual(results[0].input_size, (64, 48))

    def test_single_detect_convenience(self):
        ad = FakeDetectorAdapter()
        ad.initialize()
        r = ad.detect(DetectorInput(key="one", array=gray()))
        self.assertEqual(r.key, "one")

    def test_context_manager_closes(self):
        with FakeDetectorAdapter() as ad:
            self.assertTrue(ad.is_initialized)
        self.assertEqual(ad.closed, 1)

    def test_detect_batch_requires_init(self):
        ad = FakeDetectorAdapter()
        with self.assertRaises(DetectorInitError):
            ad.detect_batch([DetectorInput(key="k", array=gray())])


class InferenceCacheTests(unittest.TestCase):
    def _raw(self, v=0.5):
        return RawDetections(polygons=(QUAD := ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),),
                             scores=(v,), input_size=(10, 10), seconds=0.0)

    def test_hit_miss_stats(self):
        cache = InferenceCache(max_entries=4)
        self.assertIsNone(cache.get("k1"))          # miss
        cache.put("k1", self._raw())
        self.assertIsNotNone(cache.get("k1"))       # hit
        stats = cache.stats()
        self.assertEqual((stats["hits"], stats["misses"], stats["entries"]), (1, 1, 1))

    def test_lru_eviction_bounded(self):
        cache = InferenceCache(max_entries=2)
        for k in ("a", "b", "c"):
            cache.put(k, self._raw())
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertIsNone(cache.get("a"))           # evict rồi
        self.assertIsNotNone(cache.get("b"))
        self.assertIsNotNone(cache.get("c"))
        self.assertEqual(cache.stats()["evictions"], 1)

    def test_mru_touch_on_get(self):
        cache = InferenceCache(max_entries=2)
        cache.put("a", self._raw())
        cache.put("b", self._raw())
        cache.get("a")                              # a thành MRU
        cache.put("c", self._raw())                 # evict b (cũ nhất)
        self.assertIsNotNone(cache.get("a"))
        self.assertIsNone(cache.get("b"))

    def test_zero_entries_disables(self):
        cache = InferenceCache(max_entries=0)
        cache.put("k", self._raw())
        self.assertIsNone(cache.get("k"))
        self.assertEqual(cache.stats()["entries"], 0)

    def test_negative_max_rejected(self):
        with self.assertRaises(ValueError):
            InferenceCache(max_entries=-1)

    def test_clear(self):
        cache = InferenceCache(max_entries=4)
        cache.put("k", self._raw())
        cache.clear()
        self.assertEqual(cache.stats()["entries"], 0)


if __name__ == "__main__":
    unittest.main()