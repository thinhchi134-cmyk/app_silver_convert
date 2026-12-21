"""Tests Phase 07 — rec adapter contract: input validation, registry, lifecycle."""
import unittest

import numpy as np

from core.aero.recognizers.rec_adapters import (
    BaseRecAdapter,
    RecAdapterError,
    RecInitError,
    RecInput,
    RecRawResult,
    UnsupportedRecInputError,
    available_recognizers,
    create_recognizer,
    register_recognizer,
)
from core.aero.recognizers.recognition import RecModelCard


class RecInputContractTests(unittest.TestCase):

    def test_accepts_uint8_rgb(self):
        item = RecInput(key="k", array=np.zeros((4, 8, 3), np.uint8))
        self.assertEqual(item.key, "k")

    def test_rejects_non_ndarray(self):
        from PIL import Image
        with self.assertRaises(UnsupportedRecInputError):
            RecInput(key="k", array=Image.new("RGB", (4, 4)))

    def test_rejects_wrong_dtype(self):
        with self.assertRaises(UnsupportedRecInputError):
            RecInput(key="k", array=np.zeros((4, 4, 3), np.float32))

    def test_rejects_wrong_shape(self):
        with self.assertRaises(UnsupportedRecInputError):
            RecInput(key="k", array=np.zeros((4, 4), np.uint8))
        with self.assertRaises(UnsupportedRecInputError):
            RecInput(key="k", array=np.zeros((4, 4, 4), np.uint8))


class _FakeConfig:
    def config_hash(self):
        return "fakecfg"

    def to_dict(self):
        return {"fake": True}


@register_recognizer
class _StubRec(BaseRecAdapter):
    name = "stub_rec_test"

    def available(self):
        return {"available": True, "reason": None}

    def initialize(self):
        if self._card is None:
            self._card = RecModelCard(engine=self.name, model_name="stub",
                                      framework="test", checkpoint_sha256="x")
        return self._card

    def run_batch(self, inputs):
        return [RecRawResult(key=i.key, text="t", confidence=0.5,
                             input_size=(i.array.shape[1], i.array.shape[0]),
                             seconds=0.0) for i in inputs]

    def close(self):
        pass


class RegistryTests(unittest.TestCase):

    def test_registered_stub_available(self):
        self.assertIn("stub_rec_test", available_recognizers())

    def test_duplicate_name_rejected(self):
        class Dup(_StubRec):
            pass
        with self.assertRaises(ValueError):
            register_recognizer(Dup)

    def test_non_adapter_rejected(self):
        with self.assertRaises(TypeError):
            register_recognizer(dict)

    def test_lazy_builtin_creation(self):
        adapter = create_recognizer("paddle_rec")
        self.assertEqual(adapter.name, "paddle_rec")
        adapter2 = create_recognizer("tesseract_rec")
        self.assertEqual(adapter2.name, "tesseract_rec")

    def test_unknown_name_points_to_plugin(self):
        from unittest.mock import patch
        from core.aero.recognizers import rec_adapters
        # Simulate a process before the optional plug-in was imported.
        with patch.dict(rec_adapters._ADAPTER_REGISTRY, clear=True):
            with self.assertRaises(RecInitError) as ctx:
                create_recognizer("vietocr_rec")
        self.assertEqual(ctx.exception.code, "unknown_recognizer")
        self.assertIn("vietocr", ctx.exception.message + str(ctx.exception.detail))


class LifecycleTests(unittest.TestCase):

    def test_recognize_before_initialize_raises(self):
        adapter = _StubRec()
        with self.assertRaises(RecInitError):
            adapter.recognize(RecInput(key="k", array=np.zeros((2, 2, 3), np.uint8)))

    def test_empty_batch_returns_empty(self):
        adapter = _StubRec(_FakeConfig())
        adapter.initialize()
        self.assertEqual(adapter.recognize_batch([]), [])

    def test_card_property_before_init(self):
        adapter = _StubRec()
        with self.assertRaises(RecInitError):
            _ = adapter.card

    def test_error_hierarchy(self):
        self.assertTrue(issubclass(RecInitError, RecAdapterError))
        err = RecInitError("code_x", "msg", {"a": 1})
        self.assertEqual(err.to_dict()["code"], "code_x")


if __name__ == "__main__":
    unittest.main()
