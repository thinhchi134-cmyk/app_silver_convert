"""Test adapter detector VLM grounding (det_vlm_ground) — fake Ollama, không gọi server."""
import json
import unittest
from unittest import mock

import numpy as np

from core.aero.regions.det_vlm_ground import VlmGroundDetAdapter
from core.aero.regions.detection import RAW_ACCESS_VLM_GROUND, DetectorConfig
from core.aero.regions.detectors import (
    DetectorError,
    DetectorInferenceError,
    DetectorInitError,
    DetectorInput,
)


def _array(h=100, w=200):
    return np.zeros((h, w, 3), dtype=np.uint8)


class _FakeClient:
    def __init__(self, response=None, check_error=None, request_error=None):
        self.model = "qwen3.5:4b"
        self._response = response
        self._check_error = check_error
        self._request_error = request_error
        self.payloads = []
        self.unloaded = False

    def check(self, *, vision=True):
        if self._check_error:
            raise self._check_error
        return "digest", False

    def request(self, path, payload=None, timeout=10):
        self.payloads.append((path, payload))
        if path == "/api/version":
            return {"version": "0.40.23"}
        if self._request_error:
            raise self._request_error
        return self._response

    def unload(self):
        self.unloaded = True


def _chat(lines):
    return {"message": {"content": json.dumps({"lines": lines})}}


class VlmGroundAdapterTests(unittest.TestCase):
    def _adapter(self, client):
        adapter = VlmGroundDetAdapter(DetectorConfig())
        patcher = mock.patch("core.aero.regions.det_vlm_ground.OllamaClient",
                             return_value=client)
        patcher.start()
        self.addCleanup(patcher.stop)
        return adapter

    def test_boxes_normalized_to_input_space_and_padded(self):
        client = _FakeClient(_chat([
            {"text": "RAY NHÔM TRÊN", "box": [500, 100, 600, 140]},
        ]))
        adapter = self._adapter(client)
        adapter.initialize()
        result = adapter.detect_batch([DetectorInput(key="t0", array=_array())])[0]
        self.assertEqual(len(result.polygons), 1)
        (x1, y1), (x2, y2), (x3, y3), (x4, y4) = result.polygons[0]
        # box gốc 0-1000 trên ảnh 200x100 => (100,10)-(120,14); pad >= 6px dọc, >=4px ngang
        self.assertLessEqual(x1, 96.0)
        self.assertGreaterEqual(x2, 120.0)
        self.assertLessEqual(y1, 4.0)
        self.assertGreaterEqual(y3, 14.0 + 6.0 - 0.001)
        self.assertEqual(result.scores, (None,))  # grounding không có score
        self.assertEqual(result.input_size, (200, 100))
        self.assertEqual(result.key, "t0")

    def test_think_false_and_schema_in_payload(self):
        client = _FakeClient(_chat([]))
        adapter = self._adapter(client)
        adapter.initialize()
        adapter.detect_batch([DetectorInput(key="t0", array=_array())])
        payload = client.payloads[-1][1]
        self.assertFalse(payload["think"])
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertIn("lines", payload["format"]["properties"])

    def test_degenerate_and_bad_boxes_skipped_with_warning(self):
        client = _FakeClient(_chat([
            {"text": "ok", "box": [10, 10, 20, 20]},
            {"text": "bad", "box": [10, 10]},
            {"text": "tiny", "box": [0, 0, 1, 1]},
        ]))
        adapter = self._adapter(client)
        adapter.initialize()
        result = adapter.detect_batch([DetectorInput(key="t0", array=_array())])[0]
        self.assertEqual(len(result.polygons), 1)
        self.assertTrue(result.warnings)

    def test_invalid_schema_raises_structured(self):
        client = _FakeClient({"message": {"content": "không phải JSON"}})
        adapter = self._adapter(client)
        adapter.initialize()
        with self.assertRaises(DetectorInferenceError) as ctx:
            adapter.detect_batch([DetectorInput(key="t0", array=_array())])
        self.assertEqual(ctx.exception.code, "invalid_schema")

    def test_ollama_request_failure_structured(self):
        client = _FakeClient(request_error=OSError("connection refused"))
        adapter = self._adapter(client)
        adapter.initialize()
        with self.assertRaises(DetectorInferenceError) as ctx:
            adapter.detect_batch([DetectorInput(key="t0", array=_array())])
        self.assertEqual(ctx.exception.code, "ollama_request_failed")

    def test_init_failure_when_ollama_missing(self):
        client = _FakeClient(check_error=OSError("no server"))
        adapter = self._adapter(client)
        with self.assertRaises(DetectorInitError) as ctx:
            adapter.initialize()
        self.assertEqual(ctx.exception.code, "ollama_unavailable")

    def test_capabilities_honest(self):
        adapter = VlmGroundDetAdapter(DetectorConfig())
        caps = adapter.capabilities()
        self.assertFalse(caps.score_available)
        self.assertEqual(caps.raw_access, RAW_ACCESS_VLM_GROUND)
        self.assertEqual(caps.coordinate_space, "input-image")
        self.assertTrue(any("pad" in note for note in caps.notes))

    def test_close_unloads(self):
        client = _FakeClient(_chat([]))
        adapter = self._adapter(client)
        adapter.initialize()
        adapter.close()
        self.assertTrue(client.unloaded)
        with self.assertRaises(DetectorError):
            adapter.detect_batch([DetectorInput(key="t0", array=_array())])


if __name__ == "__main__":
    unittest.main()