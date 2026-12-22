"""Test resolve device của VietOCR plug-in (mặc định cpu / env / auto probe).

Bối cảnh 22/12/2026: .venv-gpu chuyển sang torch CUDA build; A/B đo thật
(vietocr_gpu_ab.py, crop baogia, RTX A1000): GPU 70.2ms/crop CHẬM HƠN CPU
48.9ms/crop với vgg_seq2seq predict từng crop đơn lẻ ⇒ mặc định giữ "cpu";
env SILVER_VIETOCR_DEVICE ("cpu"/"gpu"/"auto") hoặc config.device="auto"
để opt-in GPU/probe torch.cuda. "gpu"/"cuda" tường minh đi thẳng vào
vietocr — thiếu CUDA ⇒ RecInitError tường minh, không fallback im lặng.
"""
import os
import sys
import types
import unittest
from unittest import mock

from tools.aero_rec_vietocr import DEVICE_ENV, VietOcrRecConfig


def _fake_torch(cuda_available: bool):
    mod = types.ModuleType("torch")
    mod.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
    return mod


class ResolveDeviceTests(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        os.environ.pop(DEVICE_ENV, None)
        self.addCleanup(patcher.stop)

    def _resolve(self, config, torch_mod):
        modules = {"torch": torch_mod} if torch_mod is not None else {"torch": None}
        with mock.patch.dict(sys.modules, modules):
            return config.resolve_device()

    def test_default_is_cpu_even_with_cuda_torch(self):
        # A/B 22/12/2026: GPU chậm hơn CPU với predict đơn lẻ ⇒ mặc định cpu.
        self.assertEqual(self._resolve(VietOcrRecConfig(), _fake_torch(True)), "cpu")

    def test_auto_probes_cuda_available(self):
        cfg = VietOcrRecConfig(device="auto")
        self.assertEqual(self._resolve(cfg, _fake_torch(True)), "cuda")

    def test_auto_probes_cuda_missing_falls_back_cpu(self):
        cfg = VietOcrRecConfig(device="auto")
        self.assertEqual(self._resolve(cfg, _fake_torch(False)), "cpu")

    def test_auto_torch_broken_falls_back_cpu(self):
        # sys.modules["torch"] = None ⇒ import torch raise ImportError
        cfg = VietOcrRecConfig(device="auto")
        self.assertEqual(self._resolve(cfg, None), "cpu")

    def test_explicit_device_wins_over_env_and_torch(self):
        cfg = VietOcrRecConfig(device="cpu")
        os.environ[DEVICE_ENV] = "gpu"
        self.assertEqual(self._resolve(cfg, _fake_torch(True)), "cpu")

    def test_gpu_normalizes_to_cuda(self):
        self.assertEqual(self._resolve(VietOcrRecConfig(device="gpu"),
                                       _fake_torch(False)), "cuda")

    def test_cuda_index_passthrough(self):
        self.assertEqual(self._resolve(VietOcrRecConfig(device="CUDA:1"),
                                       None), "cuda:1")

    def test_env_cpu_used_when_config_default(self):
        os.environ[DEVICE_ENV] = "cpu"
        self.assertEqual(self._resolve(VietOcrRecConfig(), _fake_torch(True)), "cpu")

    def test_env_gpu_normalizes_without_probe(self):
        os.environ[DEVICE_ENV] = "GPU"
        self.assertEqual(self._resolve(VietOcrRecConfig(), _fake_torch(False)), "cuda")

    def test_to_dict_default_reports_cpu(self):
        self.assertEqual(VietOcrRecConfig().to_dict()["device"], "cpu")

    def test_config_hash_changes_with_device(self):
        default = VietOcrRecConfig(weights="w.pth").config_hash()
        gpu = VietOcrRecConfig(weights="w.pth", device="gpu").config_hash()
        self.assertNotEqual(default, gpu)


if __name__ == "__main__":
    unittest.main()