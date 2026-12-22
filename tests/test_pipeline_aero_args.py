"""Regression test: args subprocess OCR của process_batch (C47 — paddle đã gỡ).

Bug 22/12/2026: khi gỡ nhánh paddle trong process_batch, dòng định nghĩa
`bundled = os.environ.get("SILVER_BUNDLED_RUNTIME") == "1"` bị xóa theo nhưng
chỗ dùng `if options.aero and not bundled:` còn lại ⇒ NameError khi chạy thật
(lô 17/4550 của batch full). Test này chạy process_batch thật với run_command
giả để không lặp lại.
"""
import io
import json
import os
import types
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from core.processing import pipeline


def _options(**over):
    base = dict(
        vlm=False, vlm_limit=30, aero=True,
        llm_diacritic=False, llm_model="", llm_limit=0,
        proposed_labels=False, agents=None,
        font_agents=False, file_describe=False,
        semantic_review=False, similar_files=False,
        tesseract_languages="vie+eng",
    )
    base.update(over)
    return types.SimpleNamespace(**base)


class ProcessBatchAeroArgsTests(unittest.TestCase):
    def _run(self, env=None, group="pdf"):
        """Chạy process_batch một lô; trả về (argv, SILVER_AERO_ENABLED, bundled_env)."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "batch-1"
            filled = directory / "silver_filled.jsonl"
            calls = []

            def fake_run_command(argv, log, cwd=None):
                calls.append(argv)
                if "--image-captions" in argv:
                    Path(argv[argv.index("--output") + 1]).write_text("", encoding="utf8")
                    return
                directory.mkdir(parents=True, exist_ok=True)
                filled.write_text("", encoding="utf-8")
                (directory / "text_correction_usage.json").write_text(
                    json.dumps({"calls": 0}), encoding="utf-8")

            batch = {"batch_id": "b1", "processing_group": group,
                     "project": "p", "record_count": 1}
            observed = {}
            with mock.patch.object(pipeline, "run_command", fake_run_command), \
                 mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SILVER_AERO_ENABLED", None)
                os.environ.pop("SILVER_BUNDLED_RUNTIME", None)
                if env:
                    os.environ.update(env)
                pipeline.process_batch(
                    _options(), root / "raw", None, Path("C:/tesseract.exe"),
                    batch, root / "template.json", directory, 1, 1,
                    io.StringIO(), 30, pause_file=root / "pause")
                observed["aero_env"] = os.environ.get("SILVER_AERO_ENABLED")
            return calls[0], observed["aero_env"]

    def test_image_batch_uses_caption_even_with_aero(self):
        argv, aero_env = self._run(group="anh-ocr")
        self.assertIn("--image-captions", argv)
        self.assertNotIn("--ocr", argv)
        self.assertIsNone(aero_env)

    def test_aero_on_sets_env_and_legacy_is_tesseract_only(self):
        argv, aero_env = self._run()
        self.assertEqual(aero_env, "1")
        self.assertIn("tesseract", argv)
        self.assertNotIn("paddle", argv)
        self.assertNotIn("--ocr-device", argv)

    def test_aero_off_does_not_set_env(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "batch-1"
            filled = directory / "silver_filled.jsonl"

            def fake_run_command(argv, log, cwd=None):
                directory.mkdir(parents=True, exist_ok=True)
                filled.write_text("", encoding="utf-8")
                (directory / "text_correction_usage.json").write_text(
                    json.dumps({"calls": 0}), encoding="utf-8")

            batch = {"batch_id": "b1", "processing_group": "pdf",
                     "project": "p", "record_count": 1}
            with mock.patch.object(pipeline, "run_command", fake_run_command), \
                 mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SILVER_AERO_ENABLED", None)
                pipeline.process_batch(
                    _options(aero=False), root / "raw", None,
                    Path("C:/tesseract.exe"), batch, root / "template.json",
                    directory, 1, 1, io.StringIO(), 30, pause_file=root / "pause")
                self.assertIsNone(os.environ.get("SILVER_AERO_ENABLED"))

    def test_bundled_runtime_never_enables_aero(self):
        # Quyết định B9: runtime bundled không bao giờ dùng AERO V2.
        _, aero_env = self._run(env={"SILVER_BUNDLED_RUNTIME": "1"})
        self.assertIsNone(aero_env)


if __name__ == "__main__":
    unittest.main()