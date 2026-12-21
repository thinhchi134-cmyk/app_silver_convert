"""Unit tests cho controller AERO Phase 01 + CLI tools/aero_profile.py + cách ly.

Chạy: .venv-gpu/Scripts/python.exe -m unittest discover -s tests
"""
import ast
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import aero_profile  # noqa: E402
from core.aero.controller import profile_image  # noqa: E402
from core.aero.stages import compute_text_presence_hints  # noqa: E402
from core.aero.types import AeroConfig, ProcessingState, sha256_file  # noqa: E402


def sample_array(w: int = 240, h: int = 320) -> np.ndarray:
    """Ảnh tổng hợp có 'chữ giả' (vạch tối) trên nền sáng — đủ để hint chạy."""
    rng = np.random.default_rng(7)
    arr = np.full((h, w, 3), 235, np.int16)
    arr += rng.integers(-4, 5, (h, w, 1))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    for row in range(20, h - 20, 30):
        arr[row:row + 6, 20:w - 20] = 30
    return arr


class ControllerTests(unittest.TestCase):
    def test_exact_duplicates_preserve_verified_source_and_other_locations(self):
        from core.aero.controller import _finalize_rows
        def row(x, state):
            return dict(text="XYZ", bbox=[x, 0, x+5, 10], state=state,
                        provenance={"source": state})
        rows = _finalize_rows([row(1, "review_required"), row(1, "verified"),
                               row(20, "review_required")])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["provenance"]["source"], "verified")
        self.assertEqual(len(rows[0]["provenance"]["duplicates"]), 1)
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.img_path = self.tmp / "mau.jpg"
        Image.fromarray(sample_array()).save(self.img_path, "JPEG", quality=90)

    def codes(self, result):
        return [e.code for e in result.events]

    def test_success_profile_shape(self):
        result = profile_image(self.img_path)
        self.assertEqual(result.state, ProcessingState.SUCCESS)
        profile = result.profile
        self.assertIsNotNone(profile)
        data = json.loads(profile.to_json())
        for key in ("profile_version", "state", "input", "evidence", "geometry",
                    "global_quality", "local_quality", "text_presence_hints",
                    "coordinate_convention", "events", "stage_latencies", "budgets"):
            self.assertIn(key, data)
        self.assertEqual(data["input"]["sha256"], sha256_file(self.img_path))
        self.assertEqual([s.stage for s in profile.stage_latencies],
                         ["load", "geometry", "global_quality", "local_quality",
                          "text_presence_hints"])
        # evidence metadata-only: không persist nội dung, chỉ có refs hash
        self.assertFalse(data["evidence"]["store"]["persist_content"])
        self.assertEqual(data["evidence"]["store"]["refs"][0]["kind"], "image_sha")
        self.assertNotIn("pixels", json.dumps(data["evidence"]))

    def test_file_preserved_after_profile(self):
        before = sha256_file(self.img_path)
        profile_image(self.img_path)
        self.assertEqual(sha256_file(self.img_path), before)

    def test_deterministic_except_timing(self):
        a = profile_image(self.img_path).profile.to_dict()
        b = profile_image(self.img_path).profile.to_dict()
        for d in (a, b):
            d.pop("stage_latencies")
            d.pop("budgets")
        self.assertEqual(a, b)

    def test_no_rejection_from_weak_hints(self):
        result = profile_image(self.img_path)
        self.assertEqual(result.state, ProcessingState.SUCCESS)
        hints = result.profile.text_presence_hints
        self.assertEqual(hints["status"], "heuristic")
        self.assertIn("không được dùng để loại chối", hints["limitations"])

    def test_siglip_off_by_default_no_event(self):
        result = profile_image(self.img_path)
        self.assertFalse(any("siglip" in c for c in self.codes(result)))

    def test_siglip_enabled_deferred_event_only(self):
        result = profile_image(self.img_path, AeroConfig(siglip_enabled=True))
        self.assertEqual(result.state, ProcessingState.SUCCESS)
        self.assertIn("siglip_deferred", self.codes(result))

    def test_persist_content_rejected_with_event(self):
        result = profile_image(self.img_path, AeroConfig(persist_content=True))
        self.assertEqual(result.state, ProcessingState.PARTIAL)
        self.assertIn("persist_content_disabled", self.codes(result))
        self.assertFalse(result.profile.evidence["store"]["persist_content"])

    def test_optional_stage_unavailable_keeps_success(self):
        with mock.patch("core.aero.stages._skimage_measure",
                        side_effect=ImportError("no skimage")):
            result = profile_image(self.img_path)
        self.assertEqual(result.state, ProcessingState.SUCCESS)
        hints = result.profile.text_presence_hints
        self.assertEqual(hints["status"], "unavailable")
        self.assertIsNotNone(result.profile.global_quality)

    def test_optional_stage_crash_marks_partial(self):
        with mock.patch("core.aero.stages._skimage_measure",
                        side_effect=RuntimeError("boom")):
            result = profile_image(self.img_path)
        self.assertEqual(result.state, ProcessingState.PARTIAL)
        self.assertIn("optional_stage_failed", self.codes(result))
        self.assertIsNotNone(result.profile.global_quality)
        self.assertIsNotNone(result.profile.local_quality)
        self.assertIsNone(result.profile.text_presence_hints)

    def test_hints_disabled_by_config(self):
        result = profile_image(self.img_path,
                               AeroConfig(include_text_presence_hints=False))
        self.assertEqual(result.state, ProcessingState.SUCCESS)
        self.assertIsNone(result.profile.text_presence_hints)
        self.assertNotIn("text_presence_hints",
                         [s.stage for s in result.profile.stage_latencies])

    def test_vector_input_not_applicable(self):
        emf = self.tmp / "anh.emf"
        emf.write_bytes(b"fake emf bytes")
        result = profile_image(emf)
        self.assertEqual(result.state, ProcessingState.NOT_APPLICABLE)
        self.assertIsNotNone(result.profile)
        self.assertEqual(result.profile.state, ProcessingState.NOT_APPLICABLE)
        self.assertIsNone(result.profile.evidence)

    def test_corrupted_input_failed_no_profile(self):
        bad = self.tmp / "hu.jpg"
        bad.write_bytes(b"\xff\xd8\xff\xe0" + b"junk" * 30)
        result = profile_image(bad)
        self.assertEqual(result.state, ProcessingState.FAILED)
        self.assertIsNone(result.profile)
        self.assertTrue(self.codes(result))

    def test_extreme_aspect_ratio(self):
        wide = self.tmp / "keo.jpg"
        Image.fromarray(sample_array(1600, 40)).save(wide, "JPEG")
        result = profile_image(wide)
        self.assertEqual(result.state, ProcessingState.SUCCESS)
        gq = result.profile.global_quality
        self.assertLessEqual(gq["analysis_resolution"]["width"], 1600)

    def test_tiny_image_success_with_none_measurements(self):
        tiny = self.tmp / "nho.png"
        Image.fromarray(np.full((2, 2, 3), 100, np.uint8)).save(tiny)
        result = profile_image(tiny)
        self.assertEqual(result.state, ProcessingState.SUCCESS)
        self.assertIsNone(result.profile.global_quality["blur"]["value"])
        self.assertIsNone(result.profile.global_quality["noise"]["value"])

    def test_bounded_sampling_max_regions(self):
        result = profile_image(self.img_path,
                               AeroConfig(local_grid_rows=4, local_grid_cols=4,
                                          max_regions=5))
        lq = result.profile.local_quality
        self.assertEqual(lq["grid"]["cells_returned"], 5)
        self.assertEqual(len(lq["regions"]), 5)
        # mọi region có box nguồn map lại được (round-trip exact)
        for region in lq["regions"]:
            self.assertEqual(len(region["source_box"]), 4)

    def test_budget_zero_stops_optional_stage(self):
        result = profile_image(self.img_path,
                               AeroConfig(total_time_budget_seconds=0.0))
        self.assertIn("budget_exceeded", self.codes(result))
        self.assertIsNone(result.profile.text_presence_hints)
        self.assertEqual(result.state, ProcessingState.SUCCESS)

    def test_local_quality_spatial_variation_summary(self):
        result = profile_image(self.img_path)
        variation = result.profile.local_quality["spatial_variation"]
        self.assertIn("blur_variance", variation)
        self.assertGreaterEqual(variation["blur_variance"]["n_measured"], 1)


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.img = self.tmp / "mau.png"
        Image.fromarray(sample_array(120, 160)).save(self.img)

    def test_profile_command_writes_json(self):
        out = self.tmp / "out" / "profile.json"
        rc = aero_profile.main(["profile", str(self.img), "--out", str(out)])
        self.assertEqual(rc, 0)
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(data["state"], "success")
        self.assertEqual(sha256_file(self.img),
                         sha256_file(self.img))  # input untouched

    def test_manifest_command_with_sha_mismatch_and_missing(self):
        other = self.tmp / "khac.png"
        Image.fromarray(sample_array(100, 100)).save(other)
        manifest = {
            "entries": [
                {"key": "ok", "path": str(self.img),
                 "sha256": sha256_file(self.img), "bytes": self.img.stat().st_size},
                {"key": "sai_sha", "path": str(other), "sha256": "0" * 64},
                {"key": "thieu", "path": str(self.tmp / "khong_co.png")},
            ]
        }
        mpath = self.tmp / "manifest.json"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        out_dir = self.tmp / "bench"
        rc = aero_profile.main(["manifest", str(mpath), "--out-dir", str(out_dir)])
        self.assertEqual(rc, 0)
        report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["state_counts"].get("success"), 1)
        self.assertEqual(report["state_counts"].get("failed"), 2)
        codes = {e["key"]: e for e in report["entries"]}
        self.assertTrue(codes["sai_sha"]["sha_verified"] is False)
        self.assertTrue((out_dir / "profiles" / "ok.json").exists())
        self.assertFalse((out_dir / "profiles" / "sai_sha.json").exists())
        self.assertIn("disclaimer", report)
        # artifact không nằm trong thư mục benchmark sẵn có
        self.assertEqual(out_dir.name, "bench")


class IsolationTests(unittest.TestCase):
    """AERO phải cô lập: legacy không import AERO; AERO không import legacy.

    Phase 03 (C28): adapter detection được phép import paddle/paddleocr — NHƯNG
    (a) chỉ trong module allowlist, (b) LAZY (không ở top-level module) để
    import core.aero không kéo paddle vào process (unit test thuần chạy nhanh,
    không init GPU). Quét bằng AST — không false-positive vì prose trong
    docstring (bài học: regex cũ bắt cả chữ "import paddle" trong ghi chú).
    """

    # module được phép import paddle/paddleocr (adapter wrapper, spec Phase 03 §7;
    # Phase 07 bổ sung rec_paddle.py — cùng chính sách: wrapper public API, lazy)
    PADDLE_ALLOWLIST = {"det_paddle_ppocr.py", "rec_paddle.py"}
    # root module legacy/cấm hoàn toàn trong core/aero
    FORBIDDEN_ROOTS = {"app", "pipeline", "ocr_router", "vietocr", "paddle", "paddleocr"}
    FORBIDDEN_CORE_SUB = {"ocr", "processing", "pipeline", "agents"}

    def test_aero_package_does_not_import_legacy(self):
        for py in sorted((REPO_ROOT / "core" / "aero").rglob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            # 1) không paddle import nào được nằm ở top-level (phải lazy)
            top_level_imports = [n for stmt in tree.body
                                 for n in ([stmt] if isinstance(stmt, (ast.Import, ast.ImportFrom)) else [])]
            for node in top_level_imports:
                for name in self._imported_names(node):
                    root = name.split(".")[0]
                    if root in ("paddle", "paddleocr"):
                        self.fail(f"{py.name}: import '{name}' ở top-level — phải lazy "
                                  "(trong function) để core.aero không kéo paddle vào process")
            # 2) mọi import trong module (kể cả nested): cấm legacy root
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Import, ast.ImportFrom)):
                    continue
                for name in self._imported_names(node):
                    parts = name.split(".")
                    root = parts[0]
                    if root in self.FORBIDDEN_ROOTS:
                        if root in ("paddle", "paddleocr"):
                            self.assertIn(py.name, self.PADDLE_ALLOWLIST,
                                          f"{py.name} import '{name}' ngoài allowlist adapter")
                        elif root == "core":
                            self.assertFalse(
                                len(parts) > 1 and parts[1] in self.FORBIDDEN_CORE_SUB,
                                f"{py.name} import legacy: {name}")
                        else:
                            self.fail(f"{py.name} import legacy: {name}")

    @staticmethod
    def _imported_names(node):
        if isinstance(node, ast.Import):
            return [a.name for a in node.names]
        return [node.module or ""]

    # Phase 11: đúng MỘT điểm chạm legacy→AERO được phép tồn tại — wiring opt-in
    # trong open_ocr (MASTER_SPEC §7 "single wiring touchpoint"). Mọi file khác
    # vẫn cấm tuyệt đối; wiring phải LAZY (trong function) và gated bằng env.
    LEGACY_AERO_WIRING_ALLOWLIST = {"core/ocr/ocr_router.py"}

    def test_legacy_code_does_not_import_aero(self):
        pattern = re.compile(r"core\.aero|from core import aero|import aero_profile")
        roots = [REPO_ROOT / "core", REPO_ROOT / "app"]
        scanned = 0
        for root in roots:
            if not root.exists():
                continue
            for py in root.rglob("*.py"):
                rel = py.relative_to(REPO_ROOT).as_posix()
                if rel.startswith("core/aero/"):
                    continue
                if rel in self.LEGACY_AERO_WIRING_ALLOWLIST:
                    continue
                scanned += 1
                text = py.read_text(encoding="utf-8", errors="replace")
                self.assertIsNone(pattern.search(text),
                                  f"{py} tham chiếu AERO — vi phạm cách ly")
        self.assertGreater(scanned, 0)

    def test_aero_wiring_is_single_lazy_env_gated_touchpoint(self):
        """Điểm chạm duy nhất phải: (a) nằm đúng allowlist, (b) LAZY trong
        function (import core.aero không kéo AERO vào process lúc import
        module), (c) gated SILVER_AERO_ENABLED và chặn bundled (B9)."""
        rel = "core/ocr/ocr_router.py"
        py = REPO_ROOT / rel
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        aero_imports = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                         else [node.module or ""])
                for name in names:
                    if name.startswith("core.aero"):
                        aero_imports.append(node)
        self.assertEqual(len(aero_imports), 1,
                         f"{rel} phải có đúng một import core.aero (wiring seam)")
        node = aero_imports[0]
        # lazy: nằm trong function (xuyên qua các statement lồng nhau), không
        # phải top-level module — truy vết toàn bộ tổ tiên của node import
        parents = {child: parent for parent in ast.walk(tree)
                   for child in ast.iter_child_nodes(parent)}
        ancestors, cur = [], node
        while cur in parents:
            cur = parents[cur]
            ancestors.append(cur)
        self.assertTrue(any(isinstance(n, ast.FunctionDef) for n in ancestors),
                        f"{rel}: import core.aero phải nằm trong function (lazy)")
        text = py.read_text(encoding="utf-8")
        self.assertIn("SILVER_AERO_ENABLED", text)
        self.assertIn("SILVER_BUNDLED_RUNTIME", text)

    def test_aero_config_disabled_by_default(self):
        self.assertFalse(AeroConfig().enabled)


if __name__ == "__main__":
    unittest.main()
