"""Phase 11 — test tích hợp seam compat AERO (MASTER_SPEC §7, B1–B9).

Phạm vi: flag matrix + precedence, rollback kill-switch, RowMapper parity với
filter legacy, mutation detection, fallback per-image/page, PDF rendering/EMF delegation,
privacy (persist_content=False, event không mang nội dung), wiring open_ocr
(env-gated, bundled không bao giờ V2). Không chạy full regression/benchmark
(spec Phase 11: operator tự verify).
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.aero.compat import (AERO_ENABLED_ENV, BUNDLED_ENV, NO_DESKEW_ENV,
                              ROUTING_ENV, LegacyCompatAdapter, RowMapper,
                              audit_aero_rows, build_compat_ocr,
                              resolve_flags, resolve_recognition_options)
from core.aero.types import AeroConfig


def _flags(env: dict):
    return resolve_flags(env)


class FlagMatrixTests(unittest.TestCase):
    """precedence: bundled > kill-switch > stage flags > defaults (§8/§9, B9)."""

    def test_default_is_kill_switch(self):
        f = _flags({})
        self.assertFalse(f.enabled)
        self.assertFalse(f.bundled)
        self.assertFalse(f.routing)
        self.assertTrue(f.deskew_first)
        self.assertEqual(f.reason, "kill_switch")

    def test_enabled_opt_in(self):
        f = _flags({AERO_ENABLED_ENV: "1"})
        self.assertTrue(f.enabled)
        self.assertEqual(f.reason, "enabled")

    def test_enabled_value_other_than_one_stays_off(self):
        self.assertFalse(_flags({AERO_ENABLED_ENV: "true"}).enabled)
        self.assertFalse(_flags({AERO_ENABLED_ENV: ""}).enabled)

    def test_bundled_overrides_enabled(self):
        f = _flags({AERO_ENABLED_ENV: "1", BUNDLED_ENV: "1"})
        self.assertFalse(f.enabled)
        self.assertIn("bundled", f.reason)

    def test_stage_flags(self):
        f = _flags({AERO_ENABLED_ENV: "1", ROUTING_ENV: "1", NO_DESKEW_ENV: "1"})
        self.assertTrue(f.routing)
        self.assertFalse(f.deskew_first)

    def test_deskew_first_default_on(self):
        self.assertTrue(_flags({}).deskew_first)

    def test_recognition_options_follow_flags(self):
        # V4: VietOCR primary cho tiếng Việt; PaddleOCR đã gỡ khỏi app (21/12).
        opts = resolve_recognition_options(_flags({AERO_ENABLED_ENV: "1"}))
        self.assertEqual(opts.policy, "adaptive")
        self.assertEqual(opts.primary_engine, "vietocr_rec")
        self.assertEqual(tuple(opts.fallback_engines), ("tesseract_rec",))
        import os
        from unittest import mock
        # env paddle cũ không còn tác dụng — fallback không thể chứa paddle_rec.
        with mock.patch.dict(os.environ, {"SILVER_AERO_PADDLE_REC": "1"}):
            with_paddle = resolve_recognition_options(
                _flags({AERO_ENABLED_ENV: "1"}))
        self.assertEqual(tuple(with_paddle.fallback_engines), ("tesseract_rec",))
        self.assertEqual(opts.deskew_first_angle_deg, 2.0)
        self.assertTrue(opts.language_routing)
        self.assertTrue(opts.lean)
        legacy = resolve_recognition_options(_flags({
            AERO_ENABLED_ENV: "1", "SILVER_AERO_LEAN": "0"}))
        self.assertFalse(legacy.lean)
        self.assertTrue(legacy.corroborate_letters)
        self.assertFalse(_flags({AERO_ENABLED_ENV: "1", ROUTING_ENV: "0"}).routing)
        self.assertFalse(_flags({AERO_ENABLED_ENV: "1", BUNDLED_ENV: "1"}).routing)
        opts2 = resolve_recognition_options(
            _flags({AERO_ENABLED_ENV: "1", ROUTING_ENV: "1", NO_DESKEW_ENV: "1"}))
        self.assertTrue(opts2.language_routing)
        self.assertIsNone(opts2.deskew_first_angle_deg)


class BuildCompatTests(unittest.TestCase):
    """Rollback = kill-switch env, không cần thay code (build trả legacy nguyên bản)."""

    def test_disabled_returns_legacy_identity(self):
        legacy = object()
        self.assertIs(build_compat_ocr(legacy, minimum=0.5, env={}), legacy)

    def test_enabled_returns_adapter(self):
        legacy = object()
        adapter = build_compat_ocr(legacy, minimum=0.5,
                                   env={AERO_ENABLED_ENV: "1"})
        self.assertIsInstance(adapter, LegacyCompatAdapter)
        self.assertIs(adapter._legacy, legacy)

    def test_bundled_returns_legacy_identity(self):
        legacy = object()
        self.assertIs(
            build_compat_ocr(legacy, minimum=0.5,
                             env={AERO_ENABLED_ENV: "1", BUNDLED_ENV: "1"}),
            legacy)


class _FakeResult:
    def __init__(self, rows):
        self.rows = rows
        self.state = "COMPLETED"


def _row(text, conf=0.9, bbox=(1, 2, 3, 4), engine="paddle_rec", rec_id="r1",
         state="verified"):
    return {"text": text, "confidence_raw": conf, "bbox": bbox, "engine": engine,
            "state": state, "provenance": {"source": "recognition",
                                           "rec_id": rec_id}}


class RowMapperTests(unittest.TestCase):
    """Parity filter legacy (ocr_router: confidence tối thiểu + có alnum) và
    row schema B2/B5/B6 + provenance.aero."""

    def test_parity_filter_drops_low_conf_and_non_alnum(self):
        result = _FakeResult([
            _row("KE TUA SO 4", 0.92),
            _row("do thi", 0.30),          # < minimum ⇒ drop
            _row("--- ...", 0.99),         # không alnum ⇒ drop
            _row("BANG THUYET MER", 0.88),
        ])
        rows, dropped = RowMapper.map(result, minimum=0.5, no_marks=False)
        self.assertEqual(dropped, 2)
        self.assertEqual([r["content"] for r in rows],
                         ["KE TUA SO 4", "BANG THUYET MER"])

    def test_row_schema_and_provenance(self):
        result = _FakeResult([_row("MAI 2024", 0.9, bbox=(10, 20, 30, 40),
                                   rec_id="rec-7")])
        rows, _ = RowMapper.map(result, minimum=0.5, no_marks=False,
                                page_number=3)
        row = rows[0]
        self.assertEqual(set(row), {"page_number", "section_title", "content",
                                    "provenance"})
        self.assertEqual(row["page_number"], 3)
        self.assertEqual(row["section_title"], "OCR")
        prov = row["provenance"]
        self.assertEqual(prov["stage"], "ocr")
        self.assertEqual(prov["model"], "paddle_rec")
        self.assertEqual(prov["confidence"], 0.9)
        self.assertEqual(prov["bbox"], (10.0, 20.0, 30.0, 40.0))
        self.assertEqual(prov["coordinate_space"], "image_pixels")
        aero = prov["aero"]
        self.assertEqual(aero["state"], "verified")
        self.assertEqual(aero["evidence_ref"], "rec-7")
        self.assertEqual(aero["content_hash"],
                         hashlib.sha256("MAI 2024".encode("utf-8")).hexdigest())

    def test_no_marks_adds_content_no_marks_via_injected_fn(self):
        result = _FakeResult([_row("KE TUA SO 4", 0.9)])
        rows, _ = RowMapper.map(result, minimum=0.5, no_marks=True,
                                accents_fn=lambda t: t.upper().replace(" ", ""))
        self.assertEqual(rows[0]["content_no_marks"], "KETUASO4")

    def test_no_marks_without_accents_fn_omits_key(self):
        result = _FakeResult([_row("KE TUA", 0.9)])
        rows, _ = RowMapper.map(result, minimum=0.5, no_marks=True)
        self.assertNotIn("content_no_marks", rows[0])

    def test_none_confidence_is_kept(self):
        result = _FakeResult([_row("CHU KHONG DO DUOC", None)])
        rows, dropped = RowMapper.map(result, minimum=0.5, no_marks=False)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(rows), 1)

    def test_empty_result_maps_to_empty_rows(self):
        rows, dropped = RowMapper.map(_FakeResult([]), minimum=0.5,
                                      no_marks=False)
        self.assertEqual(rows, [])
        self.assertEqual(dropped, 0)


class AuditTests(unittest.TestCase):
    """Mutation guard: row V2 bị downstream sửa ⇒ báo cáo, không chặn im lặng."""

    @staticmethod
    def _mapped_row(text="KE TUA SO 4"):
        rows, _ = RowMapper.map(_FakeResult([_row(text, 0.9)]), minimum=0.5,
                                no_marks=False)
        return rows[0]

    def test_clean_rows_pass(self):
        self.assertEqual(audit_aero_rows([self._mapped_row()]), [])

    def test_tampered_content_reported(self):
        row = self._mapped_row()
        row["content"] = "KE TUA SO 5"
        edited = audit_aero_rows([row])
        self.assertEqual(len(edited), 1)
        self.assertFalse(edited[0]["downstream_edit_logged"])
        self.assertNotEqual(edited[0]["expected_hash"], edited[0]["actual_hash"])

    def test_downstream_edit_flag_recorded_but_still_reported(self):
        row = self._mapped_row()
        row["content"] = "DA SUA CO CHU"
        row["provenance"]["downstream_edit"] = {"stage": "llm"}
        edited = audit_aero_rows([row])
        self.assertEqual(len(edited), 1)
        self.assertTrue(edited[0]["downstream_edit_logged"])

    def test_legacy_rows_without_aero_provenance_ignored(self):
        self.assertEqual(audit_aero_rows([{"content": "x",
                                           "provenance": {"stage": "ocr"}}]), [])


class _FakeLegacy:
    def __init__(self, no_marks=False):
        self.no_marks = no_marks
        self.regions = False
        self.image_calls = []
        self.pdf_calls = []

    def image(self, source):
        self.image_calls.append(source)
        return [{"content": f"legacy:{source}"}]

    def pdf_page(self, page):
        self.pdf_calls.append(("pdf_page", page))
        return ["pdf"]

    def pdf_image_retry(self, page):
        self.pdf_calls.append(("pdf_image_retry", page))
        return ["retry"]


class AdapterTests(unittest.TestCase):
    def test_mixed_pdf_crop_coordinates_and_duplicate_suppression(self):
        import pymupdf
        from tempfile import TemporaryDirectory
        from core.readers.pdf_reader import read
        from PIL import Image
        for rotation in (0, 90, 180, 270):
            with self.subTest(rotation=rotation), TemporaryDirectory() as tmp:
                path = Path(tmp) / "mixed.pdf"
                with pymupdf.open() as doc:
                    page = doc.new_page(width=400, height=300)
                    page.insert_text((30, 40), "Native title")
                    rect = pymupdf.Rect(80, 70, 280, 170)
                    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 100), False)
                    pix.clear_with(255)
                    page.insert_image(rect, pixmap=pix)
                    page.insert_text((110, 110), "NATIVE")
                    page.set_cropbox(pymupdf.Rect(10, 10, 390, 280))
                    page.set_rotation(rotation)
                    clip = pymupdf.Rect(page.get_image_info()[0]["bbox"]) * page.rotation_matrix
                    word = page.search_for("NATIVE")[-1] * page.rotation_matrix
                    local = tuple((v - clip[i % 2])*3 for i, v in enumerate(word))
                    doc.save(path)
                sizes = []
                def runner(filename, **kwargs):
                    with Image.open(filename) as image:
                        sizes.append(image.size)
                    return _FakeResult([_row("NATIVE", bbox=local),
                                        _row("B", bbox=(50, 5, 70, 24)),
                                        _row("A", bbox=(5, 7, 25, 24)),
                                        _row("A", bbox=(6, 7, 26, 24))])
                adapter = self._adapter(_FakeLegacy(), runner=runner)
                rows, _, detail, _, _ = read(path, ".pdf", adapter)
                self.assertEqual(sizes, [(clip.width * 3, clip.height * 3)], detail)
                self.assertIn("Native title", rows[0]["content"])
                self.assertEqual([r["content"] for r in rows[1:]], ["A", "B"], detail)
                self.assertEqual([r["chunk_no"] for r in rows], [1, 2, 3])
                meta = rows[1]["provenance"]
                self.assertEqual(meta["pdf_text_method"], "ocr_image_region")
                self.assertEqual(meta["bbox"][:2], (clip.x0*3+5, clip.y0*3+7))

    def _adapter(self, legacy, *, runner=None, env=None, **kw):
        return LegacyCompatAdapter(legacy, minimum=0.5, runner=runner,
                                   env=env or {AERO_ENABLED_ENV: "1"}, **kw)

    def test_success_maps_rows_and_records_event(self):
        legacy = _FakeLegacy()
        runner = lambda path, **kw: _FakeResult([_row("MAI 2024", 0.9)])
        adapter = self._adapter(legacy, runner=runner)
        rows = adapter.image("scan_01.png")
        self.assertEqual([r["content"] for r in rows], ["MAI 2024"])
        self.assertEqual(legacy.image_calls, [])
        self.assertEqual(adapter.events[-1]["kind"], "aero_run")
        self.assertEqual(adapter.stats()["runs"], 1)
        self.assertEqual(adapter.stats()["fallbacks"], 0)

    def test_runner_exception_falls_back_to_legacy_without_raise(self):
        legacy = _FakeLegacy()

        def boom(path, **kw):
            raise RuntimeError("paddle sập")

        adapter = self._adapter(legacy, runner=boom)
        rows = adapter.image("bad.png")
        self.assertEqual(rows, [{"content": "legacy:bad.png"}])
        self.assertEqual(legacy.image_calls, ["bad.png"])
        self.assertEqual(adapter.events[-1]["kind"], "aero_fallback")
        self.assertIn("RuntimeError", adapter.events[-1]["error"])
        self.assertEqual(adapter.stats()["fallbacks"], 1)

    def test_emf_delegates_to_legacy(self):
        legacy = _FakeLegacy()
        runner = lambda path, **kw: self.fail("EMF không được vào V2")
        adapter = self._adapter(legacy, runner=runner)
        rows = adapter.image("ve_hinh.emf")
        self.assertEqual(legacy.image_calls, ["ve_hinh.emf"])
        self.assertEqual(rows, [{"content": "legacy:ve_hinh.emf"}])

    def test_disabled_pdf_seams_delegate_legacy(self):
        legacy = _FakeLegacy()
        adapter = self._adapter(legacy, flags=resolve_flags({}),
                                runner=lambda *a, **k: self.fail("AERO disabled"))
        self.assertEqual(adapter.pdf_page("p1"), ["pdf"])
        self.assertEqual(adapter.pdf_image_retry("p1"), ["retry"])
        self.assertEqual(legacy.pdf_calls, [("pdf_page", "p1"),
                                            ("pdf_image_retry", "p1")])

    def test_pdf_render_mapping_rotation_and_temp_cleanup(self):
        import pymupdf
        from PIL import Image

        for rotation in (0, 90, 180, 270):
            for retry in (False, True):
                with self.subTest(rotation=rotation, retry=retry), pymupdf.open() as doc:
                    doc.new_page(width=400, height=300)
                    page = doc.new_page(width=400, height=300)
                    page.set_cropbox(pymupdf.Rect(20, 30, 380, 280))
                    page.set_rotation(rotation)
                    paths = []
                    def runner(path, **kw):
                        paths.append(Path(path))
                        with Image.open(path) as image:
                            self.assertEqual(image.mode, "RGB")
                        return _FakeResult([_row("MẶT BẰNG TẦNG 2", bbox=(10, 20, 50, 40))])
                    legacy = _FakeLegacy(no_marks=True)
                    adapter = self._adapter(legacy, runner=runner, accents_fn=lambda t: "MAT BANG TANG 2")
                    rows = adapter.pdf_image_retry(page) if retry else adapter.pdf_page(page)
                    row = rows[0]
                    scale = 2 if retry else 3
                    self.assertEqual(row["page_number"], 2)
                    self.assertEqual(row["content_no_marks"], "MAT BANG TANG 2")
                    self.assertEqual(row["provenance"]["bbox"], tuple(v*3/scale for v in (10, 20, 50, 40)))
                    self.assertEqual(row["provenance"]["coordinate_space"], "pdf_pixels_216dpi")
                    self.assertEqual(audit_aero_rows(rows), [])
                    self.assertFalse(paths[0].exists())
                    self.assertEqual(legacy.pdf_calls, [])

    def test_pdf_failure_empty_and_invalid_box_fall_back(self):
        import pymupdf

        with pymupdf.open() as doc:
            page = doc.new_page(width=100, height=100)
            for retry in (False, True):
                for result in (RuntimeError("model failed"), _FakeResult([]),
                               _FakeResult([_row("bad", bbox=(-1, 0, 20, 20))])):
                    with self.subTest(retry=retry, result=result):
                        paths = []
                        def runner(path, **kw):
                            paths.append(Path(path))
                            if isinstance(result, Exception):
                                raise result
                            return result
                        legacy = _FakeLegacy()
                        adapter = self._adapter(legacy, runner=runner)
                        rows = adapter.pdf_image_retry(page) if retry else adapter.pdf_page(page)
                        self.assertEqual(rows, ["retry"] if retry else ["pdf"])
                        self.assertEqual(adapter.stats()["fallbacks"], 1)
                        self.assertFalse(paths[0].exists())

    def test_large_pdf_render_is_bounded_and_coordinates_keep_scale(self):
        import pymupdf
        from PIL import Image

        with pymupdf.open() as doc:
            page = doc.new_page(width=12000, height=9000)
            def runner(path, **kw):
                with Image.open(path) as image:
                    self.assertLessEqual(max(image.size), 6001)
                    self.assertLessEqual(image.width * image.height, 20_010_000)
                return _FakeResult([_row("Large sheet", bbox=(10, 20, 30, 40))])
            adapter = self._adapter(_FakeLegacy(), runner=runner)
            rows = adapter.pdf_page(page)
            meta = rows[0]["provenance"]
            scale = meta["pdf_render_scale"]
            self.assertLess(scale, 1)
            self.assertEqual(meta["bbox"], tuple(v*3/scale for v in (10, 20, 30, 40)))

    def test_pdf_reader_routes_scan_to_aero_and_keeps_native_text(self):
        import pymupdf
        from core.readers.pdf_reader import read

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.pdf"
            with pymupdf.open() as doc:
                doc.new_page(width=300, height=200).insert_text((20, 30), "Native PDF text")
                doc.new_page(width=300, height=200)  # no embedded text: scan route
                doc.save(path)
            runner = mock.Mock(return_value=_FakeResult([
                _row("Bien ban nghiem thu cong trinh tang hai", bbox=(10, 20, 300, 60))]))
            legacy = _FakeLegacy()
            adapter = self._adapter(legacy, runner=runner)
            chunks, pages, detail, status, complete = read(path, ".pdf", adapter)
            self.assertEqual(pages, 2)
            self.assertEqual(chunks[0]["content"].strip(), "Native PDF text")
            aero_row = chunks[1]
            self.assertEqual(aero_row["page_number"], 2)
            self.assertEqual(aero_row["provenance"]["pdf_text_method"], "ocr_scan")
            self.assertIn("aero", aero_row["provenance"])
            self.assertEqual(status, "PARTIAL")
            self.assertFalse(complete)
            runner.assert_called_once()
            self.assertEqual(legacy.pdf_calls, [])

    def test_no_marks_property_delegates_to_legacy(self):
        legacy = _FakeLegacy(no_marks=True)
        adapter = self._adapter(legacy)
        self.assertTrue(adapter.no_marks)
        adapter.no_marks = False
        self.assertFalse(legacy.no_marks)

    def test_no_marks_default_when_legacy_lacks_attribute(self):
        class Bare:
            pass

        adapter = LegacyCompatAdapter(Bare(), minimum=0.5, no_marks=True,
                                      env={AERO_ENABLED_ENV: "1"})
        self.assertTrue(adapter.no_marks)

    def test_unknown_attributes_delegate_to_legacy(self):
        legacy = _FakeLegacy()
        legacy.regions = True
        adapter = self._adapter(legacy)
        self.assertTrue(adapter.regions)

    def test_events_do_not_carry_text_content(self):
        """Privacy: event in-process chỉ mang metadata (kind/image/state/counts),
        không persist nội dung text (Amendment 7)."""
        legacy = _FakeLegacy()
        runner = lambda path, **kw: _FakeResult([_row("MAT KHAU BI MAT", 0.9)])
        adapter = self._adapter(legacy, runner=runner)
        adapter.image("gi.csv.png")
        event = adapter.events[-1]
        self.assertNotIn("text", event)
        self.assertNotIn("MAT KHAU BI MAT", str(event))
        self.assertNotIn("content", event)

    def test_no_disk_writes(self):
        legacy = _FakeLegacy()
        runner = lambda path, **kw: _FakeResult([_row("OK", 0.9)])
        adapter = self._adapter(legacy, runner=runner)
        with tempfile.TemporaryDirectory() as tmp:
            adapter.image(os.path.join(tmp, "x.png"))
            self.assertEqual(os.listdir(tmp), [])

    def test_no_marks_flows_through_row_mapping(self):
        legacy = _FakeLegacy(no_marks=True)
        runner = lambda path, **kw: _FakeResult([_row("KE TUA SO 4", 0.9)])
        adapter = self._adapter(legacy, runner=runner,
                                accents_fn=lambda t: "KESU4" if "TUA" in t else t)
        rows = adapter.image("a.png")
        self.assertEqual(rows[0]["content_no_marks"], "KESU4")


class PrivacyDefaultsTests(unittest.TestCase):
    def test_aero_config_persist_content_default_false(self):
        self.assertFalse(AeroConfig().persist_content)

    def test_app_routing_adapters_and_local_weights(self):
        from core.aero import compat
        with mock.patch.dict("os.environ", {}, clear=True):
            adapters = compat._routing_adapters()
            self.assertEqual(set(adapters), {"vietocr_rec", "tesseract_rec"})
            self.assertEqual(adapters["vietocr_rec"].config.resolve_weights(),
                             compat.DEFAULT_VIETOCR_WEIGHTS)
        with mock.patch.dict("os.environ", {"SILVER_VIETOCR_WEIGHTS": "custom.pth"}):
            self.assertEqual(compat._routing_adapters()["vietocr_rec"].config.weights, "custom.pth")

    def test_default_runner_uses_run_ocr_with_recognition_options(self):
        from core.aero import compat as compat_mod

        opts = object()
        with mock.patch.object(compat_mod, "run_ocr") as m:
            compat_mod._default_runner("a.png", recognition_options=opts)
        m.assert_called_once_with("a.png", recognition_options=opts)


class WiringTests(unittest.TestCase):
    """Seam open_ocr: env-gated, bundled không bao giờ V2, mặc định legacy."""

    def _open(self, env):
        from core.ocr.ocr_router import OCR, open_ocr

        with mock.patch.dict(os.environ, env, clear=False):
            for key in (AERO_ENABLED_ENV, BUNDLED_ENV):
                if key not in env:
                    os.environ.pop(key, None)
            return open_ocr("tesseract", 0.5)

    def test_default_returns_plain_legacy_ocr(self):
        from core.ocr.ocr_router import OCR

        ocr = self._open({})
        self.assertIsInstance(ocr, OCR)
        self.assertNotIsInstance(ocr, LegacyCompatAdapter)

    def test_enabled_returns_adapter(self):
        ocr = self._open({AERO_ENABLED_ENV: "1"})
        self.assertIsInstance(ocr, LegacyCompatAdapter)
        self.assertEqual(ocr.recognition_options.policy, "adaptive")

    def test_bundled_never_v2(self):
        from core.ocr.ocr_router import OCR

        ocr = self._open({AERO_ENABLED_ENV: "1", BUNDLED_ENV: "1"})
        self.assertIsInstance(ocr, OCR)
        self.assertNotIsInstance(ocr, LegacyCompatAdapter)

    def test_adapter_no_marks_matches_open_ocr_default(self):
        ocr = self._open({AERO_ENABLED_ENV: "1"})
        self.assertFalse(ocr.no_marks)


class LLMFixGateTests(unittest.TestCase):
    """C42 — lớp correction LLM (gán dấu + tìm khuyết) trên rows V2 qua cổng
    env giống legacy reader; KHÔNG lexicon, không bao giờ làm mất chữ gốc."""

    GATE_ENVS = ("SILVER_OCR_LLM_DIACRITIC", "SILVER_OCR_LLM_MODEL",
                 "SILVER_OCR_LLM_AUDIT", "SILVER_OCR_LLM_LIMIT")

    def setUp(self):
        import core.aero.compat as compat
        self.compat = compat
        self._env = {k: os.environ.get(k) for k in self.GATE_ENVS}
        for k in self.GATE_ENVS:
            os.environ.pop(k, None)
        self._fixer = compat._LLM_FIXER
        self._broken = compat._LLM_FIXER_BROKEN
        compat._LLM_FIXER = None
        compat._LLM_FIXER_BROKEN = False

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.compat._LLM_FIXER = self._fixer
        self.compat._LLM_FIXER_BROKEN = self._broken

    @staticmethod
    def _rows():
        return [{"content": "LUOI NTHUA", "provenance": {"confidence": 0.9}}]

    def test_gate_closed_by_default(self):
        rows = self._rows()
        self.assertIsNone(self.compat._llm_fixer())
        self.assertEqual(self.compat._apply_llm_fix(rows, "x.png"), rows)
        self.assertEqual(rows[0]["content"], "LUOI NTHUA")
        self.assertNotIn("llm_before", rows[0]["provenance"])

    def test_stub_fixer_applies_and_keeps_llm_before(self):
        def fake_fix(fixer, path, rows):
            for row in rows:
                row["provenance"]["llm_before"] = row["content"]
                row["content"] = "LƯỚI NHỰA"
            return rows, {"dau": 1}

        with mock.patch.object(self.compat, "_llm_fixer", return_value=object()), \
                mock.patch("core.ai.ocr_diacritic.fix_image", side_effect=fake_fix):
            rows = self.compat._apply_llm_fix(self._rows(), "x.png")
        self.assertEqual(rows[0]["content"], "LƯỚI NHỰA")
        self.assertEqual(rows[0]["provenance"]["llm_before"], "LUOI NTHUA")

    def test_fixer_exception_keeps_original_rows(self):
        def boom(fixer, path, rows):
            raise RuntimeError("ollama sập")

        with mock.patch.object(self.compat, "_llm_fixer", return_value=object()), \
                mock.patch("core.ai.ocr_diacritic.fix_image", side_effect=boom):
            rows = self._rows()
            self.assertIs(self.compat._apply_llm_fix(rows, "x.png"), rows)
        self.assertEqual(rows[0]["content"], "LUOI NTHUA")

    def test_empty_rows_short_circuit(self):
        with mock.patch.object(self.compat, "_llm_fixer", return_value=object()), \
                mock.patch("core.ai.ocr_diacritic.fix_image",
                           side_effect=AssertionError("không được gọi")):
            self.assertEqual(self.compat._apply_llm_fix([], "x.png"), [])

    def test_image_seam_applies_fix_when_gate_open(self):
        def runner(path, **kw):
            return _FakeResult([_row("LUOI NTHUA")])

        def fake_fix(fixer, path, rows):
            for row in rows:
                row["content"] = "LƯỚI NHỰA"
            return rows, {}

        adapter = LegacyCompatAdapter(_FakeLegacy(), minimum=0.5, runner=runner,
                                      env={AERO_ENABLED_ENV: "1"})
        with mock.patch.object(self.compat, "_llm_fixer", return_value=object()), \
                mock.patch("core.ai.ocr_diacritic.fix_image", side_effect=fake_fix):
            rows = adapter.image("cad.jpg")
        self.assertEqual([r["content"] for r in rows], ["LƯỚI NHỰA"])


if __name__ == "__main__":
    unittest.main()
