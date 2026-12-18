"""Phase 11 — test tích hợp seam compat AERO (MASTER_SPEC §7, B1–B9).

Phạm vi: flag matrix + precedence, rollback kill-switch, RowMapper parity với
filter legacy, mutation detection, fallback per-image, delegation PDF/EMF,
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
        opts = resolve_recognition_options(_flags({AERO_ENABLED_ENV: "1"}))
        self.assertEqual(opts.policy, "adaptive")
        self.assertEqual(opts.primary_engine, "paddle_rec")
        self.assertEqual(tuple(opts.fallback_engines), ("tesseract_rec",))
        self.assertEqual(opts.deskew_first_angle_deg, 2.0)
        self.assertFalse(opts.language_routing)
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

    def test_pdf_seams_delegate_legacy(self):
        legacy = _FakeLegacy()
        adapter = self._adapter(legacy, runner=lambda *a, **k: None)
        self.assertEqual(adapter.pdf_page("p1"), ["pdf"])
        self.assertEqual(adapter.pdf_image_retry("p1"), ["retry"])
        self.assertEqual(legacy.pdf_calls, [("pdf_page", "p1"),
                                            ("pdf_image_retry", "p1")])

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


if __name__ == "__main__":
    unittest.main()