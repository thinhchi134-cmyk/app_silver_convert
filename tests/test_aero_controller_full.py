"""Tests Phase 10 — controller.run_ocr (Global Controller & Layout).

Bao phủ nhóm test operator Phase 10:
- state machine + stage routing (bỏ qua/propagate/failed/aborted/degraded)
- global HARD budgets (inference/recovery/pixel/stage_attempts_limit)
- recovery integration + reverify wiring (Phase 08 vào Phase 09, Amendment 3)
- verified text protection (D13) + duplicate suppression + alternatives
- coordinate consistency (bbox ảnh nguồn, coordinate_space)
- multi-column order qua controller + ambiguous layout
- determinism (rows + hashes, latency ngoài hash)
- evidence preservation (inputs bất biến, pack metadata-only — Amendment 7)
- boundary cancel/timeout + phân biệt empty/unreadable/skipped/failed

KHÔNG engine: mọi stage inject qua seam (prepared/recognize_fn/verify_fn/
recover_fn) — không cần paddle/tesseract, không chạy benchmark.
"""
import copy
import unittest
from pathlib import Path

from core.aero.budgets import GlobalBudgets
from core.aero.controller import (
    CONTROLLER_VERSION,
    ControllerOptions,
    run_ocr,
)
from core.aero.recognizers.recognition import RecognitionBudget
from core.aero.types import AeroConfig


# ---------------------------------------------------------------------------
# Fakes — cùng shape RecognitionResult/VerificationResult/RecoveryResult
# ---------------------------------------------------------------------------

def make_prepared(pixels=6000, state="success"):
    return {
        "regions": {
            "original:r1": {"crop": [0, 0, 100, 30], "parts": [], "box": None,
                            "clipped": False, "status": "accepted"},
            "original:r2": {"crop": [200, 0, 300, 30], "parts": [], "box": None,
                            "clipped": False, "status": "accepted"},
        },
        "buffers": {"original:r1/original": b"buf1", "original:r2/original": b"buf2"},
        "provenance": {"image_sha256": "sha-test", "source_size": (400, 300),
                       "frame_id": 0},
        "report": {"state": state, "pixels": pixels, "regions": 2},
    }


def make_recognized(texts=None, state="success"):
    texts = texts or {"original:r1": "Hello world", "original:r2": "ACONS 2026"}
    candidates, regions = [], []
    for i, (region, text) in enumerate(texts.items(), 1):
        rid = f"rec-{i:03d}"
        candidates.append({"rec_id": rid, "region": region, "engine": "tesseract_rec",
                           "text": text, "confidence_raw": 0.9,
                           "agreement_group": None, "variant_ref": f"{region}/original"})
        regions.append({"region": region, "status": "recognized",
                        "consensus_id": rid, "candidate_ids": (rid,),
                        "review_required": False})
    return {"state": state, "image_sha256": "sha-test", "frame_id": 0,
            "candidates": candidates, "regions": regions,
            "report": {"regions_total": len(regions), "candidates": len(candidates),
                       "regions_recognized": len(regions)}}


def make_verified(statuses=None):
    statuses = statuses or {"rec-001": "verified", "rec-002": "inferred"}
    return {"state": "success", "verifications": [
        {"rec_id": rid, "region": region, "engine": "e", "before": "t",
         "status": st, "text_type": "text", "flags": (), "proposals": (),
         "evidence": (), "protected": ()}
        for region, rid in (("original:r1", "rec-001"), ("original:r2", "rec-002"))
        for st in (statuses.get(rid, "inferred"),)]}


def make_multi_engine_recognized(texts=None):
    """make_recognized + thêm candidate engine thứ hai (cùng text) cho mỗi
    region — world thực tế có ≥2 engine đọc; R4: đồng thuận engine là bằng
    chứng để accepted (một lượt đọc đơn lẻ ⇒ review_required)."""
    rec = make_recognized(texts)
    extra = []
    for c in rec["candidates"]:
        extra.append(dict(c, rec_id=c["rec_id"] + "b", engine="paddle_rec",
                          variant_ref=c["variant_ref"] + "/upscale"))
    rec["candidates"] = list(rec["candidates"]) + extra
    return rec


def make_recovery(candidates=(), state="success", signals=()):
    return {"state": state, "image_sha256": "sha-test", "frame_id": 0,
            "signals": signals,
            "missing_text_report": {"region_gaps": (), "recovery_candidates": candidates,
                                    "uncertainty": {}},
            "report": {"state": state, "signals": len(signals),
                       "gaps": len(signals), "recovered": len(candidates),
                       "review_required": 0,
                       "budget_consumed": {"redetections": 0, "recognitions": 0,
                                           "reverify": 0}},
            "events": ()}


REC_CAND = {"candidate_id": "rec-100", "signal_id": "sig-000",
            "region": "original:r1", "text": "Recovered text", "state": "inferred",
            "engine": "paddle_rec", "method": "variants", "grounding": "pixels",
            "evidence": ("paddle_rec:original:r1/original",), "confidence_note": "n"}


def full_fakes(captured=None):
    """(recognize_fn, verify_fn, recover_fn) — capture kwargs vào `captured`."""
    def recognize_fn(prepared, rec_options, rec_budget, cache=None, adapters=None):
        if captured is not None:
            captured["recognition_budget"] = rec_budget
        return make_recognized()

    def verify_fn(recognized, verify_options, buffers=None, adapters=None):
        if captured is not None:
            captured["verify_buffers"] = buffers
        return make_verified()

    def recover_fn(recognized, verified, recovery_options, prepared=None,
                   buffers=None, adapters=None, det_adapters=None,
                   source_array=None, reverify=None, gap_hints=()):
        if captured is not None:
            captured["recovery_options"] = recovery_options
            captured["reverify"] = reverify
            captured["recovery_buffers"] = buffers
        return make_recovery((REC_CAND,))

    return recognize_fn, verify_fn, recover_fn


class _Cancel:
    def __init__(self, after=0):
        self.calls = 0
        self.after = after

    def is_set(self):
        self.calls += 1
        return self.calls > self.after


class _FlakyRecognize:
    """Lỗi attempt đầu, thành công attempt sau (cho stage_attempts_limit)."""

    def __init__(self, fail_times=1):
        self.calls = 0
        self.fail_times = fail_times

    def __call__(self, *a, **k):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("boom")
        return make_recognized()


class StageRoutingTests(unittest.TestCase):
    def _run(self, **kw):
        captured = {}
        rec_fn, ver_fn, recov_fn = full_fakes(captured)
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn,
                      **kw)
        return res, captured

    def test_full_chain_transitions(self):
        res, _ = self._run()
        self.assertEqual(res.state, "success")
        chain = [(t["from"], t["to"]) for t in res.transitions]
        self.assertEqual(chain, [
            ("INIT", "RECONSTRUCTED"), ("RECONSTRUCTED", "RECOGNIZED"),
            ("RECOGNIZED", "VERIFIED"), ("VERIFIED", "RECOVERING"),
            ("RECOVERING", "DECIDED"), ("DECIDED", "LAYOUTED"),
            ("LAYOUTED", "FINALIZED")])

    def test_rows_from_all_stages(self):
        res, _ = self._run()
        self.assertEqual(len(res.rows), 3)  # 2 recognition + 1 recovery
        states = {r["provenance"]["source"] for r in res.rows}
        self.assertEqual(states, {"recognition", "recovery"})
        by_state = {r["state"] for r in res.rows}
        self.assertTrue(by_state <= {"observed", "verified", "inferred",
                                     "review_required"})

    def test_verify_disabled(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_multi_engine_recognized(),
                      verify_fn=lambda *a, **k: None,
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_verify=False))
        self.assertEqual(res.report["stages"]["verification"]["state"], "skipped")
        self.assertIn("run_verify=False",
                      res.report["stages"]["verification"]["reason"])
        self.assertNotIn("VERIFIED", [t["to"] for t in res.transitions])
        # R4: accepted cần đồng thuận engine — fake 2 engine cùng text cho
        # decision accepted ⇒ row observed kể cả khi verification bị tắt.
        self.assertTrue(all(r["state"] == "observed" for r in res.rows
                            if r["provenance"]["source"] == "recognition"))

    def test_recovery_disabled(self):
        res, _ = self._run(options=ControllerOptions(run_recovery=False))
        self.assertEqual(res.report["stages"]["recovery"]["state"], "skipped")
        self.assertEqual(len(res.rows), 2)

    def test_layout_disabled(self):
        res, _ = self._run(options=ControllerOptions(run_layout=False))
        layout = res.report["stages"]["layout"]
        self.assertEqual(layout["order_basis"], "fallback_semantic")
        self.assertIn("layout_disabled", layout["uncertainty"])

    def test_recognition_exception_failed(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=_FlakyRecognize(fail_times=99))
        self.assertEqual(res.state, "failed")
        self.assertEqual(res.rows, ())
        self.assertTrue(any(e.code == "stage_attempt_failed" for e in res.events))

    def test_recognition_failed_propagated(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(state="failed"))
        self.assertEqual(res.state, "failed")
        self.assertEqual(res.rows, ())

    def test_recognition_not_applicable(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k:
                      make_recognized(state="not_applicable"))
        self.assertEqual(res.state, "not_applicable")
        self.assertEqual(res.rows, ())

    def test_injected_prepared_failed_state(self):
        res = run_ocr("dummy.png", prepared=make_prepared(state="failed"),
                      recognize_fn=lambda *a, **k: make_recognized())
        self.assertEqual(res.state, "failed")
        self.assertEqual(res.rows, ())

    def test_stage_attempts_limit_default_no_retry(self):
        fn = _FlakyRecognize(fail_times=1)
        res = run_ocr("dummy.png", prepared=make_prepared(), recognize_fn=fn,
                      verify_fn=lambda *a, **k: make_verified())
        self.assertEqual(res.state, "failed")
        self.assertEqual(fn.calls, 1)  # KHÔNG tự retry

    def test_stage_attempts_limit_two_retries(self):
        fn = _FlakyRecognize(fail_times=1)
        gb = GlobalBudgets(stage_attempts_limit=2)
        res = run_ocr("dummy.png", prepared=make_prepared(), recognize_fn=fn,
                      options=ControllerOptions(global_budgets=gb,
                                                run_recovery=False),
                      verify_fn=lambda *a, **k: make_verified())
        self.assertEqual(fn.calls, 2)
        self.assertEqual(res.state, "success")
        self.assertTrue(any(e.code == "stage_retry_succeeded" for e in res.events))

    def test_verification_error_partial_rows_observed(self):
        def bad_verify(*a, **k):
            raise RuntimeError("verify down")
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_multi_engine_recognized(),
                      verify_fn=bad_verify,
                      recover_fn=lambda *a, **k: make_recovery())
        self.assertEqual(res.state, "partial")
        self.assertTrue(any(e.code == "verification_stage_error" for e in res.events))
        # verification lỗi ⇒ decision vẫn chạy trên ứng viên recognition;
        # đồng thuận engine (2 engine) ⇒ accepted ⇒ row observed.
        self.assertTrue(all(r["state"] == "observed" for r in res.rows))


class GlobalBudgetTests(unittest.TestCase):
    def test_inference_cap_shrinks_recovery_first(self):
        captured = {}
        rec_fn, ver_fn, recov_fn = full_fakes(captured)
        gb = GlobalBudgets(max_inference_calls=10)
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognition_budget=RecognitionBudget(max_inference_calls=4),
                      options=ControllerOptions(global_budgets=gb),
                      recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        ro = captured["recovery_options"]
        self.assertEqual(ro.max_recognitions, 6)     # 10 - 4 (recognition trước)
        self.assertEqual(res.report["global_budgets"]["max_inference_calls"], 10)
        self.assertTrue(res.report["budget_notes"])

    def test_recognition_budget_created_when_none(self):
        captured = {}
        rec_fn, ver_fn, recov_fn = full_fakes(captured)
        run_ocr("dummy.png", prepared=make_prepared(),
                options=ControllerOptions(global_budgets=
                                          GlobalBudgets(max_inference_calls=5)),
                recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        rb = captured["recognition_budget"]
        self.assertIsInstance(rb, RecognitionBudget)
        self.assertEqual(rb.max_inference_calls, 5)
        self.assertEqual(captured["recovery_options"].max_recognitions, 0)

    def test_recovery_attempts_cap(self):
        captured = {}
        rec_fn, ver_fn, recov_fn = full_fakes(captured)
        run_ocr("dummy.png", prepared=make_prepared(),
                options=ControllerOptions(global_budgets=
                                          GlobalBudgets(max_recovery_attempts=2)),
                recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        ro = captured["recovery_options"]
        self.assertEqual((ro.max_gap_signals, ro.max_redetections,
                          ro.max_recognitions, ro.max_reverify_calls), (2, 2, 2, 2))

    def test_pixel_gate_disables_redetection(self):
        captured = {}
        rec_fn, ver_fn, recov_fn = full_fakes(captured)
        res = run_ocr("dummy.png", prepared=make_prepared(pixels=100),
                      options=ControllerOptions(global_budgets=
                                                GlobalBudgets(max_total_pixels=50)),
                      recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        self.assertFalse(captured["recovery_options"].enable_redetection)
        self.assertTrue(res.report["pixel_consumption"]["gate_triggered"])
        self.assertEqual(res.report["pixel_consumption"]["pixels_used"], 100)
        self.assertTrue(any(e.code == "pixel_budget_gate" for e in res.events))

    def test_no_budget_notes_when_unlimited(self):
        captured = {}
        rec_fn, ver_fn, recov_fn = full_fakes(captured)
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        self.assertEqual(res.report["budget_notes"], [])
        self.assertEqual(res.report["global_budgets"], None)


class RecoveryIntegrationTests(unittest.TestCase):
    def test_reverify_wired_when_adapters_present(self):
        captured = {}
        rec_fn, ver_fn, recov_fn = full_fakes(captured)
        run_ocr("dummy.png", prepared=make_prepared(), adapters={"fake": object()},
                recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        self.assertIsNotNone(captured["reverify"])

    def test_reverify_payload_contract(self):
        # recover_fn giả lập đúng hành vi recovery_stage: gọi reverify với
        # payload có _reverify_buffers + variant_ref resolve được
        seen = {}

        def my_verify(payload, verify_options=None, buffers=None, adapters=None):
            seen["payload"] = payload
            seen["buffers"] = buffers
            return {"state": "success", "verifications": [
                {"rec_id": c["rec_id"], "status": "verified", "flags": (),
                 "proposals": ()} for c in payload["candidates"]]}

        def my_recover(recognized, verified, recovery_options, prepared=None,
                       buffers=None, adapters=None, det_adapters=None,
                       source_array=None, reverify=None, gap_hints=()):
            payload = {
                "candidates": [{"rec_id": "rec-100", "region": "original:r1",
                                "engine": "paddle_rec", "text": "Recovered text",
                                "variant_ref": "original:r1/original"}],
                "regions": [{"region": "original:r1", "status": "recognized",
                             "consensus_id": "rec-100"}],
                "state": "success", "image_sha256": "sha-test", "frame_id": 0,
                "_reverify_buffers": dict(buffers or {}),
            }
            back = reverify(payload)
            status = {v["rec_id"]: v["status"] for v in back["verifications"]}
            cand = dict(REC_CAND)
            cand["state"] = status.get("rec-100", "inferred")
            return make_recovery((cand,))

        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=my_verify, recover_fn=my_recover)
        # reverify resolve buffer qua payload["_reverify_buffers"]
        self.assertIn("original:r1/original", seen["buffers"])
        row = next(r for r in res.rows if r["provenance"]["source"] == "recovery")
        self.assertEqual(row["provenance"]["candidate_id"], "rec-100")
        # R2/R5: rec-001 (verified Phase 08) và recovery rec-100 (verified
        # reverify) cùng đọc MỘT region với text mâu thuẫn ⇒
        # multiple_verified_conflict — recovery row review_required, không
        # phát hành verified mâu thuẫn; decision là thẩm quyền cuối.
        self.assertEqual(row["state"], "review_required")
        self.assertIn("decision_conflict", row["flags"])

    def test_reverify_unavailable_without_adapters_or_verify_fn(self):
        captured = {}
        rec_fn, _, recov_fn = full_fakes(captured)
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=rec_fn, recover_fn=recov_fn)
        # verify_fn=None + adapters=None ⇒ reverify=None (verify thật chạy gates)
        self.assertIsNone(captured["reverify"])
        self.assertTrue(any(e.code == "reverify_unavailable" for e in res.events))

    def test_recovery_review_candidate_not_a_row(self):
        cand = dict(REC_CAND, state="review_required")
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery((cand,)))
        self.assertTrue(all(r["provenance"]["source"] != "recovery"
                            for r in res.rows))

    def test_recovery_row_fields_and_flags(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery((REC_CAND,)))
        row = next(r for r in res.rows if r["provenance"]["source"] == "recovery")
        self.assertEqual(row["text"], "Recovered text")
        # R5: recovery đi qua decision engine — decision đã CHỌN ứng viên
        # recognition (rec-001 verified) ⇒ recovery inferred không được chọn,
        # không phát hành final: review_required + decision_not_selected.
        self.assertEqual(row["state"], "review_required")
        self.assertIn("decision_not_selected", row["flags"])
        self.assertEqual(row["provenance"]["decision"]["state"], "verified")
        self.assertIn("recovery_candidate", row["flags"])
        self.assertIn("heuristic_uncalibrated", row["flags"])
        self.assertEqual(row["provenance"]["method"], "variants")
        self.assertEqual(row["bbox"], (0.0, 0.0, 100.0, 30.0))  # crop r1


class VerifiedProtectionTests(unittest.TestCase):
    def test_verified_text_never_overwritten(self):
        ver = {"state": "success", "verifications": [
            {"rec_id": "rec-001", "status": "verified",
             "flags": ("low_alnum_ratio",), "proposals": ()}]}
        rec = make_recognized(texts={"original:r1": "!!! ~~~ ???"})
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: rec,
                      verify_fn=lambda *a, **k: ver,
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        row = res.rows[0]
        self.assertEqual(row["state"], "verified")          # KHÔNG downgrade
        self.assertEqual(row["text"], "!!! ~~~ ???")         # text bất biến
        self.assertIn("garbage_flagged_verified_kept", row["flags"])

    def test_inferred_garbage_downgraded_to_review(self):
        ver = {"state": "success", "verifications": [
            {"rec_id": "rec-001", "status": "inferred", "flags": (),
             "proposals": ()}]}
        rec = make_recognized(texts={"original:r1": "!!! ~~~ ???"})
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: rec,
                      verify_fn=lambda *a, **k: ver,
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        self.assertEqual(res.rows[0]["state"], "review_required")
        self.assertIn("low_alnum_ratio", res.rows[0]["flags"])

    def test_unresolved_verification_maps_review_required(self):
        ver = {"state": "success", "verifications": [
            {"rec_id": "rec-001", "status": "unresolved", "flags": (),
             "proposals": ()}]}
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: ver,
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        self.assertEqual(res.rows[0]["state"], "review_required")

    def test_proposals_preserved_not_applied(self):
        proposal = {"proposal_id": "p-001", "rec_id": "rec-001",
                    "before": "Hello world", "proposed_text": "Hello world",
                    "evidence": (), "gate": "dictionary",
                    "state_after": "inferred", "reason": "test"}
        ver = {"state": "success", "verifications": [
            {"rec_id": "rec-001", "status": "inferred", "flags": (),
             "proposals": (proposal,)}]}
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: ver,
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        row = res.rows[0]
        self.assertEqual(row["text"], "Hello world")          # nguyên văn
        self.assertEqual(len(row["alternatives"]), 1)
        self.assertEqual(row["alternatives"][0]["proposed_text"], "Hello world")

    def test_empty_text_row_flagged(self):
        rec = make_recognized(texts={"original:r1": "   "})
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: rec,
                      verify_fn=lambda *a, **k:
                      make_verified(statuses={"rec-001": "inferred"}),
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        row = res.rows[0]
        self.assertIn("empty_text", row["flags"])
        self.assertEqual(row["state"], "review_required")

    def test_duplicate_recovery_suppressed(self):
        dup = dict(REC_CAND, text="Hello world")  # trùng recognition r1
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery((dup,)))
        self.assertEqual(len(res.rows), 2)
        self.assertTrue(any(e.code == "recovery_duplicate_suppressed"
                            for e in res.events))


class CoordinateConsistencyTests(unittest.TestCase):
    def test_row_bbox_matches_prepared_crop(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        for r in res.rows:
            self.assertEqual(r["coordinate_space"], "image_pixels")
        self.assertEqual(res.rows[0]["bbox"], (0.0, 0.0, 100.0, 30.0))
        self.assertEqual(res.rows[1]["bbox"], (200.0, 0.0, 300.0, 30.0))

    def test_bbox_from_parts_when_no_crop(self):
        import numpy as np
        prepared = make_prepared()
        prepared["regions"]["original:r2"] = {
            "crop": None, "box": None, "parts": [
                np.array([[200, 0], [300, 0], [300, 30], [200, 30]],
                         dtype=float)], "status": "accepted"}
        res = run_ocr("dummy.png", prepared=prepared,
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        self.assertEqual(res.rows[1]["bbox"], (200.0, 0.0, 300.0, 30.0))

    def test_recovery_without_geometry_last(self):
        cand = dict(REC_CAND, region=None)
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery((cand,)))
        self.assertEqual(len(res.rows), 3)
        self.assertIsNone(res.rows[-1]["region"])
        self.assertEqual([r["order"] for r in res.rows], [0, 1, 2])


class LayoutOrderTests(unittest.TestCase):
    def _two_column_prep(self):
        prepared = make_prepared()
        prepared["regions"] = {
            "original:tl": {"crop": [0, 0, 100, 30], "parts": [], "box": None},
            "original:bl": {"crop": [0, 60, 100, 90], "parts": [], "box": None},
            "original:tr": {"crop": [300, 0, 400, 30], "parts": [], "box": None},
            "original:br": {"crop": [300, 60, 400, 90], "parts": [], "box": None},
        }
        rec = {"state": "success", "image_sha256": "sha-test", "frame_id": 0,
               "candidates": [], "regions": [], "report": {}}
        for i, (region, text) in enumerate(
                (("original:tl", "T1"), ("original:bl", "B1"),
                 ("original:tr", "T2"), ("original:br", "B2")), 1):
            rid = f"rec-{i:03d}"
            rec["candidates"].append({"rec_id": rid, "region": region,
                                      "engine": "e", "text": text,
                                      "confidence_raw": 0.9,
                                      "agreement_group": None,
                                      "variant_ref": f"{region}/original"})
            rec["regions"].append({"region": region, "status": "recognized",
                                   "consensus_id": rid})
        return prepared, rec

    def test_two_column_order_left_first(self):
        prepared, rec = self._two_column_prep()
        res = run_ocr("dummy.png", prepared=prepared,
                      recognize_fn=lambda *a, **k: rec,
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        layout = res.report["stages"]["layout"]
        self.assertEqual(layout["order_basis"], "columns_ltr")
        self.assertEqual(layout["columns"], 2)
        self.assertEqual([r["text"] for r in res.rows], ["T1", "B1", "T2", "B2"])

    def test_ambiguous_layout_flagged(self):
        prepared = make_prepared()
        prepared["regions"] = {
            "original:a": {"crop": [0, 0, 110, 40], "parts": [], "box": None},
            "original:b": {"crop": [230, 0, 340, 40], "parts": [], "box": None},
            "original:c": {"crop": [0, 60, 110, 100], "parts": [], "box": None},
            "original:d": {"crop": [230, 60, 340, 100], "parts": [], "box": None},
        }
        rec = {"state": "success", "image_sha256": "sha-test", "frame_id": 0,
               "candidates": [], "regions": [], "report": {}}
        for i, region in enumerate(("original:a", "original:b",
                                    "original:c", "original:d"), 1):
            rid = f"rec-{i:03d}"
            rec["candidates"].append({"rec_id": rid, "region": region,
                                      "engine": "e", "text": f"t{i}",
                                      "confidence_raw": 0.9,
                                      "agreement_group": None,
                                      "variant_ref": f"{region}/original"})
            rec["regions"].append({"region": region, "status": "recognized",
                                   "consensus_id": rid})
        res = run_ocr("dummy.png", prepared=prepared,
                      recognize_fn=lambda *a, **k: rec,
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        layout = res.report["stages"]["layout"]
        self.assertEqual(layout["order_basis"], "global_lines_yx")
        self.assertIn("columns_ambiguous_thin_or_weak_gap", layout["uncertainty"])
        self.assertIn("layout_uncalibrated(P12)", layout["uncertainty"])


class BoundaryTests(unittest.TestCase):
    def _fakes(self):
        return (lambda *a, **k: make_recognized(),
                lambda *a, **k: make_verified(),
                lambda *a, **k: make_recovery((REC_CAND,)))

    def test_cancel_before_recognition_aborted(self):
        rec_fn, ver_fn, recov_fn = self._fakes()
        res = run_ocr("dummy.png", prepared=make_prepared(), cancel=_Cancel(0),
                      recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        self.assertEqual(res.state, "aborted")
        self.assertEqual(res.rows, ())
        self.assertEqual(res.transitions[-1]["to"], "ABORTED")

    def test_cancel_midway_aborted_with_best_so_far(self):
        rec_fn, ver_fn, recov_fn = self._fakes()
        # boundary calls: 1=recognition, 2=verification, 3=recovery, 4=layout
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      cancel=_Cancel(after=2),
                      recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        self.assertEqual(res.state, "aborted")
        self.assertEqual(len(res.rows), 2)  # rows recognition best-so-far
        self.assertNotIn("RECOVERING", [t["to"] for t in res.transitions])

    def test_timeout_degraded_semantic_order(self):
        rec_fn, ver_fn, recov_fn = self._fakes()
        cfg = AeroConfig(total_time_budget_seconds=0.0)
        res = run_ocr("dummy.png", config=cfg, prepared=make_prepared(),
                      recognize_fn=rec_fn, verify_fn=ver_fn, recover_fn=recov_fn)
        self.assertEqual(res.state, "degraded")
        self.assertEqual(res.report["stages"]["verification"]["state"], "skipped")
        self.assertEqual(res.report["stages"]["recovery"]["state"], "skipped")
        layout = res.report["stages"]["layout"]
        self.assertEqual(layout["order_basis"], "fallback_semantic")
        self.assertIn("degraded_timeout_semantic_order", layout["uncertainty"])
        self.assertTrue(all(r["state"] == "observed" for r in res.rows))


class DeterminismTests(unittest.TestCase):
    def test_deterministic_rows_and_hashes(self):
        kwargs = dict(prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery((REC_CAND,)))
        first = run_ocr("dummy.png", **kwargs)
        again = first
        for _ in range(3):
            again = run_ocr("dummy.png", **{**kwargs,
                                            "prepared": make_prepared()})
            self.assertEqual([r["text"] for r in first.rows],
                             [r["text"] for r in again.rows])
            self.assertEqual(first.evidence_pack["hashes"],
                             again.evidence_pack["hashes"])
            self.assertEqual(len(first.transitions), len(again.transitions))

    def test_pack_hash_excludes_latency(self):
        # transitions_hash phải tất định kể cả khi latency_ms thay đổi
        from core.aero.regions.detection import sha256_json
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery((REC_CAND,)))
        projection = [{k: v for k, v in t.items() if k != "latency_ms"}
                      for t in res.transitions]
        tampered = [dict(t) for t in res.transitions]
        for t in tampered:
            t["latency_ms"] = (t.get("latency_ms") or 0.0) + 12345.678
        tampered_projection = [
            {k: v for k, v in t.items() if k != "latency_ms"} for t in tampered]
        self.assertEqual(sha256_json(projection), sha256_json(tampered_projection))
        self.assertEqual(sha256_json(projection),
                         res.evidence_pack["hashes"]["transitions_hash"])
        self.assertTrue(any("latency_ms" in t for t in res.transitions))

    def test_report_version_and_identity(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery())
        self.assertEqual(res.report["report_version"], CONTROLLER_VERSION)
        self.assertEqual(res.report["image_sha256"], "sha-test")
        self.assertEqual(res.evidence_pack["item_key"], "sha-test")
        self.assertEqual(res.evidence_pack["image_evidence"]["source_size"],
                         [400, 300])
        self.assertEqual(res.report["llm_calls_used"], 0)


class ImmutabilityTests(unittest.TestCase):
    def test_inputs_not_mutated(self):
        prepared = make_prepared()
        rec = make_recognized()
        ver = make_verified()
        recov = make_recovery((REC_CAND,))
        snapshots = copy.deepcopy({"prepared": prepared, "recognized": rec,
                                   "verified": ver, "recovery": recov})
        run_ocr("dummy.png", prepared=prepared,
                recognize_fn=lambda *a, **k: rec,
                verify_fn=lambda *a, **k: ver,
                recover_fn=lambda *a, **k: recov)
        self.assertEqual(prepared, snapshots["prepared"])
        self.assertEqual(rec, snapshots["recognized"])
        self.assertEqual(ver, snapshots["verified"])
        self.assertEqual(recov, snapshots["recovery"])

    def test_evidence_pack_metadata_only(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery((REC_CAND,)))
        pack = res.evidence_pack
        self.assertNotIn("final_rows", pack)  # không mang nội dung text
        self.assertIn("final_rows_meta", pack)
        self.assertIn("Amendment 7", pack["content_policy"])
        for meta in pack["final_rows_meta"]:
            self.assertNotIn("text", meta)
            self.assertTrue(meta["text_sha256"] or meta["has_text"] is False)

    def test_persist_content_includes_rows(self):
        cfg = AeroConfig(persist_content=True)
        res = run_ocr("dummy.png", config=cfg, prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery())
        self.assertIn("final_rows", res.evidence_pack)
        self.assertEqual(len(res.evidence_pack["final_rows"]),
                         len(res.rows))

    def test_level_cap_recorded_event(self):
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery())
        self.assertTrue(any(e.code == "level_cap_recorded" for e in res.events))
        self.assertEqual(res.report["level_cap"], "deep")

    def test_to_dict_serializable(self):
        import json
        res = run_ocr("dummy.png", prepared=make_prepared(),
                      recognize_fn=lambda *a, **k: make_recognized(),
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery((REC_CAND,)))
        text = json.dumps(res.to_dict(), ensure_ascii=False, default=list)
        self.assertIn(CONTROLLER_VERSION, text)


class UnreadableRegionTests(unittest.TestCase):
    def test_unreadable_region_not_a_row(self):
        rec = make_recognized()
        rec["regions"].append({"region": "original:r3", "status": "unreadable",
                               "consensus_id": None, "candidate_ids": (),
                               "review_required": True,
                               "reasons": ("engine_empty",)})
        prepared = make_prepared()
        prepared["regions"]["original:r3"] = {
            "crop": [0, 100, 100, 130], "parts": [], "box": None}
        res = run_ocr("dummy.png", prepared=prepared,
                      recognize_fn=lambda *a, **k: rec,
                      verify_fn=lambda *a, **k: make_verified(),
                      recover_fn=lambda *a, **k: make_recovery(),
                      options=ControllerOptions(run_recovery=False))
        self.assertEqual(len(res.rows), 2)
        self.assertTrue(all(r["region"] != "original:r3" for r in res.rows))
        # nhưng region vẫn tham gia layout (has_text=False)
        self.assertEqual(res.report["stages"]["layout"]["columns"], 1)


if __name__ == "__main__":
    unittest.main()