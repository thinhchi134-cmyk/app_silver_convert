"""Phase 08 verify stage — orchestration tests (dict payload + fake reread).

Bao phủ: not_applicable/empty-text, verified CHỈ từ reread ảnh, agreement/
dictionary tối đa inferred, conflict→unresolved+vote review_required, protected
bị đụng→unresolved, reread gate từ chối→unresolved, NFC→inferred proposal,
garbage/suspicious→unresolved, llm_calls ép 0, bất biến input, deterministic,
object input thật (RecCandidate), CLI verify-replay.

Không engine thật, không ảnh, không LLM — mọi re-read inject qua `reread`.
"""
import copy
import json
import tempfile
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace

from core.aero.quality.verify_stage import verify_regions
from core.aero.quality.verification import (
    STATUS_INFERRED,
    STATUS_UNRESOLVED,
    STATUS_VERIFIED,
    VERIFY_VERSION,
    VerifyOptions,
)

SHA = "b" * 64


def cand(rec_id, engine, text, region="original:aa:1",
         variant="original:aa:1/original"):
    return {"rec_id": rec_id, "region": region, "engine": engine, "text": text,
            "variant_ref": variant, "agreement_group": None,
            "confidence_raw": 0.9}


def region(rec_id, region_key="original:aa:1", status="recognized"):
    return {"region": region_key, "status": status, "consensus_id": rec_id,
            "agreement_groups": {}, "review_required": False, "reasons": ()}


def payload(cands, state="success", sha=SHA, frame=0, regions=None):
    if regions is None:
        # Region summary của Phase 07 là MỘT dòng mỗi region (không mỗi candidate)
        # — consensus_id là rec_id candidate đầu tiên của region.
        first_by_region = {}
        for c in cands:
            first_by_region.setdefault(c["region"], c["rec_id"])
        regions = [region(rid, rk) for rk, rid in first_by_region.items()]
    return {"recognition_version": "aero-recognition-07", "state": state,
            "image_sha256": sha, "frame_id": frame,
            "candidates": cands, "regions": regions,
            "report": {}, "events": []}


def fake_reread(text, engine="tesseract_rec"):
    def reread(candidate, buffer):
        return engine, SimpleNamespace(text=text)
    return reread


def codes(result):
    return [e.code for e in result.events]


class NoCandidatesTests(unittest.TestCase):

    def test_not_applicable_when_no_candidates(self):
        res = verify_regions(payload([]), VerifyOptions())
        self.assertEqual(res.state, "not_applicable")
        self.assertEqual(res.verifications, ())
        self.assertIn("verify_no_candidates", codes(res))
        self.assertEqual(res.report.candidates_total, 0)

    def test_empty_text_skipped_no_synthesized_text(self):
        res = verify_regions(payload([cand("r1", "paddle_rec", "   ")]),
                             VerifyOptions())
        self.assertEqual(res.state, "not_applicable")
        self.assertIn("verify_empty_text_skipped", codes(res))
        self.assertEqual(res.verifications, ())

    def test_upstream_failed_propagates_not_masked(self):
        # Regression: file không tồn tại / không engine khả dụng → upstream
        # `failed` PHẢI được propagate, không bị verify ép về not_applicable.
        res = verify_regions(payload([], state="failed"), VerifyOptions())
        self.assertEqual(res.state, "failed")
        self.assertEqual(res.report.state, "failed")
        self.assertIn("verify_no_candidates", codes(res))
        self.assertEqual(res.report.candidates_total, 0)

    def test_upstream_not_applicable_stays_not_applicable(self):
        # EMF/vector (upstream not_applicable) → verify vẫn not_applicable.
        res = verify_regions(payload([], state="not_applicable"), VerifyOptions())
        self.assertEqual(res.state, "not_applicable")

    def test_upstream_partial_no_candidates_is_not_applicable(self):
        # upstream success/partial mà 0 candidate → not_applicable (đúng nghĩa
        # "không có chữ để verify"), KHÔNG phải failed.
        res = verify_regions(payload([], state="partial"), VerifyOptions())
        self.assertEqual(res.state, "not_applicable")


class VerifiedOnlyFromRereadTests(unittest.TestCase):

    def test_reread_match_verified(self):
        res = verify_regions(
            payload([cand("r1", "paddle_rec", "MẶT BẰNG")]), VerifyOptions(),
            reread=fake_reread("MẶT BẰNG"))
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_VERIFIED)
        self.assertIn("reread_confirmed", v.flags)
        self.assertTrue(any(e.kind == "reread_crop" and e.ref.startswith("tesseract_rec:")
                            for e in v.evidence))
        self.assertEqual(res.report.verified, 1)
        self.assertEqual(res.state, "success")

    def test_no_reread_cannot_verify(self):
        res = verify_regions(payload([cand("r1", "paddle_rec", "MẶT BẰNG")]),
                             VerifyOptions())
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_UNRESOLVED)
        self.assertIn("reread_unavailable", codes(res))
        self.assertEqual(res.report.verified, 0)
        self.assertEqual(res.state, "partial")

    def test_reread_returns_none_unresolved(self):
        res = verify_regions(
            payload([cand("r1", "paddle_rec", "MẶT BẰNG")]), VerifyOptions(),
            reread=lambda c, b: None)
        self.assertEqual(res.verifications[0].status, STATUS_UNRESOLVED)

    def test_reread_correction_passes_gates_verified(self):
        res = verify_regions(
            payload([cand("r1", "paddle_rec", "MẶT BẲNG")]), VerifyOptions(),
            reread=fake_reread("MẶT BẰNG"))
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_VERIFIED)
        verified = [p for p in v.proposals if p.state_after == STATUS_VERIFIED]
        self.assertTrue(verified)
        self.assertEqual(verified[0].proposed_text, "MẶT BẰNG")
        self.assertEqual(verified[0].gate, "check_diacritic")
        self.assertEqual(verified[0].before, "MẶT BẲNG")  # raw bất biến trong proposal

    def test_reread_rejected_digit_change(self):
        res = verify_regions(
            payload([cand("r1", "paddle_rec", "CỘT 250x250")]), VerifyOptions(),
            reread=fake_reread("CỘT 250x25O"))
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_UNRESOLVED)
        self.assertIn("reread_rejected", v.flags)
        rejected = [p for p in v.proposals if p.state_after == "review_required"]
        self.assertTrue(rejected)
        self.assertIn("Skeleton", rejected[0].gate)

    def test_protected_touched_demoted_even_with_image(self):
        res = verify_regions(
            payload([cand("r1", "paddle_rec", "VIỆT NAM 250x250")]), VerifyOptions(),
            reread=fake_reread("VIET NAM 250x250"))
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_UNRESOLVED)
        self.assertIn("protected_touched", v.flags)
        touched = [p for p in v.proposals if p.state_after == "review_required"]
        self.assertTrue(touched)
        self.assertEqual(touched[0].gate, "check_diacritic+protected_token")
        self.assertEqual(res.report.review_required, 1)


class AgreementDictionaryTests(unittest.TestCase):
    def test_default_never_reads_terms(self):
        from unittest.mock import patch
        with patch("core.aero.quality.verify_stage.load_terms", side_effect=AssertionError):
            result = verify_regions(payload([cand("r1", "paddle_rec", "TU VAN")]))
        self.assertFalse(result.report.dictionary_sources)
        self.assertFalse(result.verifications[0].proposals)

    def test_agreement_alone_is_inferred_not_verified(self):
        res = verify_regions(payload([
            cand("r1", "paddle_rec", "MẶT BẰNG"),
            cand("r2", "tesseract_rec", "MẶT BẰNG"),
        ]), VerifyOptions())
        self.assertTrue(all(v.status == STATUS_INFERRED for v in res.verifications))
        self.assertTrue(all("cross_engine_agreement" in v.flags for v in res.verifications))
        self.assertEqual(res.report.verified, 0)

    def test_dictionary_proposal_is_inferred(self):
        res = verify_regions(payload([cand("r1", "paddle_rec", "TU VAN")]),
                             VerifyOptions(enable_dictionary=True))
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_INFERRED)
        dict_props = [p for p in v.proposals if p.gate == "dictionary_skeleton"]
        self.assertTrue(dict_props)
        self.assertTrue(any(p.proposed_text == "TƯ VẤN" for p in dict_props))
        self.assertTrue(all(p.state_after == STATUS_INFERRED for p in dict_props))
        self.assertTrue(all(e.kind != "reread_crop" for e in v.evidence))


class ConflictTests(unittest.TestCase):

    def test_conflict_unresolved_with_vote_review_proposal(self):
        data = payload([
            cand("r1", "paddle_rec", "MẶT BẲNG"),
            cand("r2", "tesseract_rec", "MẶT BẰNG"),
        ])
        res = verify_regions(data, VerifyOptions())
        by_id = {v.rec_id: v for v in res.verifications}
        self.assertEqual(by_id["r1"].status, STATUS_UNRESOLVED)
        self.assertEqual(by_id["r2"].status, STATUS_UNRESOLVED)
        self.assertIn("candidate_conflict", by_id["r1"].flags)
        votes = [p for p in by_id["r1"].proposals if p.gate == "vote_skeleton"]
        self.assertTrue(votes)
        self.assertEqual(votes[0].proposed_text, "MẶT BẰNG")
        self.assertEqual(votes[0].state_after, "review_required")
        self.assertEqual(res.report.conflicts, 1)
        self.assertEqual(res.state, "partial")

    def test_conflict_blocks_verified_even_with_reread(self):
        data = payload([
            cand("r1", "paddle_rec", "MẶT BẲNG"),
            cand("r2", "tesseract_rec", "MẶT BẰNG"),
        ])
        res = verify_regions(data, VerifyOptions(), reread=fake_reread("MẶT BẰNG"))
        self.assertEqual(res.report.verified, 0)
        self.assertTrue(all(v.status == STATUS_UNRESOLVED for v in res.verifications))


class QualityFlagTests(unittest.TestCase):

    def test_nfc_non_nfc_gets_inferred_proposal(self):
        nfd = unicodedata.normalize("NFD", "MẶT BẰNG")
        res = verify_regions(payload([cand("r1", "paddle_rec", nfd)]), VerifyOptions())
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_INFERRED)
        self.assertIn("unicode_non_nfc", v.flags)
        nfc_props = [p for p in v.proposals if p.gate == "nfc_idempotent"]
        self.assertTrue(nfc_props)
        self.assertEqual(nfc_props[0].before, nfd)
        self.assertEqual(nfc_props[0].proposed_text, "MẶT BẰNG")
        self.assertIn("nfc_idempotent", res.report.gates_run)

    def test_garbage_unresolved(self):
        res = verify_regions(payload([cand("r1", "paddle_rec", "%%% ### !!!")]),
                             VerifyOptions())
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_UNRESOLVED)
        self.assertIn("low_alnum_ratio", v.flags)

    def test_suspicious_characters_unresolved(self):
        res = verify_regions(payload([cand("r1", "paddle_rec", "MẶT\u200bBẰNG")]),
                             VerifyOptions())
        v = res.verifications[0]
        self.assertEqual(v.status, STATUS_UNRESOLVED)
        self.assertIn("suspicious_characters", v.flags)

    def test_llm_calls_forced_zero(self):
        res = verify_regions(payload([cand("r1", "paddle_rec", "TU VAN")]),
                             VerifyOptions(llm_calls=5))
        self.assertIn("llm_semantic_deferred", codes(res))
        self.assertEqual(res.report.llm_calls_used, 0)


class InvariantsTests(unittest.TestCase):

    def test_input_payload_untouched(self):
        data = payload([cand("r1", "paddle_rec", "TU VAN"),
                        cand("r2", "paddle_rec", "MẶT BẲNG")])
        before = copy.deepcopy(data)
        verify_regions(data, VerifyOptions(), reread=fake_reread("MẶT BẰNG"))
        self.assertEqual(data, before)

    def test_deterministic_output(self):
        data = payload([cand("r1", "paddle_rec", "TU VAN"),
                        cand("r2", "paddle_rec", "MẶT BẲNG")])
        res1 = verify_regions(copy.deepcopy(data), VerifyOptions(enable_dictionary=True))
        res2 = verify_regions(copy.deepcopy(data), VerifyOptions(enable_dictionary=True))
        self.assertEqual(res1.to_dict(), res2.to_dict())
        ids1 = [p.proposal_id for v in res1.verifications for p in v.proposals]
        ids2 = [p.proposal_id for v in res2.verifications for p in v.proposals]
        self.assertEqual(ids1, ids2)
        self.assertTrue(ids1)

    def test_object_input_real_rec_candidate(self):
        from core.aero.recognizers.recognition import RecCandidate
        c = RecCandidate(rec_id="r1", region="original:aa:1", engine="paddle_rec",
                         model_card_version={}, text="MẶT BẰNG", confidence_raw=0.9,
                         confidence_calibrated=None,
                         alignment={"vs_best": None, "method": "m"},
                         agreement_group=None, variant_ref="original:aa:1/original",
                         language_hint=None)
        obj = SimpleNamespace(state="success", image_sha256=SHA, frame_id=0,
                              candidates=[c], regions=[], report=None, events=())
        res = verify_regions(obj, VerifyOptions(), reread=fake_reread("MẶT BẰNG"))
        self.assertEqual(res.verifications[0].status, STATUS_VERIFIED)
        self.assertEqual(res.verifications[0].before, "MẶT BẰNG")


class CliReplayTests(unittest.TestCase):

    def test_verify_replay_writes_payload(self):
        from tools.aero_verify import main
        data = payload([cand("r1", "paddle_rec", "TU VAN")])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "phase07.json"
            out = Path(tmp) / "phase08.json"
            src.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            rc = main(["verify-replay", str(src), "--out", str(out)])
            self.assertEqual(rc, 0)
            result = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(result["verification_version"], VERIFY_VERSION)
        self.assertIn("replay_note", result)
        self.assertTrue(result["verifications"])
        self.assertTrue(all(v["status"] != STATUS_VERIFIED
                            for v in result["verifications"]))
        self.assertEqual(result["report"]["llm_calls_used"], 0)


if __name__ == "__main__":
    unittest.main()
