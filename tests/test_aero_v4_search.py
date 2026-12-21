"""Regression tests V4 search-oriented OCR (master prompt §2-§5).

Bao phủ: 4 state của decision engine (verified/searchable/unresolved/deferred),
hợp đồng export aero_final/aero_search/aero_unresolved, và tích hợp
aero_search.jsonl vào keyword index (tìm có/không dấu, fuzzy từ ngữ, exact
mã kỹ thuật, xếp hạng verified > searchable). Rollback V3.1 được giữ bằng
DecisionOptions(search_text_only=False) — trạng thái accepted trở lại.
"""
import io
import json
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from core.aero.decision.engine import DecisionOptions, decide_regions
from core.processing.ocr_review import (export_aero_content,
                                        export_aero_search,
                                        export_aero_unresolved)
from pipeline.silver_transfer import search_silver


def _cand(rid, engine, text, conf=0.9):
    return SimpleNamespace(rec_id=rid, region="r1", engine=engine, text=text,
                           agreement_group=None, variant_ref="original",
                           confidence_raw=conf, source="rec")


def _recognized(*cands):
    return SimpleNamespace(
        regions=[SimpleNamespace(region="r1", status="recognized",
                                 consensus_id=cands[0].rec_id)],
        candidates=cands, image_sha256="sha", frame_id=0)


def _verified_reread(rid):
    return SimpleNamespace(verifications=[
        SimpleNamespace(rec_id=rid, status="verified", flags=(),
                        evidence=())])


SEARCH = DecisionOptions(search_text_only=True)


class DecisionStateTests(unittest.TestCase):
    """V4 §2: verified | searchable | unresolved | deferred."""

    def _state(self, recognized, verified=None):
        res = decide_regions(recognized, verified, options=SEARCH)
        self.assertTrue(res.decisions)
        return res.decisions[0]

    def test_numbers_only_deferred(self):
        d = self._state(_recognized(_cand("c1", "vietocr_rec", "1880")))
        self.assertEqual(d.state, "deferred")

    def test_codes_with_letters_kept(self):
        d = self._state(_recognized(_cand("c1", "vietocr_rec", "HD100"),
                                    _cand("c2", "tesseract_rec", "HD100")))
        self.assertEqual(d.state, "verified")
        self.assertEqual(d.selected_text, "HD100")

    def test_single_engine_quality_searchable(self):
        d = self._state(_recognized(
            _cand("c1", "vietocr_rec", "LƯỚI NHỰA XẾP", 0.9)))
        self.assertEqual(d.state, "searchable")
        self.assertEqual(d.selected_text, "LƯỚI NHỰA XẾP")

    def test_single_engine_noise_unresolved(self):
        d = self._state(_recognized(
            _cand("c1", "tesseract_rec", "x", 0.9)))
        self.assertEqual(d.state, "unresolved")

    def test_two_engines_same_literal_verified(self):
        d = self._state(_recognized(
            _cand("c1", "vietocr_rec", "RAY NHÔM TRÊN"),
            _cand("c2", "paddle_rec", "RAY NHÔM TRÊN")))
        self.assertEqual(d.state, "verified")

    def test_two_engines_word_agreement_verified_clean_literal(self):
        # 2 engine độc lập đồng thuận từng từ (một bên thừa ký tự đầu dòng)
        # ⇒ verified; literal phát hành là biến thể sạch nhất quan sát được.
        d = self._state(_recognized(
            _cand("c1", "tesseract_rec", "-RAY NHÔM TRÊN"),
            _cand("c2", "vietocr_rec", "RAY NHÔM TRÊN")))
        self.assertEqual(d.state, "verified")
        self.assertEqual(d.selected_text, "RAY NHÔM TRÊN")

    def test_same_engine_variants_searchable(self):
        # Cùng MỘT engine đọc 2 biến thể cùng lớp fold (R4: không phải bằng
        # chứng độc lập) ⇒ searchable, không verified.
        d = self._state(_recognized(
            _cand("c1", "vietocr_rec", "-RAY NHÔM TRÊN", 0.8),
            _cand("c2", "vietocr_rec", "RAY NHÔM TRÊN", 0.9)))
        self.assertEqual(d.state, "searchable")
        self.assertEqual(d.selected_text, "RAY NHÔM TRÊN")

    def test_structural_conflict_unresolved(self):
        d = self._state(_recognized(
            _cand("c1", "tesseract_rec", "RAY NHÔM TRÊN"),
            _cand("c2", "paddle_rec", "RAY NHÔM DƯỚI")))
        self.assertEqual(d.state, "unresolved")

    def test_verified_reread_wins(self):
        d = self._state(_recognized(
            _cand("c1", "tesseract_rec", "RAY NHÔM TRÊN"),
            _cand("c2", "paddle_rec", "RAY NHÔM DƯỚI")),
            verified=_verified_reread("c1"))
        self.assertEqual(d.state, "verified")
        self.assertEqual(d.selected_text, "RAY NHÔM TRÊN")

    def test_rollback_mode_keeps_old_states(self):
        res = decide_regions(_recognized(
            _cand("c1", "vietocr_rec", "RAY NHÔM TRÊN"),
            _cand("c2", "paddle_rec", "RAY NHÔM TRÊN")),
            options=DecisionOptions())
        self.assertEqual(res.decisions[0].state, "accepted")


def _row(doc, chunks, file_name=None):
    rec = {"document_id": doc, "chunks": chunks}
    if file_name:
        rec["file_name"] = file_name
    return json.dumps(rec, ensure_ascii=False) + "\n"


def _chunk(content, state, decision=None, region="r1"):
    aero = {"state": state, "region": region, "evidence_ref": "c1"}
    if decision:
        aero["decision"] = decision
    return {"content": content,
            "provenance": {"stage": "ocr", "model": "vietocr_rec",
                           "confidence": 0.9, "bbox": (1, 2, 3, 4),
                           "aero": aero}}


class ExportTests(unittest.TestCase):
    def test_search_export_and_skip_rules(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "silver_base.jsonl"
            base.write_text(_row("doc1", [
                _chunk("THANH KÉO", "verified", {"state": "verified"}),
                _chunk("LƯỚI NHỰA XẾP", "searchable",
                       {"state": "searchable"}),
                _chunk("RAY NHÔM TRÊN", "review_required",
                       {"state": "unresolved", "reason": "x"}),
                _chunk("2460", "deferred", {"state": "deferred"}),
            ]), encoding="utf-8")
            entries = [json.loads(l) for l in
                       export_aero_search(base).read_text(
                           encoding="utf-8").splitlines()]
            self.assertEqual([e["state"] for e in entries],
                             ["verified", "searchable"])
            self.assertEqual(entries[0]["document_id"], "doc1")
            self.assertEqual(entries[0]["region_id"], "r1")
            self.assertEqual(
                [json.loads(l)["content"] for l in
                 export_aero_content(base).read_text(
                     encoding="utf-8").splitlines()],
                ["THANH KÉO"])
            rows = [json.loads(l) for l in
                    export_aero_unresolved(base).read_text(
                        encoding="utf-8").splitlines()]
            self.assertEqual([r["reason"] for r in rows], ["x"])


class SearchIndexTests(unittest.TestCase):
    """§4/§5: aero_search vào index thật — fold dấu, fuzzy từ, exact mã,
    verified xếp trên searchable khi khớp tương đương."""

    def _build(self, tmp, silver_rows, aero_entries):
        raw = Path(tmp) / "raw"
        raw.mkdir()
        silver = Path(tmp) / "silver.jsonl"
        silver.write_text("".join(silver_rows), encoding="utf-8")
        for line in silver_rows:
            name = json.loads(line).get("file_name")
            if name:
                (raw / Path(name).name).write_bytes(b"x")
        aero = Path(tmp) / "aero_search.jsonl"
        aero.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n"
                                for e in aero_entries), encoding="utf-8")
        out = Path(tmp) / "index"
        args = Namespace(raw_root=raw, silver=silver, out=out,
                         max_chars=20000, images=False, device="auto",
                         model="x", max_side=1536, aero_search=aero)
        search_silver.main_build(args)
        return out

    def _search(self, out, query):
        buf = io.StringIO()
        args = Namespace(index=out, mode="keyword", query=query, top=10,
                         query_image=None, device="auto")
        with redirect_stdout(buf):
            search_silver.main_search(args)
        return buf.getvalue()

    def test_ranking_verified_above_searchable(self):
        with TemporaryDirectory() as tmp:
            out = self._build(
                tmp,
                [_row("doc1", [_chunk("MUỖI", "verified")], "a1.jpg"),
                 _row("doc2", [_chunk("MUỖI", "verified")], "a2.jpg")],
                [{"document_id": "doc1", "region_id": "r1",
                  "content": "MUỖI", "state": "verified"},
                 {"document_id": "doc2", "region_id": "r1",
                  "content": "MUỖI", "state": "searchable"}])
            text = self._search(out, "muoi")
            self.assertIn("a1.jpg", text)
            self.assertLess(text.index("a1.jpg"), text.index("a2.jpg"))

    def test_diacritic_fold_fuzzy_and_exact_code(self):
        with TemporaryDirectory() as tmp:
            out = self._build(
                tmp,
                [_row("doc1", [_chunk("LƯỚI CHỐNG MUỖI", "verified")],
                      "a1.jpg"),
                 _row("doc2", [_chunk("HD100", "verified")], "a2.jpg"),
                 _row("doc3", [_chunk("HD101", "verified")], "a3.jpg")],
                [])
            (Path(tmp) / "raw" / "a1.jpg").write_bytes(b"x")
            (Path(tmp) / "raw" / "a2.jpg").write_bytes(b"x")
            (Path(tmp) / "raw" / "a3.jpg").write_bytes(b"x")
            hit = self._search(out, "muoi")          # không dấu tìm có dấu
            self.assertIn("a1.jpg", hit)
            hit = self._search(out, "muois")         # fuzzy từ thông thường
            self.assertIn("a1.jpg", hit)
            hit = self._search(out, "HD100")         # mã kỹ thuật exact
            self.assertIn("a2.jpg", hit)
            self.assertNotIn("a3.jpg", hit)