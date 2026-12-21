import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from core.aero.compat import RowMapper
from core.aero.quality.verify_stage import _focused_reread
from core.processing.ocr_review import (
    export_aero_content, export_aero_unresolved, filter_aero_filled,
)
from tests.test_aero_controller_full import (
    make_prepared, make_recognized, make_verified, make_recovery, run_ocr,
)


class PublicationTests(unittest.TestCase):
    def test_conflict_survives_low_confidence_and_is_not_indexed(self):
        r = make_recognized({"original:r1": "6300", "original:r2": "8300"})
        r["regions"] = r["regions"][:1]
        r["regions"][0]["candidate_ids"] = ("rec-001", "rec-002")
        r["candidates"][1].update(region="original:r1", engine="paddle_rec")
        for candidate in r["candidates"]:
            candidate["confidence_raw"] = .79
        v = make_verified({"rec-001": "verified", "rec-002": "verified"})
        result = run_ocr("dummy.png", prepared=make_prepared(),
                         recognize_fn=lambda *a, **k: r, verify_fn=lambda *a, **k: v,
                         recover_fn=lambda *a, **k: make_recovery(()))
        rows, dropped = RowMapper.map(result, minimum=.85, no_marks=False)
        self.assertEqual((len(rows), dropped), (1, 0))
        native = {"content": "native", "provenance": {"stage": "pdf_text"}}
        with TemporaryDirectory() as tmp:
            base = Path(tmp) / "silver_base.jsonl"
            filled = Path(tmp) / "silver_filled.jsonl"
            data = json.dumps(dict(chunks=rows + [native]))
            base.write_text(data)
            filled.write_text(data)
            filter_aero_filled(filled)
            self.assertEqual(json.loads(filled.read_text())["chunks"], [native])
            self.assertEqual(export_aero_content(base).read_text(), "")
            review = json.loads(export_aero_unresolved(base).read_text(encoding="utf8"))
            self.assertEqual({c["text"] for c in review["candidates"]}, {"6300", "8300"})

    def test_digit_needs_both_full_and_local_confirmation(self):
        import numpy as np
        pixels = np.full((20, 48), 255, dtype=np.uint8)
        for x in range(4, 48, 12):
            pixels[3:17, x:x+6] = 0
        cand = dict(text="6300", engine="a", rec_id="1")
        for digit, expected in [("8", None), ("6", "b")]:
            def read(c, image):
                text = digit if c["rec_id"].endswith(":digit") else "6300"
                return "b", SimpleNamespace(text=text)
            self.assertEqual(_focused_reread(cand, pixels, {"6300", "8300"}, read), expected)

    def test_decision_precedes_legacy_state_and_confidence(self):
        from core.aero.regions.dedup import suppress_duplicates
        from core.processing.ocr_review import is_aero_final
        self.assertFalse(is_aero_final({"state": "verified", "decision": {"state": "conflict"}}))
        self.assertFalse(is_aero_final({"state": "observed"}))
        self.assertTrue(is_aero_final({"state": "observed", "decision": {"state": "accepted"}}))
        rows = [dict(text="123", bbox=[0, 0, 40, 20], confidence_raw=score,
                     provenance={"decision": {"state": state}})
                for score, state in [(.99, "unresolved"), (.79, "verified")]]
        selected = suppress_duplicates(rows, .85)
        self.assertEqual([r["confidence_raw"] for r in selected], [.79])

    def test_search_deferred_numbers_stay_in_base_only(self):
        from contextlib import closing, redirect_stdout
        import io
        import sqlite3
        from pipeline.silver_transfer.search_silver import main
        cases = [("1880", "deferred"), ("HD100", "accepted"),
                 ("RAY NHÔM TRÊN", "verified"), ("A12", "conflict")]
        rows = [dict(text=text, confidence_raw=.95, bbox=[0, 0, 40, 20],
                     state=state, provenance={"decision": {"state": state}})
                for text, state in cases]
        chunks, _ = RowMapper.map(SimpleNamespace(rows=rows), minimum=.85, no_marks=False)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            raw.mkdir()
            base = root / "silver_base.jsonl"
            filled = root / "silver_filled.jsonl"
            base.write_text(json.dumps(dict(file_name="drawing.jpg", chunks=chunks)))
            filled.write_bytes(base.read_bytes())
            filter_aero_filled(filled)
            self.assertEqual(len(json.loads(base.read_text())["chunks"]), 4)
            self.assertEqual([json.loads(line)["content"] for line in
                              export_aero_content(base).read_text("utf8").splitlines()],
                             ["HD100", "RAY NHÔM TRÊN"])
            self.assertEqual(json.loads(export_aero_unresolved(base).read_text("utf8"))
                             ["candidates"][0]["text"], "A12")
            index = root / "search"
            with redirect_stdout(io.StringIO()):
                main(["build", "--silver", str(filled), "--raw-root", str(raw), "--out", str(index)])
            with closing(sqlite3.connect(index / "search.sqlite")) as db:
                for term, expected in [("HD100", 1), ("ray nhom tren", 1), ("1880", 0), ("A12", 0)]:
                    count = db.execute("SELECT COUNT(*) FROM text_fts WHERE content MATCH ?",
                                       (term,)).fetchone()[0]
                    self.assertEqual(count, expected, term)
