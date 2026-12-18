import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core.ai.semantic_review import SemanticReviewer, collect_candidates, review_silver


def _record(name, *contents, file_path=None):
    return {"document_id": "doc-" + name, "version_id": "ver-" + name,
            "file_path": file_path or f"proj/{name}", "file_name": name, "status": "PARTIAL",
            "chunks": [{"chunk_no": index + 1, "section_title": "", "content": content,
                        "provenance": {"stage": "ocr"}}
                       for index, content in enumerate(contents)]}


def _write_jsonl(path, records):
    with path.open("w", encoding="utf8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


class FakeClient:
    """Trả lời lần lượt các đáp án schema xếp hạng ứng viên."""

    def __init__(self, *answers):
        self.model = "fake-model"
        self.answers = list(answers)
        self.payloads = []

    def request(self, path, payload, timeout=None):
        if not self.answers:
            raise OSError("fake llm down")
        return {"message": {"content": json.dumps(self.answers.pop(0), ensure_ascii=False)}}


def _rank(*rows, reason="ok"):
    return {"choices": [{"token": token, "choice": choice, "confidence": confidence}
                        for token, choice, confidence in rows],
            "reason": reason}


def _common_corpus():
    """Ba chunk phổ biến để PHÒNG trở thành token common trong lexicon."""
    return [_record("c1.jpg", "PHÒNG KHÁCH"), _record("c2.jpg", "PHÒNG NGỦ"),
            _record("c3.jpg", "PHÒNG KHÁCH 2")]


class SemanticReviewTests(unittest.TestCase):
    def run_review(self, folder, records, answers, *, audit=None, corrections=None, **kwargs):
        silver = Path(folder) / "silver.jsonl"
        _write_jsonl(silver, records)
        audit_path = corrections_path = None
        if audit is not None:
            audit_path = Path(folder) / "llm_audit.jsonl"
            _write_jsonl(audit_path, audit)
        if corrections is not None:
            corrections_path = Path(folder) / "text_corrections.json"
            corrections_path.write_text(json.dumps({"records": corrections}), encoding="utf8")
        output = Path(folder) / "copy.jsonl"
        with patch.object(SemanticReviewer, "_ensure_client", return_value=FakeClient(*answers)):
            summary = review_silver(silver, audit_path=audit_path,
                                    corrections_path=corrections_path,
                                    out=output, **kwargs)
        return summary, _read_jsonl(output)

    def test_applied_choice_rewrites_token_and_keeps_original(self):
        with TemporaryDirectory() as folder:
            records = _common_corpus() + [_record("a.jpg", "PPHÒNG NGỦ")]
            summary, rows = self.run_review(
                folder, records, [_rank(("PPHÒNG", 1, "high"))],
                audit=[{"state": "edge", "before": "PPHÒNG NGỦ"}])
            self.assertEqual(summary["applied_chunks"], 1)
            self.assertEqual(summary["candidate_chunks"], 1)
            chunk = rows[3]["chunks"][0]
            self.assertEqual(chunk["content"], "PHÒNG NGỦ")
            self.assertEqual(chunk["semantic_review"]["original"], "PPHÒNG NGỦ")
            self.assertEqual(chunk["semantic_review"]["method"], "constrained")
            self.assertEqual(chunk["semantic_review"]["corrections"],
                             [{"token": "PPHÒNG", "to": "PHÒNG", "dist": 1, "count": 3}])

    def test_choice_zero_keeps_token(self):
        with TemporaryDirectory() as folder:
            records = _common_corpus() + [_record("a.jpg", "PPHÒNG NGỦ")]
            summary, rows = self.run_review(
                folder, records, [_rank(("PPHÒNG", 0, "high"))],
                audit=[{"state": "edge", "before": "PPHÒNG NGỦ"}])
            self.assertEqual(summary["kept"], 1)
            self.assertEqual(rows[3]["chunks"][0]["content"], "PPHÒNG NGỦ")
            self.assertNotIn("semantic_review", rows[3]["chunks"][0])

    def test_choice_outside_table_is_grounding_failed(self):
        with TemporaryDirectory() as folder:
            records = _common_corpus() + [_record("a.jpg", "PPHÒNG NGỦ")]
            summary, rows = self.run_review(
                folder, records, [_rank(("PPHÒNG", 9, "high"))],
                audit=[{"state": "edge", "before": "PPHÒNG NGỦ"}])
            self.assertEqual(summary["grounding_failed"], 1)
            self.assertEqual(rows[3]["chunks"][0]["content"], "PPHÒNG NGỦ")

    def test_low_confidence_is_not_applied(self):
        with TemporaryDirectory() as folder:
            records = _common_corpus() + [_record("a.jpg", "PPHÒNG NGỦ")]
            summary, rows = self.run_review(
                folder, records, [_rank(("PPHÒNG", 1, "medium"))],
                audit=[{"state": "edge", "before": "PPHÒNG NGỦ"}])
            self.assertEqual(summary["kept_low_confidence"], 1)
            self.assertEqual(rows[3]["chunks"][0]["content"], "PPHÒNG NGỦ")

    def test_digit_tokens_never_targets(self):
        with TemporaryDirectory() as folder:
            records = [_record("c1.jpg", "2460"), _record("c2.jpg", "2460"),
                       _record("c3.jpg", "2460"), _record("a.jpg", "2465")]
            summary, rows = self.run_review(
                folder, records, [],
                audit=[{"state": "edge", "before": "2465"}])
            self.assertEqual(summary["llm_calls"], 0)
            self.assertEqual(summary["kept"], 1)
            self.assertEqual(rows[3]["chunks"][0]["content"], "2465")

    def test_no_candidates_means_no_llm_call(self):
        with TemporaryDirectory() as folder:
            records = [_record("c1.jpg", "LƯỚI NHỰA XẾP"), _record("c2.jpg", "LƯỚI NHỰA XẾP"),
                       _record("c3.jpg", "LƯỚI NHỰA XẾP"),
                       _record("a.jpg", "ZQX WRT QQQ")]
            summary, rows = self.run_review(
                folder, records, [],
                audit=[{"state": "edge", "before": "ZQX WRT QQQ"}])
            self.assertEqual(summary["llm_calls"], 0)
            self.assertEqual(summary["kept"], 1)
            self.assertEqual(rows[3]["chunks"][0]["content"], "ZQX WRT QQQ")

    def test_context_picks_among_equal_distance_ties(self):
        with TemporaryDirectory() as folder:
            records = [_record("c1.jpg", "LƯỚI NHỰA 1"), _record("c2.jpg", "LƯỚI NHỰA 2"),
                       _record("c3.jpg", "LƯỚI NHỰA 3"), _record("c4.jpg", "CUỐN XUỐNG"),
                       _record("c5.jpg", "CUỐN DỌC"), _record("c6.jpg", "CUỐN TỰ ĐỘNG"),
                       _record("c7.jpg", "DƯỚI SÀN"), _record("c8.jpg", "DƯỚI TRẦN"),
                       _record("c9.jpg", "DƯỚI MÁI"), _record("a.jpg", "CỬA TỰ CƯỚI")]
            summary, rows = self.run_review(
                folder, records, [_rank(("CƯỚI", 1, "high"))],
                audit=[{"state": "edge", "before": "CỬA TỰ CƯỚI"}])
            self.assertEqual(summary["applied_chunks"], 1)
            chunk = rows[9]["chunks"][0]
            self.assertEqual(chunk["content"], "CỬA TỰ CUỐN")
            self.assertEqual(chunk["semantic_review"]["corrections"][0]["to"], "CUỐN")

    def test_limit_caps_llm_calls(self):
        with TemporaryDirectory() as folder:
            records = _common_corpus() + [_record("a.jpg", "PPHÒNG A"),
                                          _record("b.jpg", "PPHÒNG B")]
            summary, _ = self.run_review(
                folder, records, [_rank(("PPHÒNG", 1, "high"))],
                audit=[{"state": "edge", "before": "PPHÒNG A"},
                       {"state": "edge", "before": "PPHÒNG B"}],
                limit=1)
            self.assertEqual(summary["llm_calls"], 1)
            self.assertEqual(summary["skipped"], 1)

    def test_manual_review_candidate_without_targets_keeps(self):
        with TemporaryDirectory() as folder:
            record = _record("d.jpg", "MẶT BẰNG HIỆN TRẠNG")
            summary, rows = self.run_review(
                folder, [record], [],
                corrections=[{"document_id": record["document_id"],
                              "version_id": record["version_id"], "chunk_no": 0,
                              "raw": "MẶT BẰNG HIỆN TRẠNG",
                              "decision": "construction_term_suggestions_manual_review"}])
            self.assertEqual(summary["candidate_chunks"], 1)
            self.assertEqual(summary["llm_calls"], 0)
            self.assertEqual(summary["kept"], 1)

    def test_replacement_matches_token_case(self):
        with TemporaryDirectory() as folder:
            records = [_record("c1.jpg", "phòng khách"), _record("c2.jpg", "phòng ngủ"),
                       _record("c3.jpg", "phòng khách 2"), _record("a.jpg", "PPHÒNG NGỦ")]
            summary, rows = self.run_review(
                folder, records, [_rank(("PPHÒNG", 1, "high"))],
                audit=[{"state": "edge", "before": "PPHÒNG NGỦ"}])
            self.assertEqual(summary["applied_chunks"], 1)
            self.assertEqual(rows[3]["chunks"][0]["content"], "PHÒNG NGỦ")

    def test_collect_candidates_ignores_clean_chunks(self):
        with TemporaryDirectory() as folder:
            silver = Path(folder) / "silver.jsonl"
            _write_jsonl(silver, [_record("f.jpg", "MẶT BẰNG HIỆN TRẠNG")])
            audit_path = Path(folder) / "llm_audit.jsonl"
            _write_jsonl(audit_path, [{"state": "edge", "before": "MẶT BẰNG SAI"}])
            self.assertEqual(collect_candidates(silver, audit_path), {})


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


if __name__ == "__main__":
    unittest.main()