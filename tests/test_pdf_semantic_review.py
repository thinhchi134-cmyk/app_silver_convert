"""Regression tests for the independent review fixes (pdf_semantic).

One test class pins each review requirement:

#1  Evidence gate covers generated free text — a fabricated number in a page
    summary or section title never reaches the searchable JSONL; the raw text
    stays in the audit file and a review item is recorded.
#2  The gate reads the FRESHEST fact state: values the conflict scan marked
    "conflicting" after the gate's earlier read can never re-enter assertive
    description/chunks from a stale snapshot.
#3  Status tiers — a clean fully-verified run is SUCCESS; PAUSED / PARTIAL /
    REQUIRES_REVIEW tiers are pinned by the pause/conflict/gate tests; any
    page left in REQUIRES_REVIEW state escalates the document status even
    without hard signals (user decision 25/12/2026).
#4  Scope is decided BEFORE extraction: the first page of contract B never
    sees contract A's values (layout flag path), and a document boundary
    discovered only AFTER extraction (the page's own title) triggers exactly
    one scope-corrected re-extraction whose first-pass facts are rejected.
#5  Hierarchical synthesis: a long section's summary keeps first AND last
    page (no head bias); description title sampling spans the document.
#7  Native table structure survives the text route (find_tables grids).
"""
from contextlib import contextmanager
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from silver_transfer.pdf_semantic.caption_builder import build_description
from silver_transfer.pdf_semantic.document_memory import DocumentMemory
from silver_transfer.pdf_semantic.pipeline import (_budget_summary, _silver_record,
                                                   process_pdf)
from tests.test_pdf_semantic_scale import fast_config, make_scanned_pdf


# --------------------------------------------------------------------------
# Fixtures + scripted VLM
# --------------------------------------------------------------------------
def make_native_table_pdf(path: Path) -> Path:
    """A native-text PDF page whose table is drawn with ruled lines."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 60), "BANG KHOI LUONG", fontsize=14)
    x0, y0, w, h = 72, 100, 420, 90
    for i in range(4):
        page.draw_line((x0, y0 + i * h / 3), (x0 + w, y0 + i * h / 3))
    for j in range(4):
        page.draw_line((x0 + j * w / 3, y0), (x0 + j * w / 3, y0 + h))
    cells = [["STT", "Hang muc", "Khoi luong"],
             ["1", "Dao dat", "100"],
             ["2", "Betong", "50"]]
    for i, row in enumerate(cells):
        for j, text in enumerate(row):
            page.insert_text((x0 + j * w / 3 + 6, y0 + i * h / 3 + 22),
                             text, fontsize=10)
    doc.save(path)
    doc.close()
    return path


class ScriptedVlm:
    """Scripted VLM: canned extraction plan, per-call layout flag, prompt log.

    Routes exactly like the real prompts: overview ("primary_category"),
    layout ("page_type: chọn một trong"), verification ("Kiểm tra độc lập")
    confirms every listed field, extraction ("THÔNG TIN MỚI") walks the plan.
    """

    def __init__(self, config, plan, layout_flag=None):
        self.config = config
        self.plan = plan
        self.layout_flag = layout_flag
        self.calls = 0
        self.prompts = []
        self.layout_calls = 0
        self.extraction_calls = 0

    def generate(self, model, prompt, schema, images=None, *, cache_key=None,
                 num_predict=None):
        self.calls += 1
        self.prompts.append(prompt)
        if "primary_category" in prompt:
            return {"primary_category": "contract", "secondary_categories": [],
                    "evidence": "trang bìa ghi HỢP ĐỒNG THI CÔNG",
                    "multiple_documents": False, "structure_note": ""}
        if "Kiểm tra độc lập" in prompt:
            fields = re.findall(r"^- (\w+) = ", prompt, re.M)
            return {"verdicts": [{"field": f, "verdict": "confirmed",
                                  "evidence": "nhìn thấy rõ trong ảnh"}
                                 for f in fields]}
        if "page_type: chọn một trong" in prompt:
            self.layout_calls += 1
            flag = bool(self.layout_flag(self.layout_calls)) if self.layout_flag \
                else False
            return {"page_type": "cover" if flag else "mixed", "regions": [],
                    "summary": "", "is_new_document_start": flag}
        self.extraction_calls += 1
        idx = min(self.extraction_calls - 1, len(self.plan) - 1)
        return self.plan[idx]

    def available(self):
        return True

    def close(self):
        pass


@contextmanager
def patched(vlm):
    with patch("silver_transfer.pdf_semantic.pipeline.OllamaClient",
               lambda config: vlm):
        yield


def extraction(fields, summary, title="", tables=None):
    return {"fields": fields, "tables": tables or [], "page_summary": summary,
            "continues_previous": False, "section_title": title,
            "page_reading": ""}


# --------------------------------------------------------------------------
# Review #1: generated free text passes the evidence gate
# --------------------------------------------------------------------------
class FabricatedTextGateTests(unittest.TestCase):
    def test_fabricated_number_in_page_summary_never_reaches_jsonl(self):
        plan = [extraction(
            [{"field": "warranty", "value": "12 tháng bảo hành",
              "evidence": "điều khoản ghi rõ thời hạn bảo hành",
              "certainty": "clear"}],
            "Giá trị 987654321 VND chưa có trong bất kỳ fact nào")]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "s1.pdf", 1)
            vlm = ScriptedVlm(fast_config(root), plan)
            with patched(vlm):
                result = process_pdf(pdf, fast_config(root))
            record = _silver_record(result, pdf, "a" * 64)
            text = json.dumps(record, ensure_ascii=False)
            # The fabricated number is nowhere in the searchable record.
            self.assertNotIn("987654321", text)
            # The summary was rebuilt from the page's assertive fact.
            self.assertIn("12 tháng bảo hành", text)
            # Raw text is preserved for audit, not for search.
            audit = (Path(result.work_dir) / "extractions.jsonl").read_text(
                encoding="utf-8")
            self.assertIn("987654321", audit)
            # A review item explains the substitution.
            mem = DocumentMemory(result.memory_path)
            reasons = [str(r.get("reason") or "") for r in mem.review_items()]
            self.assertTrue(any("page_summary chứa số không có bằng chứng"
                                in r for r in reasons))
            mem.close()
            metrics = result.metadata["pdf_semantic"]["metrics"]
            self.assertEqual(metrics["summaries_gated"], 1)
            self.assertTrue(result.requires_review)

    def test_fabricated_number_in_section_title_is_gated_in_output(self):
        plan = [extraction(
            [{"field": "warranty", "value": "24 tháng bảo hành",
              "evidence": "ghi ở điều khoản bảo hành", "certainty": "clear"}],
            "Trang bìa hợp đồng",
            title="Hợp đồng số 777.777.777")]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "s1.pdf", 1)
            vlm = ScriptedVlm(fast_config(root), plan)
            with patched(vlm):
                result = process_pdf(pdf, fast_config(root))
            text = json.dumps(_silver_record(result, pdf, "a" * 64),
                              ensure_ascii=False)
            self.assertNotIn("777777777", text)
            audit = (Path(result.work_dir) / "extractions.jsonl").read_text(
                encoding="utf-8")
            self.assertIn("777.777.777", audit)


# --------------------------------------------------------------------------
# Review #2: stale facts — the gate reads the freshest state
# --------------------------------------------------------------------------
class StaleConflictGateTests(unittest.TestCase):
    def test_conflicting_values_never_reach_assertive_output(self):
        values = ["15,000,000,000 VND", "20,000,000,000 VND",
                  "25,000,000,000 VND"]
        plan = [extraction(
            [{"field": "contract_value", "value": v,
              "evidence": "điều 4 ghi giá trị hợp đồng", "certainty": "clear"}],
            "Nội dung trang giá trị hợp đồng") for v in values]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "s3.pdf", 3)
            config = fast_config(root, verify_critical=True)
            vlm = ScriptedVlm(config, plan)
            with patched(vlm):
                result = process_pdf(pdf, config)
            searchable = result.description + " ".join(
                c["content"] for c in result.chunks)
            # First value survives; the conflicting ones never re-enter the
            # assertive output even though their facts were "verified" before
            # the conflict scan marked them.
            self.assertIn("15,000,000,000 VND", result.description)
            self.assertNotIn("20,000,000,000 VND", searchable)
            self.assertNotIn("25,000,000,000 VND", searchable)
            # Conflict recorded exactly once; statuses updated in memory.
            mem = DocumentMemory(result.memory_path)
            self.assertEqual(len(mem.conflicts()), 1)
            statuses = {}
            for fact in mem.facts(field="contract_value", limit=None):
                statuses[str(fact["value"])] = fact["verification_status"]
            self.assertEqual(statuses["15,000,000,000 VND"], "verified")
            self.assertEqual(statuses["20,000,000,000 VND"], "conflicting")
            self.assertEqual(statuses["25,000,000,000 VND"], "conflicting")
            mem.close()
            # Quality unproven → REQUIRES_REVIEW, extraction still complete.
            self.assertEqual(result.status, "REQUIRES_REVIEW")
            self.assertTrue(result.complete)


# --------------------------------------------------------------------------
# Review #3: status tiers — clean verified run is SUCCESS
# --------------------------------------------------------------------------
class StatusTierTests(unittest.TestCase):
    def test_clean_verified_run_is_success(self):
        plan = [extraction(
            [{"field": "contract_number", "value": "HD-2024-001",
              "evidence": "số hợp đồng ghi góc trên trang", "certainty": "clear"},
             {"field": "contract_value", "value": "15,000,000,000 VND",
              "evidence": "điều 4 ghi giá trị hợp đồng", "certainty": "clear"}],
            "Hợp đồng thi công kèm bảng khối lượng")]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "s1.pdf", 1)
            config = fast_config(root, verify_critical=True)
            vlm = ScriptedVlm(config, plan)
            with patched(vlm):
                result = process_pdf(pdf, config)
            self.assertEqual(result.status, "SUCCESS")
            self.assertTrue(result.complete)
            self.assertFalse(result.requires_review)
            self.assertIn("HD-2024-001", result.description)

    def test_page_review_escalates_document_status(self):
        # Quyết định user 25/12/2026: chỉ cần MỘT trang ở trạng thái
        # REQUIRES_REVIEW là status tài liệu leo thang, kể khi không có tín
        # hiệu cứng nào (gate, conflicts, giá trị bị từ chối).
        plan = [extraction(
            [{"field": "vat", "value": "10%",
              "evidence": "thuế suất ghi góc trang bìa", "certainty": "unclear"}],
            "Trang bìa hợp đồng kèm ghi chú thuế suất")]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "s1.pdf", 1)
            config = fast_config(root)  # no-verify: vat không thuộc critical
            vlm = ScriptedVlm(config, plan)
            with patched(vlm):
                result = process_pdf(pdf, config)
            self.assertEqual(result.page_states["1"]["state"], "REQUIRES_REVIEW")
            metrics = result.metadata["pdf_semantic"]["metrics"]
            self.assertEqual(metrics["unverified_critical_facts"], 0)
            self.assertEqual(metrics["conflicts"], 0)
            self.assertEqual(result.status, "REQUIRES_REVIEW")
            self.assertTrue(result.complete)
            self.assertTrue(result.requires_review)
            self.assertIn("trang có dữ liệu cần xem lại", result.detail)


# --------------------------------------------------------------------------
# Review #4: scope decided BEFORE extraction + corrected re-extraction
# --------------------------------------------------------------------------
class TwoContractLeakTests(unittest.TestCase):
    def test_contract_b_first_page_prompt_has_no_contract_a_values(self):
        resp_a = extraction(
            [{"field": "contract_number", "value": "HD-A-111",
              "evidence": "số hợp đồng A ghi góc trang", "certainty": "clear"},
             {"field": "contract_value", "value": "111,111,111 VND",
              "evidence": "điều 1 hợp đồng A", "certainty": "clear"}],
            "Hợp đồng A phần mở đầu")
        resp_b = extraction(
            [{"field": "contract_number", "value": "HD-B-222",
              "evidence": "số hợp đồng B ghi góc trang", "certainty": "clear"},
             {"field": "contract_value", "value": "222,222,222 VND",
              "evidence": "điều 1 hợp đồng B", "certainty": "clear"}],
            "Hợp đồng B phần mở đầu", title="Hợp đồng số 2024-B")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "s2.pdf", 2)
            config = fast_config(root)
            # Layout flags a NEW DOCUMENT on the second page.
            vlm = ScriptedVlm(config, [resp_a, resp_b],
                              layout_flag=lambda i: i == 2)
            with patched(vlm):
                result = process_pdf(pdf, config)
            extr_prompts = [p for p in vlm.prompts if "THÔNG TIN MỚI" in p]
            self.assertEqual(len(extr_prompts), 2)  # no re-extract needed
            # Contract B's first-page prompt carries NO trace of contract A.
            self.assertNotIn("HD-A-111", extr_prompts[1])
            self.assertNotIn("111,111,111", extr_prompts[1])
            # Facts of the two contracts live in different carrier scopes.
            mem = DocumentMemory(result.memory_path)
            scopes = {str(f["value"]): str(f["scope_id"])
                      for f in mem.facts(field="contract_number", limit=None)}
            self.assertEqual(len(set(scopes.values())), 2)
            self.assertEqual(len(mem.sections()), 2)
            mem.close()


class PostBoundaryReextractTests(unittest.TestCase):
    def test_new_document_title_triggers_corrected_reextract(self):
        resp_p1 = extraction(
            [{"field": "contract_value", "value": "333,333,333 VND",
              "evidence": "điều 1 tài liệu đầu", "certainty": "clear"}],
            "Nội dung tài liệu đầu")
        resp_wrong = extraction(
            [{"field": "contract_value", "value": "555,555,555 VND",
              "evidence": "bản nháp sai scope", "certainty": "clear"}],
            "Nội dung tài liệu sau", title="Hợp đồng số 2024-B")
        resp_right = extraction(
            [{"field": "contract_value", "value": "444,444,444 VND",
              "evidence": "trích xuất lại đúng scope", "certainty": "clear"}],
            "Nội dung tài liệu sau", title="Hợp đồng số 2024-B")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "s3.pdf", 2)
            config = fast_config(root)
            vlm = ScriptedVlm(config, [resp_p1, resp_wrong, resp_right])
            with patched(vlm):
                result = process_pdf(pdf, config)
            metrics = result.metadata["pdf_semantic"]["metrics"]
            self.assertEqual(metrics["reextractions"], 1)
            mem = DocumentMemory(result.memory_path)
            by_value = {str(f["value"]): f
                        for f in mem.facts(field="contract_value", limit=None)}
            # The wrong-scope first pass is rejected with an explanation.
            self.assertEqual(by_value["555,555,555 VND"]["verification_status"],
                             "rejected")
            self.assertIn("re-extract", by_value["555,555,555 VND"]["evidence"])
            # The corrected scope's fact was ingested.
            self.assertIn("444,444,444 VND", by_value)
            self.assertEqual(len(mem.sections()), 2)
            mem.close()


# --------------------------------------------------------------------------
# Review #5: hierarchical synthesis — no head bias
# --------------------------------------------------------------------------
class HierarchicalSynthesisTests(unittest.TestCase):
    def test_long_section_summary_keeps_first_and_last_page(self):
        texts = [f"Nội dung chi tiết trang {i}. " * 20 for i in range(1, 41)]
        summary, skipped = _budget_summary(texts, 1500,
                                           pages=list(range(1, 41)))
        self.assertGreater(skipped, 0)
        self.assertIn("Trang 1:", summary)     # head participates
        self.assertIn("Trang 40:", summary)    # tail participates too
        self.assertIn("tổng hợp một phần", summary)
        self.assertLessEqual(len(summary), 1500)

    def test_description_title_sampling_spans_the_document(self):
        # Zero-padded, suffixed titles so no sample can be a substring of
        # another (assertNotIn stays meaningful).
        sections = [{"section_id": f"s{i}", "title": f"Phần-{i:02d}-cuối",
                     "start_page": i, "end_page": i} for i in range(1, 21)]
        desc = build_description("report", [], sections, {}, [], 0)
        self.assertIn("Phần-01-cuối", desc)   # first
        self.assertIn("Phần-20-cuối", desc)   # last — never head-only
        self.assertNotIn("Phần-02-cuối", desc)  # head bias removed


# --------------------------------------------------------------------------
# Review #7: native table structure survives the text route
# --------------------------------------------------------------------------
class NativeTableStructureTests(unittest.TestCase):
    def test_native_table_grid_is_preserved_in_chunk(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_native_table_pdf(root / "native_table.pdf")
            config = fast_config(root)
            vlm = ScriptedVlm(config, [])  # native-only: VLM never called
            with patched(vlm):
                result = process_pdf(pdf, config)
            self.assertEqual(vlm.calls, 0)
            self.assertEqual(result.status, "SUCCESS")
            table_chunks = [c for c in result.chunks
                            if c["provenance"].get("has_tables")]
            self.assertTrue(table_chunks)
            content = table_chunks[0]["content"]
            self.assertIn("[Bảng biểu — giữ cấu trúc dòng/cột]", content)
            self.assertIn(" | ", content)
            self.assertIn("Dao dat", content)
            self.assertTrue(table_chunks[0]["provenance"]["table_count"] >= 1)


if __name__ == "__main__":
    unittest.main()