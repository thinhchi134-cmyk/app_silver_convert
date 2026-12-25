"""Scale + regression tests for the pdf_semantic upgrade (prompt #15).

Synthetic 100/500-page documents, 5-page tables, 150-row/20-column tables,
two contracts, p5→p95 references, pause/resume, retry-failed, offline VLM,
checkpoint invalidation, folder-context conflicts, JSONL shape and
photo-region reuse. Scripted VLMs keep the suite offline and fast — real
extraction quality is verified separately (never by mocks).
"""
from contextlib import contextmanager
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from silver_transfer.pdf_semantic import config as cfg
from silver_transfer.pdf_semantic.checkpoint import Checkpoint, PausedSignal
from silver_transfer.pdf_semantic.context_retriever import ContextRetriever
from silver_transfer.pdf_semantic.document_memory import DocumentMemory
from silver_transfer.pdf_semantic.evidence_gate import (critical_fields_for,
                                                        gate_facts,
                                                        scan_for_unverified)
from silver_transfer.pdf_semantic.pipeline import (_budget_summary,
                                                   _check_folder_conflicts,
                                                   _silver_record,
                                                   load_templates,
                                                   process_pdf)
from silver_transfer.pdf_semantic.reference_resolver import ReferenceResolver
from silver_transfer.pdf_semantic.table_merger import (TableMerger,
                                                       check_arithmetic,
                                                       parse_number,
                                                       table_to_text)
from silver_transfer.pdf_semantic.vlm import VlmError
from tests.test_pdf_semantic import FakeVlm, make_mixed_pdf


# --------------------------------------------------------------------------
# Synthetic fixtures + scripted VLMs
# --------------------------------------------------------------------------
def make_native_pdf(path: Path, page_count: int) -> Path:
    doc = pymupdf.open()
    for i in range(page_count):
        page = doc.new_page()
        page.insert_text((72, 90), f"BAO CAO THI CONG TRANG {i + 1}", fontsize=14)
        for y in range(140, 760, 26):
            page.insert_text((72, y),
                             f"Noi dung chi tiet trang {i + 1} dong {y} du an",
                             fontsize=11)
    doc.save(path)
    doc.close()
    return path


def make_scanned_pdf(path: Path, page_count: int) -> Path:
    """Every page is a full-page image scan → semantic VLM path."""
    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 595, 842))
    pix.set_rect(pix.irect, (238, 238, 232))
    for y in range(60, 800, 24):
        pix.set_rect(pymupdf.IRect(50, y, 540, y + 8), (70, 70, 70))
    for _ in range(page_count):
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(0, 0, 595, 842), pixmap=pix)
    doc.save(path)
    doc.close()
    return path


def fast_config(root: Path, **kw) -> cfg.PdfSemanticConfig:
    return cfg.PdfSemanticConfig(mode="FAST", cache_dir=root / "cache",
                                 work_dir=root / "work",
                                 pause_file=root / "pause.request", **kw)


@contextmanager
def patched_vlm(vlm):
    with patch("silver_transfer.pdf_semantic.pipeline.OllamaClient",
               lambda config: vlm):
        yield


class ScaleVlm:
    """Scripted template-aware VLM: one unique non-critical fact per page.

    The field is deliberately NON-critical: unique values per page must not
    trip the critical-field conflict scan in a scale run.
    """

    def __init__(self, config):
        self.config = config
        self.calls = 0
        templates = load_templates()
        template = templates.get("report") or templates.get("other")
        critical = set(template.get("critical_fields", []))
        fields = [f for f in (template.get("global_fields", [])
                              + template.get("section_fields", [])
                              + template.get("page_fields", []))
                  if f not in critical]
        self.field = fields[0] if fields else "report_type"

    def generate(self, model, prompt, schema, images=None, *, cache_key=None,
                 num_predict=None):
        self.calls += 1
        if "primary_category" in prompt:
            return {"primary_category": "report", "secondary_categories": [],
                    "evidence": "trang scan bao cao", "multiple_documents": False,
                    "structure_note": ""}
        if "Kiểm tra độc lập" in prompt:
            return {"verdicts": []}
        if "page_type: chọn một trong" in prompt:
            return {"page_type": "text", "regions": [], "summary": "",
                    "is_new_document_start": False}
        return {"fields": [{"field": self.field, "value": f"GT-{self.calls}",
                            "evidence": "chu tren trang scan",
                            "certainty": "clear"}],
                "tables": [],
                "page_summary": f"Tom tat noi dung trang so {self.calls}",
                "continues_previous": False, "section_title": "",
                "page_reading": ""}

    def available(self):
        return True

    def close(self):
        pass


class PausingVlm(ScaleVlm):
    """ScaleVlm that requests a pause after N generate calls."""

    def __init__(self, config, pause_file, pause_after):
        super().__init__(config)
        self.pause_file = pause_file
        self.pause_after = pause_after

    def generate(self, model, prompt, schema, images=None, *, cache_key=None,
                 num_predict=None):
        result = super().generate(model, prompt, schema, images=images,
                                  cache_key=cache_key, num_predict=num_predict)
        if self.calls >= self.pause_after and not self.pause_file.exists():
            self.pause_file.write_text("pause", encoding="utf-8")
        return result


class FailingVlm(ScaleVlm):
    """ScaleVlm whose #fail_at-th extraction call fails like an offline VLM."""

    def __init__(self, config, fail_at):
        super().__init__(config)
        self.fail_at = fail_at

    def generate(self, model, prompt, schema, images=None, *, cache_key=None,
                 num_predict=None):
        if "THÔNG TIN MỚI" in prompt and (self.calls + 1) == self.fail_at:
            self.calls += 1
            raise VlmError("mat ket noi mo phong")
        return super().generate(model, prompt, schema, images=images,
                                cache_key=cache_key, num_predict=num_predict)


class OfflineVlm:
    """A VLM that never answers (Ollama down)."""

    def __init__(self, config):
        self.config = config

    def generate(self, model, prompt, schema, images=None, *, cache_key=None,
                 num_predict=None):
        raise VlmError("ollama khong phan hoi")

    def available(self):
        return False

    def close(self):
        pass


# --------------------------------------------------------------------------
# Prompt #7: native-only PDFs never pay for a VLM overview; mixed keeps order
# --------------------------------------------------------------------------
class NativeOnlyTests(unittest.TestCase):
    def test_native_pdf_skips_vlm_overview(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_native_pdf(root / "native.pdf", 3)
            vlm = ScaleVlm(fast_config(root))
            with patched_vlm(vlm):
                result = process_pdf(pdf, fast_config(root))
            self.assertEqual(vlm.calls, 0)
            self.assertEqual(result.status, "SUCCESS")
            self.assertTrue(result.complete)
            native = [c for c in result.chunks
                      if c["provenance"].get("stage") == "pdf_text"]
            self.assertEqual(len(native), 3)
            self.assertTrue(any("BAO CAO THI CONG TRANG 2" in c["content"]
                                for c in native))
            self.assertEqual(result.metadata["pdf_semantic"]["page_types"]
                             ["native_text"], 3)


class MixedOrderTests(unittest.TestCase):
    def test_chunks_interleave_by_page_number(self):
        FakeVlm.calls.clear()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_mixed_pdf(root / "mixed.pdf")
            config = fast_config(root)
            with patched_vlm(FakeVlm(config)):
                result = process_pdf(pdf, config)
            pages = [c.get("page_number") or 0 for c in result.chunks]
            self.assertEqual(pages, sorted(pages))
            stages = {c["provenance"].get("stage") for c in result.chunks}
            self.assertIn("pdf_text", stages)
            self.assertIn("pdf_semantic", stages)
            sem_pages = [c["page_number"] for c in result.chunks
                         if c["provenance"].get("stage") == "pdf_semantic"]
            self.assertTrue(sem_pages, "cần chunk ngữ nghĩa từ trang scan")


# --------------------------------------------------------------------------
# Prompt #1: 100/500-page scale — the tail is never lost, budgets are marked
# --------------------------------------------------------------------------
class HundredPageTests(unittest.TestCase):
    def test_tail_page_survives_and_summary_is_marked(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "p100.pdf", 100)
            config = fast_config(root)
            vlm = ScaleVlm(config)
            with patched_vlm(vlm):
                result = process_pdf(pdf, config)
            self.assertEqual(result.status, "SUCCESS")
            self.assertTrue(result.complete)
            mem = DocumentMemory(result.memory_path)
            facts = mem.facts(limit=None)
            self.assertEqual(max(f["source_page"] for f in facts), 100)
            self.assertGreaterEqual(len(facts), 100)
            sections = mem.sections()
            self.assertTrue(sections)
            self.assertIn("tổng hợp một phần", sections[0]["summary"] or "")
            mem.close()
            chunk_text = " ".join(c["content"] for c in result.chunks)
            self.assertIn("Trang 100:", chunk_text)
            metrics = result.metadata["pdf_semantic"]["metrics"]
            self.assertEqual(metrics["total_pages"], 100)
            self.assertEqual(metrics["processed_pages"], 100)
            self.assertEqual(metrics["successful_pages"]
                             + metrics["review_pages"]
                             + metrics["blank_pages"], 100)
            self.assertEqual(metrics["failed_pages"], 0)


class FiveHundredPageTests(unittest.TestCase):
    def test_scale_metrics_and_fact_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "p500.pdf", 500)
            config = fast_config(root)
            vlm = ScaleVlm(config)
            with patched_vlm(vlm):
                result = process_pdf(pdf, config)
            metrics = result.metadata["pdf_semantic"]["metrics"]
            self.assertEqual(metrics["processed_pages"], 500)
            self.assertEqual(metrics["failed_pages"], 0)
            self.assertTrue(result.complete)
            mem = DocumentMemory(result.memory_path)
            pages = {f["source_page"] for f in mem.facts(limit=None)}
            self.assertGreaterEqual(len(pages), 500)
            mem.close()


# --------------------------------------------------------------------------
# Prompt #11: pause mid-document keeps partial output; resume finishes cheaply
# --------------------------------------------------------------------------
class PauseResumeTests(unittest.TestCase):
    def test_pause_midpoint_then_resume_finishes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "p30.pdf", 30)
            pause_file = root / "pause.request"
            config = fast_config(root)
            vlm1 = PausingVlm(config, pause_file, 40)
            with patched_vlm(vlm1):
                with self.assertRaises(PausedSignal) as caught:
                    process_pdf(pdf, config)
            partial = caught.exception.result
            self.assertIsNotNone(partial)
            # Review prompt #3: user pause là một trạng thái riêng, không còn
            # bị gộp vào PARTIAL.
            self.assertEqual(partial.status, "PAUSED")
            self.assertFalse(partial.complete)
            processed_first = len(partial.page_states)
            self.assertGreaterEqual(processed_first, 10)
            self.assertLessEqual(processed_first, 25)
            calls_first = vlm1.calls
            pause_file.unlink()
            vlm2 = ScaleVlm(fast_config(root))
            with patched_vlm(vlm2):
                result = process_pdf(pdf, fast_config(root))
            self.assertEqual(result.status, "SUCCESS")
            self.assertTrue(result.complete)
            self.assertEqual(len(result.page_states), 30)
            self.assertIn("resume từ checkpoint", result.detail)
            self.assertLess(vlm2.calls, calls_first)
            mem = DocumentMemory(result.memory_path)
            pages_with_facts = {f["source_page"] for f in mem.facts(limit=None)}
            self.assertEqual(pages_with_facts, set(range(1, 31)))
            mem.close()


class RetryFailedTests(unittest.TestCase):
    def test_retry_failed_reruns_only_failed_pages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "p10.pdf", 10)
            vlm1 = FailingVlm(fast_config(root), fail_at=5)  # page 2 extraction
            with patched_vlm(vlm1):
                run1 = process_pdf(pdf, fast_config(root))
            self.assertEqual(run1.status, "PARTIAL")
            self.assertFalse(run1.complete)
            self.assertEqual(run1.metadata["pdf_semantic"]["metrics"]
                             ["failed_pages"], 1)
            self.assertIn("1 trang lỗi", run1.detail)
            vlm2 = ScaleVlm(fast_config(root))
            with patched_vlm(vlm2):
                run2 = process_pdf(pdf, fast_config(root, retry_failed=True))
            self.assertEqual(run2.status, "SUCCESS")
            self.assertTrue(run2.complete)
            self.assertEqual(run2.metadata["pdf_semantic"]["metrics"]
                             ["failed_pages"], 0)
            self.assertLessEqual(vlm2.calls, 5)  # overview + page 2 only
            self.assertIn("resume từ checkpoint", run2.detail)


class VlmOfflineTests(unittest.TestCase):
    def test_offline_vlm_marks_document_failed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_scanned_pdf(root / "s3.pdf", 3)
            with patched_vlm(OfflineVlm(fast_config(root))):
                result = process_pdf(pdf, fast_config(root))
            self.assertEqual(result.status, "FAILED")
            self.assertFalse(result.complete)
            metrics = result.metadata["pdf_semantic"]["metrics"]
            self.assertEqual(metrics["failed_pages"], 3)
            self.assertIn("lỗi VLM", result.detail)


# --------------------------------------------------------------------------
# Prompt #5: multi-page tables, row provenance, no truncation, hard boundaries
# --------------------------------------------------------------------------
class TableScaleTests(unittest.TestCase):
    def _memory(self, root: Path) -> DocumentMemory:
        mem = DocumentMemory(root / "m.sqlite3")
        mem.open_document("d1", "sha", "p", 10)
        return mem

    @staticmethod
    def _boq_table(start: int, count: int) -> dict:
        cols = ["STT", "Hạng mục", "Đơn vị", "Khối lượng"]
        rows = [[str(start + i), f"Hạng mục {start + i}", "m3", str(10 + i)]
                for i in range(count)]
        return {"columns": cols, "header": cols, "rows": rows,
                "is_continuation": False, "table_kind": "boq", "note": ""}

    def test_five_page_table_joins_with_row_provenance(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = self._memory(root)
            merger = TableMerger(mem, "sec-001")
            for page in range(1, 6):
                merger.observe(page, [self._boq_table(1 + (page - 1) * 2, 2)],
                               section_id="sec-001")
            tables = merger.persist()
            self.assertEqual(len(tables), 1)
            table = tables[0]
            self.assertEqual((table["start_page"], table["end_page"]), (1, 5))
            self.assertEqual(len(table["rows"]), 10)
            self.assertEqual({r["page"] for r in table["rows"]},
                             {1, 2, 3, 4, 5})
            stored = mem.tables()
            self.assertEqual(len(stored), 1)
            rows = stored[0]["rows"]
            if isinstance(rows, str):
                rows = json.loads(rows)
            self.assertEqual({r["page"] for r in rows}, {1, 2, 3, 4, 5})
            mem.close()

    def test_150_rows_and_20_columns_never_truncated(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = self._memory(root)
            cols = [f"Cột {i}" for i in range(1, 21)]
            rows = [[str(i)] + [f"V{i}-{j}" for j in range(2, 21)]
                    for i in range(1, 151)]
            merger = TableMerger(mem, "sec-001")
            merger.observe(1, [{"columns": cols, "header": cols, "rows": rows,
                                "is_continuation": False, "table_kind": "",
                                "note": ""}], section_id="sec-001")
            table = merger.persist()[0]
            self.assertEqual(len(table["rows"]), 150)
            self.assertEqual(len(table["columns"]), 20)
            text = table_to_text(table)
            self.assertIn("V150-20", text)
            self.assertGreaterEqual(len(text.splitlines()), 151)
            preview = table_to_text(table, max_rows=10)
            self.assertIn("còn 140 hàng", preview)
            self.assertLess(len(preview.splitlines()), len(text.splitlines()))
            stored = mem.tables()
            stored_rows = stored[0]["rows"]
            if isinstance(stored_rows, str):
                stored_rows = json.loads(stored_rows)
            self.assertEqual(len(stored_rows), 150)
            mem.close()

    def test_cross_section_requires_explicit_continuation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = self._memory(root)
            mem.add_section("sec-A", "section", "Hợp đồng A", 1, 3)
            mem.add_section("sec-B", "section", "BOQ phần B", 4, 6)
            merger = TableMerger(mem, "sec-A")
            merger.observe(3, [self._boq_table(5, 1)], section_id="sec-A")
            merger.observe(4, [self._boq_table(6, 1)], section_id="sec-B")
            self.assertEqual(len(merger.persist()), 2)
            mem.close()

    def test_contract_wall_blocks_even_explicit_continuation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem = self._memory(root)
            mem.add_section("sec-A", "sub_document", "Hợp đồng A", 1, 3)
            mem.add_section("sec-B", "section", "BOQ", 4, 6)
            merger = TableMerger(mem, "sec-A")
            merger.observe(3, [self._boq_table(5, 1)], section_id="sec-A")
            continuation = self._boq_table(6, 1)
            continuation["is_continuation"] = True
            merger.observe(4, [continuation], section_id="sec-B")
            self.assertEqual(len(merger.persist()), 2)
            mem.close()


class ArithmeticAndNumberTests(unittest.TestCase):
    def test_parse_number_vn_en_formats(self):
        self.assertEqual(parse_number("1.234.567"), 1234567.0)
        self.assertEqual(parse_number("15,000,000,000"), 15000000000.0)
        self.assertEqual(parse_number("15.000.000.000 VND"), 15000000000.0)
        self.assertEqual(parse_number("1,234.56"), 1234.56)
        self.assertEqual(parse_number("1.234,56"), 1234.56)
        self.assertEqual(parse_number("12,5"), 12.5)
        self.assertEqual(parse_number("1.234"), 1234.0)
        self.assertEqual(parse_number("1.2345"), 1.2345)
        self.assertEqual(parse_number("-1.234"), -1234.0)
        self.assertIsNone(parse_number("abc"))

    def test_check_arithmetic_flags_only_never_corrects(self):
        table = {"columns": ["STT", "Hạng mục", "Khối lượng", "Đơn giá",
                             "Thành tiền"],
                 "rows": [
                     {"page": 1,
                      "cells": ["1", "Đào đất", "10", "100000", "1000000"],
                      "kind": "data"},
                     {"page": 2,
                      "cells": ["2", "Bê tông", "5", "200000", "9999999"],
                      "kind": "data"},
                     {"page": 2,
                      "cells": ["Tổng cộng", "", "", "", "10499999"],
                      "kind": "total"},
                 ]}
        issues = check_arithmetic(table)
        self.assertEqual(len(issues), 2)
        self.assertIn("p2", issues[0])
        self.assertIn("tổng cộng", issues[1])
        clean = {"columns": ["Khối lượng", "Đơn giá", "Thành tiền"],
                 "rows": [{"page": 1, "cells": ["10", "100000", "1000000"],
                           "kind": "data"}]}
        self.assertEqual(check_arithmetic(clean), [])


# --------------------------------------------------------------------------
# Prompt #4: evidence gate
# --------------------------------------------------------------------------
class EvidenceGateTests(unittest.TestCase):
    def test_gate_facts_splits_by_criticality_and_status(self):
        facts = [
            {"field": "contract_number", "value": "HD-01",
             "verification_status": "verified", "source_page": 1},
            {"field": "contract_value", "value": "15 tỷ",
             "verification_status": "pending", "source_page": 2},
            {"field": "contract_value", "value": "16 tỷ",
             "verification_status": "uncertain", "source_page": 3},
            {"field": "report_type", "value": "Báo cáo tháng",
             "verification_status": "pending", "source_page": 4},
            {"field": "report_type", "value": "X",
             "verification_status": "rejected", "source_page": 5},
            {"field": "contract_number", "value": None,
             "verification_status": "pending", "source_page": 6},
        ]
        critical = {"contract_number", "contract_value"}
        assertive, review = gate_facts(facts, critical)
        self.assertEqual([f["field"] for f in assertive],
                         ["contract_number", "report_type"])
        self.assertEqual([f["gate_reason"] for f in review],
                         ["pending", "uncertain", "rejected"])

    def test_scan_strips_page_refs_and_flags_unverified_numbers(self):
        text = "Giá trị 15.000.000.000 VND (trang 12) và dự kiến 20 tỷ."
        self.assertEqual(scan_for_unverified(text, {"15000000000"}), ["20"])
        self.assertEqual(scan_for_unverified("Xem trang 95.", {"95"}), [])

    def test_critical_fields_include_templates(self):
        fields = critical_fields_for(load_templates())
        self.assertIn("contract_number", fields)
        self.assertIn("project_name", fields)
        self.assertIn("report_number", fields)


# --------------------------------------------------------------------------
# Prompt #1: budgeted summaries are marked, never silently dropped
# --------------------------------------------------------------------------
class BudgetSummaryTests(unittest.TestCase):
    def test_overflow_is_marked(self):
        summary, skipped = _budget_summary(["nội dung trang " * 10] * 50, 500)
        self.assertGreater(skipped, 0)
        self.assertIn("tổng hợp một phần", summary)
        self.assertEqual(_budget_summary([], 100), ("", 0))
        # Hierarchical synthesis labels every kept page with its number.
        self.assertEqual(_budget_summary(["a", "b"], 100),
                         ("Trang 1: a Trang 2: b", 0))


# --------------------------------------------------------------------------
# Prompt #3: relevance context never leaks between two contracts
# --------------------------------------------------------------------------
class RetrieverScopeTests(unittest.TestCase):
    def test_two_contracts_do_not_share_values(self):
        with TemporaryDirectory() as tmp:
            mem = DocumentMemory(Path(tmp) / "m.sqlite3")
            mem.open_document("d1", "sha", "p", 200)
            mem.add_section("sec-A", "sub_document", "Hợp đồng A", 1, 50)
            mem.add_section("sec-B", "sub_document", "Hợp đồng B", 51, 100)
            mem.add_fact("contract_value", "15 tỷ VND", source_page=10,
                         scope="sub_document", scope_id="sec-A",
                         verification_status="verified")
            mem.add_fact("contract_value", "20 tỷ VND", source_page=60,
                         scope="sub_document", scope_id="sec-B",
                         verification_status="verified")
            r = ContextRetriever(mem)
            chain_b = [("document", "d1"), ("sub_document", "sec-B"),
                       ("page", 60)]
            values = [f["value"] for f in r.page_context(60, "", chain_b)]
            self.assertIn("20 tỷ VND", values)
            self.assertNotIn("15 tỷ VND", values)
            chain_a = [("document", "d1"), ("sub_document", "sec-A"),
                       ("page", 10)]
            values_a = [f["value"] for f in r.page_context(10, "", chain_a)]
            self.assertIn("15 tỷ VND", values_a)
            self.assertNotIn("20 tỷ VND", values_a)
            mem.close()


# --------------------------------------------------------------------------
# Prompt #6: references — direct page targets and second-pass resolution
# --------------------------------------------------------------------------
class ReferenceTests(unittest.TestCase):
    def test_direct_page_reference_resolves_inline(self):
        with TemporaryDirectory() as tmp:
            mem = DocumentMemory(Path(tmp) / "m.sqlite3")
            mem.open_document("d1", "sha", "p", 100)
            resolver = ReferenceResolver(mem, ContextRetriever(mem))
            out = resolver.process_page(
                5, "Chi tiết khối lượng: xem trang 95 để biết thêm.")
            direct = [o for o in out if o["pattern"] == "trang"]
            self.assertTrue(direct)
            self.assertEqual(direct[0]["status"], "resolved")
            self.assertEqual(direct[0]["page"], 95)
            mem.close()

    def test_pending_reference_resolves_after_pass(self):
        with TemporaryDirectory() as tmp:
            mem = DocumentMemory(Path(tmp) / "m.sqlite3")
            mem.open_document("d1", "sha", "p", 100)
            resolver = ReferenceResolver(mem, ContextRetriever(mem))
            resolver.process_page(6, "Áp dụng theo Phụ lục 03 ban hành kèm.")
            self.assertTrue(mem.references(status="pending"))
            self.assertEqual(resolver.resolve_pending(), 0)
            mem.add_section("sec-9", "section", "Phụ lục 03", 90, 95)
            self.assertEqual(resolver.resolve_pending(), 1)
            self.assertEqual(len(mem.references(status="resolved")), 1)
            mem.close()


# --------------------------------------------------------------------------
# Prompt #11: checkpoint invalidation + retry matrix
# --------------------------------------------------------------------------
class CheckpointTests(unittest.TestCase):
    def test_different_sha_or_fingerprint_resets_state(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ck1 = Checkpoint(root / "w", "a" * 64, {"mode": "FAST"}, 10)
            ck1.set_page(1, "EXTRACTED")
            ck2 = Checkpoint(root / "w", "b" * 64, {"mode": "FAST"}, 10)
            self.assertEqual(ck2.state["pages"], {})
            ck3 = Checkpoint(root / "w", "a" * 64, {"mode": "BALANCED"}, 10)
            self.assertEqual(ck3.state["pages"], {})
            ck4 = Checkpoint(root / "w", "a" * 64, {"mode": "FAST"}, 10)
            self.assertEqual(ck4.page_state(1), "EXTRACTED")

    def test_needs_processing_matrix(self):
        with TemporaryDirectory() as tmp:
            ck = Checkpoint(Path(tmp) / "w", "c" * 64, {"f": 1}, 10)
            ck.set_page(1, "EXTRACTED")
            ck.set_page(2, "FAILED")
            ck.set_page(3, "PARTIAL")
            ck.set_page(4, "REQUIRES_REVIEW")
            ck.set_page(5, "SKIPPED_BLANK")
            self.assertFalse(ck.needs_processing(1, False))
            self.assertFalse(ck.needs_processing(1, True))
            self.assertTrue(ck.needs_processing(2, False))   # FAILED always
            self.assertTrue(ck.needs_processing(2, True))
            self.assertFalse(ck.needs_processing(3, False))  # PARTIAL needs retry
            self.assertTrue(ck.needs_processing(3, True))
            self.assertFalse(ck.needs_processing(4, True))   # review stays done
            self.assertFalse(ck.needs_processing(5, False))
            self.assertTrue(ck.needs_processing(6, True))    # PENDING

    def test_cache_key_includes_context(self):
        c = cfg.PdfSemanticConfig()
        k1 = c.cache_key("s", 1, None, "r", "m", "p", "t", context="ctx-1")
        k2 = c.cache_key("s", 1, None, "r", "m", "p", "t", context="ctx-2")
        self.assertNotEqual(k1, k2)
        self.assertEqual(k1, c.cache_key("s", 1, None, "r", "m", "p", "t",
                                         context="ctx-1"))


# --------------------------------------------------------------------------
# Prompt #9: folder context vs document facts → conflict, never overwrite
# --------------------------------------------------------------------------
class FolderConflictTests(unittest.TestCase):
    def test_folder_context_vs_document_fact(self):
        with TemporaryDirectory() as tmp:
            mem = DocumentMemory(Path(tmp) / "m.sqlite3")
            mem.open_document("d1", "sha", "p", 10)
            mem.add_fact("project_name", "Dự án Hoa Binh", source_page=1,
                         verification_status="pending")
            _check_folder_conflicts(mem, {"project_name": "Dự án Hòa Bình"})
            self.assertEqual(len(mem.conflicts()), 1)
            self.assertTrue(mem.review_items())
            _check_folder_conflicts(mem, {"project_name": "Dự án Hoa Binh"})
            self.assertEqual(len(mem.conflicts()), 1)  # matching → no new conflict
            mem.close()


# --------------------------------------------------------------------------
# Prompt #13: JSONL record shape — no vectors, real provenance/tools
# --------------------------------------------------------------------------
class JsonlRecordTests(unittest.TestCase):
    def test_record_shape_without_vectors(self):
        FakeVlm.calls.clear()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_mixed_pdf(root / "mixed.pdf")
            config = fast_config(root)
            with patched_vlm(FakeVlm(config)):
                result = process_pdf(pdf, config)
            record = _silver_record(result, pdf, "a" * 64)
            parsed = json.loads(json.dumps(record, ensure_ascii=False))
            self.assertEqual(parsed["status"], result.status)
            self.assertEqual(parsed["page_count"], 6)
            for chunk in parsed["chunks"]:
                dumped = json.dumps(chunk, ensure_ascii=False).lower()
                self.assertNotIn("vector", dumped)
                prov = chunk.get("provenance") or {}
                if prov.get("stage") == "pdf_semantic":
                    self.assertIn("tools_used", prov)
                    self.assertIn("evidence_pages", prov)
            meta = parsed["metadata"]["pdf_semantic"]
            for key in ("sections", "metrics", "evidence_gate", "page_types",
                        "page_coverage", "conflicts", "pending_references"):
                self.assertIn(key, meta)
            self.assertEqual(parsed["processing"]["parser_name"], "pdf_semantic")


# --------------------------------------------------------------------------
# Prompt #8: photo regions reuse the v11 image pipeline (describe + caption)
# --------------------------------------------------------------------------
class PhotoRegionTests(unittest.TestCase):
    def test_photo_regions_reuse_image_pipeline(self):
        FakeVlm.calls.clear()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = make_mixed_pdf(root / "mixed.pdf")
            config = fast_config(root)

            def fake_layout(vlm, config_, image_b64, cache_key, current=None):
                return {"page_type": "mixed",
                        "regions": [{"region_type": "construction_photo",
                                     "bbox": [0.1, 0.1, 0.9, 0.6]}],
                        "summary": "", "is_new_document_start": False}

            def fake_caption(doc, page_number, regions, *, model, reviewer="",
                             dpi=144, context_hints=""):
                self.assertTrue(regions)
                return [{"region": "construction_photo",
                         "bbox": [0.1, 0.1, 0.9, 0.6],
                         "caption": "Khu vực trong ảnh có thể đang ở giai đoạn "
                                    "hoàn thiện phần thân.",
                         "phase": "hoàn thiện",
                         "category": "construction_site"}]

            with patched_vlm(FakeVlm(config)), \
                    patch("silver_transfer.pdf_semantic.pipeline.analyze_layout",
                          fake_layout), \
                    patch("silver_transfer.pdf_semantic.photo_pages."
                          "caption_photo_regions", fake_caption):
                result = process_pdf(pdf, config)
            mem = DocumentMemory(result.memory_path)
            photos = mem.facts(field="photo_description", limit=None)
            self.assertTrue(photos)
            self.assertTrue(all(p["source_type"] == "image_pipeline"
                                for p in photos))
            phases = mem.facts(field="construction_phase", limit=None)
            self.assertTrue(phases)
            self.assertEqual(phases[0]["value"], "hoàn thiện")
            mem.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)