"""Tests for the pdf_semantic package: classifier, memory, inheritance,
table merging, references, checkpoint, captioning, and a mocked-VLM
integration run over a synthetic mixed PDF (native/blank/scanned/rotated/
vector pages) plus pause-resume behaviour."""
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from silver_transfer.pdf_semantic import config as cfg
from silver_transfer.pdf_semantic.checkpoint import (Checkpoint, PausedSignal,
                                                     pause_requested)
from silver_transfer.pdf_semantic.classifier import analyze_page, classify_page
from silver_transfer.pdf_semantic.document_memory import DocumentMemory
from silver_transfer.pdf_semantic.inheritance import InheritanceEngine, rule_for
from silver_transfer.pdf_semantic.page_router import route
from silver_transfer.pdf_semantic.pipeline import (CATEGORIES, ProcessResult,
                                                   TEMPLATE_DIR, load_template,
                                                   load_templates, process_pdf,
                                                   _silver_record)
from silver_transfer.pdf_semantic.reference_resolver import scan_references
from silver_transfer.pdf_semantic.table_merger import (TableMerger,
                                                       columns_compatible,
                                                       classify_row,
                                                       table_to_text)


def make_mixed_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "CONTRACT AGREEMENT", fontsize=18)
    page.insert_text((72, 140), "Contract No: HD-2024-001", fontsize=12)
    page.insert_text((72, 170), "Project: Hoa Binh Complex", fontsize=12)
    page.insert_text((72, 200), "Party A: ACONS CO LTD. Party B: NHA THAU X.", fontsize=12)
    page.insert_text((72, 230), "Contract value: 15,000,000,000 VND", fontsize=12)
    page.insert_text((72, 260), "Payment according to clause 5.2.", fontsize=12)
    doc.new_page()  # blank
    scan = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 595, 842))
    scan.set_rect(scan.irect, (240, 240, 235))
    for y in range(80, 760, 24):
        scan.set_rect(pymupdf.IRect(60, y, 520, y + 8), (60, 60, 60))
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), pixmap=scan)
    page = doc.new_page()  # scanned with damaged text layer
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), pixmap=scan)
    page.insert_text((72, 100), "BF-2024-??? ??", fontsize=12)
    page = doc.new_page()  # rotated native text
    page.set_rotation(90)
    page.insert_text((72, 100), "BIEN BAN NGO HIEM THU TANG 3", fontsize=14)
    page.insert_text((72, 140), "Tang 3 Nha A du an Hoa Binh Complex", fontsize=12)
    page.insert_text((72, 170), "Ngay lap 12/2024 - Ky duyet: Giam doc du an", fontsize=12)
    page.insert_text((72, 200), "Noi dung: Nghiem thu khoi long le va hoan thien", fontsize=12)
    page = doc.new_page()  # vector drawing
    shape = page.new_shape()
    for i in range(200):
        shape.draw_line(pymupdf.Point(20 + (i * 7) % 500, 20 + (i * 13) % 700),
                        pymupdf.Point(20 + (i * 11) % 500, 20 + (i * 17) % 700))
    shape.finish()
    shape.commit()
    doc.save(path)
    doc.close()
    return path


class TemplateTests(unittest.TestCase):
    def test_all_twelve_templates_present_and_valid(self):
        templates = load_templates()
        self.assertEqual(len(templates), 12)
        required_keys = ("category", "display_name", "description", "global_fields",
                         "section_fields", "page_fields", "critical_fields",
                         "optional_fields", "allowed_page_types",
                         "extraction_priorities", "inheritance_rules",
                         "validation_rules", "caption_order", "search_priorities")
        for name, template in templates.items():
            for key in required_keys:
                self.assertIn(key, template, f"{name} thiếu {key}")
            self.assertEqual(template["category"], name)
            all_fields = set(template["global_fields"] + template["section_fields"]
                             + template["page_fields"])
            for field in template["critical_fields"]:
                self.assertIn(field, all_fields, f"{name}: critical {field} lạ")
            for field in template["extraction_priorities"]:
                self.assertIn(field, all_fields, f"{name}: priority {field} lạ")

    def test_contract_template_matches_spec_fields(self):
        template = load_template("contract")
        for field in ("contract_number", "party_a", "party_b", "contract_value",
                      "currency", "payment_terms", "warranty", "signatures", "stamps"):
            self.assertIn(field, template["global_fields"] + template["section_fields"]
                          + template["page_fields"])

    def test_boq_template_keeps_row_relations(self):
        template = load_template("quotation_boq")
        self.assertIn("work_items", template["section_fields"])
        fields = template["page_fields"] + template["section_fields"]
        # Cột của BOQ được giữ bằng các mảng song song theo từng hàng.
        for field in ("units", "quantities", "unit_prices", "amounts"):
            self.assertIn(field, fields)
        self.assertEqual(template["inheritance_rules"]["total"], "evidence_only")
        self.assertEqual(template["inheritance_rules"]["unit_price"], "evidence_only")


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.pdf = make_mixed_pdf(Path(cls.tmp.name) / "mixed.pdf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_page_types(self):
        doc = pymupdf.open(self.pdf)
        thresholds = cfg.Thresholds()
        types = []
        for page in doc:
            metrics = analyze_page(doc, page, thresholds)
            types.append(classify_page(metrics, thresholds)["page_type"])
        doc.close()
        self.assertEqual(types, [cfg.NATIVE_TEXT, cfg.BLANK, cfg.SCANNED,
                                 cfg.SCANNED_WITH_TEXT_LAYER, cfg.NATIVE_TEXT,
                                 cfg.VECTOR_DRAWING])

    def test_thresholds_configurable(self):
        doc = pymupdf.open(self.pdf)
        loose = cfg.Thresholds(image_coverage_scanned=1.5)  # không bao giờ đạt
        metrics = analyze_page(doc, doc.load_page(2), loose)
        result = classify_page(metrics, loose)
        doc.close()
        self.assertNotEqual(result["page_type"], cfg.SCANNED)

    def test_metrics_never_lose_original_text(self):
        doc = pymupdf.open(self.pdf)
        metrics = analyze_page(doc, doc.load_page(0), cfg.Thresholds())
        doc.close()
        self.assertIn("HD-2024-001", metrics["text"])


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.memory = DocumentMemory(Path(self.tmp.name) / "mem.sqlite3")
        self.memory.open_document("doc1", "sha1", "a.pdf", 10)

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def test_sha_mismatch_refuses_mixing(self):
        with self.assertRaises(ValueError):
            self.memory.open_document("doc1", "sha-khac", "a.pdf", 10)

    def test_fact_roundtrip_and_evidence(self):
        fact_id = self.memory.add_fact("contract_value", "15 tỷ VND", source_page=3,
                                       evidence="Điều 4 ghi rõ", currency="VND")
        facts = self.memory.facts(field="contract_value")
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["evidence"], "Điều 4 ghi rõ")
        self.assertEqual(facts[0]["fact_id"], fact_id)
        self.memory.mark_verified(fact_id, "verified", "qwen3.5:9b")
        self.assertEqual(self.memory.facts(field="contract_value")[0]
                         ["verification_status"], "verified")

    def test_page_coverage_accounted(self):
        for page in range(1, 11):
            self.memory.set_page(page, state="EXTRACTED")
        self.memory.set_page(4, state="FAILED")
        coverage = self.memory.page_coverage()
        self.assertEqual(coverage["accounted"], 10)
        self.assertEqual(coverage["unaccounted"], 0)
        self.assertEqual(coverage["by_state"]["FAILED"], 1)

    def test_search_and_entities(self):
        self.memory.add_fact("party_a", "ACONS CO LTD", source_page=1, evidence="x")
        self.assertTrue(self.memory.add_entity("organization", "ACONS CO LTD", 1))
        self.assertFalse(self.memory.add_entity("organization", "ACONS CO LTD", 2))
        self.assertEqual(len(self.memory.entities("organization")), 1)
        self.assertTrue(self.memory.search_facts("ACONS"))

    def test_references_and_conflicts(self):
        ref = self.memory.add_reference("dieu", "5.2", 98)
        self.memory.resolve_reference(ref, 12)
        self.assertEqual(self.memory.references(status="resolved")[0]["resolved_page"], 12)
        self.memory.add_conflict("contract_value", 3, 4, ["15 tỷ", "20 tỷ"])
        self.assertEqual(len(self.memory.conflicts()), 1)


class InheritanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.memory = DocumentMemory(Path(self.tmp.name) / "mem.sqlite3")
        self.engine = InheritanceEngine(self.memory)

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def _chain(self, section="sec-001"):
        return [("document", "doc1"), ("section", section), ("page", 9)]

    def test_project_name_inherits_document_wide(self):
        self.memory.add_fact("project_name", "Hoa Binh", source_page=1,
                             evidence="bìa", scope="document")
        value, _ = self.engine.resolve("project_name", self._chain("sec-002"))
        self.assertEqual(value, "Hoa Binh")

    def test_contract_fields_do_not_leak_across_sub_documents(self):
        self.memory.add_fact("contract_number", "HD-01", source_page=1,
                             evidence="bìa", scope="sub_document", scope_id="sec-001")
        value, _ = self.engine.resolve("contract_number", self._chain("sec-001"))
        self.assertEqual(value, "HD-01")
        value, _ = self.engine.resolve("contract_number", self._chain("sec-002"))
        self.assertIsNone(value)

    def test_money_never_inherits(self):
        self.memory.add_fact("contract_value", "15 tỷ", source_page=1, evidence="x",
                             scope="page")
        value, _ = self.engine.resolve("contract_value", self._chain())
        self.assertIsNone(value)
        self.assertEqual(rule_for("contract_value"), "evidence_only")

    def test_dates_and_signatures_never_inherit(self):
        self.memory.add_fact("signing_date", "01/01/2025", source_page=1, evidence="x")
        for field in ("signing_date", "signatures", "revision", "floor"):
            value, _ = self.engine.resolve(field, self._chain())
            self.assertIsNone(value, field)
        self.assertEqual(rule_for("revision"), "never")

    def test_scope_for_mapping(self):
        scope, scope_id = self.engine.scope_for("party_a", self._chain("sec-003"))
        self.assertEqual((scope, scope_id), ("sub_document", "sec-003"))
        scope, _ = self.engine.scope_for("payment_terms", self._chain())
        self.assertEqual(scope, "section")
        scope, _ = self.engine.scope_for("contract_value", self._chain())
        self.assertEqual(scope, "page")


class TableMergerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.memory = DocumentMemory(Path(self.tmp.name) / "mem.sqlite3")
        self.merger = TableMerger(self.memory, "sec-001")

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def test_continuation_merges_and_strips_repeated_header(self):
        first = {"columns": ["STT", "Hạng mục", "Đơn vị", "Khối lượng"],
                 "header": ["STT", "Hạng mục", "Đơn vị", "Khối lượng"],
                 "rows": [["1", "Đào đất", "m3", "100"], ["2", "Bê tông", "m3", "50"]],
                 "is_continuation": False, "table_kind": "boq"}
        second = {"columns": ["STT", "Hạng mục", "Đơn vị", "Khối lượng"],
                  "header": ["STT", "Hạng mục", "Đơn vị", "Khối lượng"],
                  "rows": [["STT", "Hạng mục", "Đơn vị", "Khối lượng"],
                           ["3", "Thép", "tấn", "5"],
                           ["", "Tổng cộng", "", ""]],
                  "is_continuation": True, "table_kind": "boq"}
        self.merger.observe(3, [first])
        merged = self.merger.observe(4, [second])
        self.assertEqual(len(merged), 1)
        rows = merged[0]["rows"]
        # 2 hàng trang 1 + 3 hàng trang 2, trừ 1 hàng header lặp lại.
        self.assertEqual(len(rows), 4)
        self.assertEqual(classify_row(rows[-1]["cells"]), "total")
        text = table_to_text(merged[0])
        self.assertIn("Thép", text)
        self.assertIn("m3", text)

    def test_incompatible_columns_not_merged(self):
        first = {"columns": ["STT", "Hạng mục", "Đơn vị", "Khối lượng"], "rows":
                 [["1", "A", "m3", "1"]], "is_continuation": False}
        second = {"columns": ["Ngày", "Diễn biến", "Ghi chú"], "rows":
                  [["01/01", "khởi công", ""]], "is_continuation": True}
        self.merger.observe(3, [first])
        merged = self.merger.observe(4, [second])
        self.assertEqual(len(merged), 2)

    def test_columns_compatibility(self):
        self.assertTrue(columns_compatible(["STT", "Tên", "ĐVT"], ["STT", "Tên", "ĐVT"]))
        self.assertFalse(columns_compatible(["STT", "Tên"], ["Ngày", "Ghi chú"]))


class ReferenceTests(unittest.TestCase):
    def test_scan_patterns(self):
        found = scan_references("Thanh toán theo Điều 5.2 và Phụ lục 01, bản vẽ HD100-A5.")
        kinds = {kind for kind, _ in found}
        self.assertIn("dieu", kinds)
        self.assertIn("phuluc", kinds)
        self.assertIn("ma_ban_ve", kinds)

    def test_pending_then_resolved(self):
        from silver_transfer.pdf_semantic.context_retriever import ContextRetriever
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        memory = DocumentMemory(Path(tmp.name) / "m.sqlite3")
        retriever = ContextRetriever(memory)
        from silver_transfer.pdf_semantic.reference_resolver import ReferenceResolver
        resolver = ReferenceResolver(memory, retriever)
        memory.add_section("sec-002", "section", "Điều 5.2. Thanh toán", 12)
        resolver.process_page(98, "Thanh toán thực hiện theo Điều 5.2.")
        self.assertEqual(len(memory.references(status="resolved")), 1)
        memory.close()


class CheckpointTests(unittest.TestCase):
    def test_resume_skips_completed_pages(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name) / "work"
        fingerprint = {"mode": "BALANCED"}
        first = Checkpoint(work, "sha1", fingerprint, 5)
        first.set_page(1, "EXTRACTED")
        first.set_page(2, "SKIPPED_BLANK")
        second = Checkpoint(work, "sha1", fingerprint, 5)
        self.assertFalse(second.needs_processing(1, False))
        self.assertFalse(second.needs_processing(2, False))
        self.assertTrue(second.needs_processing(3, False))

    def test_fingerprint_mismatch_starts_clean(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name) / "work"
        Checkpoint(work, "sha1", {"mode": "BALANCED"}, 5).set_page(1, "EXTRACTED")
        other = Checkpoint(work, "sha1", {"mode": "FAST"}, 5)
        self.assertEqual(other.page_state(1), cfg.PENDING)

    def test_retry_failed_redoes_partial(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name) / "work"
        checkpoint = Checkpoint(work, "sha1", {}, 5)
        checkpoint.set_page(1, "PARTIAL")
        self.assertTrue(checkpoint.needs_processing(1, True))
        self.assertFalse(checkpoint.needs_processing(1, False))

    def test_pause_file_detection(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pause = Path(tmp.name) / "pause"
        self.assertFalse(pause_requested(pause))
        pause.touch()
        self.assertTrue(pause_requested(pause))
        self.assertEqual(PausedSignal().code, 77)


class PageExtractorIngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.memory = DocumentMemory(Path(self.tmp.name) / "m.sqlite3")
        self.engine = InheritanceEngine(self.memory)
        self.template = load_template("contract")

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def _result(self, fields):
        return {"fields": fields, "tables": [], "page_summary": "tóm tắt",
                "continues_previous": False, "section_title": "", "page_reading": ""}

    def test_value_without_evidence_rejected(self):
        result = self._result([
            {"field": "contract_value", "value": "15 tỷ", "evidence": "Điều 4 ghi rõ",
             "certainty": "clear"},
            {"field": "warranty", "value": "12 tháng", "evidence": "",
             "certainty": "clear"},
        ])
        chain = [("document", "d"), ("section", "sec-001"), ("page", 3)]
        stats = ingest(result, self.memory, self.engine, chain, 3, self.template)
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(stats["rejected_no_evidence"], 1)
        self.assertIn("warranty", stats["review"])
        facts = self.memory.facts(field="contract_value")
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["scope"], "page")  # evidence_only

    def test_critical_field_pending_and_unknown_field_dropped(self):
        result = self._result([
            {"field": "contract_number", "value": "HD-01", "evidence": "góc trang",
             "certainty": "clear"},
            {"field": "not_a_field", "value": "x", "evidence": "y", "certainty": "clear"},
        ])
        chain = [("document", "d"), ("section", "sec-001"), ("page", 3)]
        stats = ingest(result, self.memory, self.engine, chain, 3, self.template)
        self.assertEqual(stats["accepted"], 1)
        self.assertEqual(self.memory.facts(field="contract_number")[0]
                         ["verification_status"], "pending")
        self.assertEqual(self.memory.facts(field="not_a_field"), [])


def ingest(result, memory, engine, chain, page, template):
    from silver_transfer.pdf_semantic.page_extractor import ingest_page
    return ingest_page(result, memory, engine, chain, page, template,
                       template["category"])


class CaptionBuilderTests(unittest.TestCase):
    def test_description_only_from_evidenced_facts(self):
        from silver_transfer.pdf_semantic.caption_builder import build_description
        facts = [
            {"field": "contract_number", "value": "HD-01", "source_page": 1},
            {"field": "contract_value", "value": None, "source_page": 2},
        ]
        description = build_description(
            "contract", facts, [{"section_id": "s", "title": "Điều 1",
                                 "start_page": 1, "end_page": 2}],
            {"project_name": "Hoa Binh", "filing_sentence": "Tệp a.pdf."}, [], 0)
        self.assertIn("HD-01", description)
        self.assertIn("Hoa Binh", description)
        self.assertNotIn("None", description)

    def test_chunks_have_provenance_and_pages(self):
        from silver_transfer.pdf_semantic.caption_builder import build_chunks
        chunks = build_chunks(
            [{"section_id": "s1", "title": "Điều 4", "start_page": 3, "end_page": 4}],
            {3: "Bảng khối lượng", 4: "Phụ lục"},
            {"s1": [{"field": "contract_value", "value": "15 tỷ", "source_page": 3}]},
            [])
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk["provenance"]["stage"], "pdf_semantic")
        self.assertEqual(chunk["provenance"]["source_pages"], [3, 4])
        self.assertIn("15 tỷ", chunk["content"])


class SilverRecordTests(unittest.TestCase):
    def test_record_schema_and_chunk_limits(self):
        result = ProcessResult(
            chunks=[{"content": "nội dung " * 400, "page_number": 1,
                     "section_title": "PDF text",
                     "provenance": {"stage": "pdf_text"}}],
            page_count=1, description="Mô tả tài liệu hợp đồng.", status="SUCCESS",
            complete=True, category="contract",
            metadata={"pdf_semantic": {"category": "contract"}},
            tools={"stage": "pdf_semantic"}, page_states={"1": "VERIFIED"})
        record = _silver_record(result, Path("a.pdf"), "a" * 64)
        text = json.dumps(record, ensure_ascii=False)
        for key in ("document_id", "version_id", "file_path", "file_name",
                    "description", "page_count", "chunks", "metadata", "tools",
                    "status", "content_complete", "requires_review"):
            self.assertIn(key, record)
        for chunk in record["chunks"]:
            self.assertLessEqual(len(chunk["content"]), 1000)
            self.assertIn("chunk_no", chunk)
        self.assertNotIn("vector", text.casefold())
        self.assertNotIn("embedding", text.casefold())


class FakeVlm:
    """Schema-shaped canned responses routed by prompt markers."""
    calls = []

    def __init__(self, config):
        self.config = config

    def generate(self, model, prompt, schema, images=None, *, cache_key=None,
                 num_predict=None):
        FakeVlm.calls.append(prompt)
        if "primary_category" in prompt:
            return {"primary_category": "contract", "secondary_categories": [],
                    "evidence": "Trang bìa ghi HỢP ĐỒNG THI CÔNG",
                    "multiple_documents": False, "structure_note": ""}
        if "Kiểm tra độc lập" in prompt:
            fields = re.findall(r"^- (\w+) = ", prompt, re.M)
            return {"verdicts": [{"field": f, "verdict": "confirmed",
                                  "evidence": "nhìn thấy rõ trong ảnh"}
                                 for f in fields]}
        if "page_type: chọn một trong" in prompt:
            return {"page_type": "text", "regions": [], "summary": "trang scan",
                    "is_new_document_start": False}
        extraction_calls = [p for p in FakeVlm.calls if "THÔNG TIN MỚI" in p]
        if len(extraction_calls) <= 1:
            return {
                "fields": [
                    {"field": "contract_number", "value": "HD-2024-001",
                     "evidence": "Số hợp đồng ghi góc trên trang scan",
                     "certainty": "clear"},
                    {"field": "contract_value", "value": "15,000,000,000 VND",
                     "evidence": "Điều 4 ghi giá trị 15 tỷ VND", "certainty": "clear"},
                    {"field": "party_a", "value": "ACONS CO LTD",
                     "evidence": "Bên A là ACONS", "certainty": "clear"},
                    {"field": "warranty", "value": "12 tháng", "evidence": "",
                     "certainty": "clear"},
                ],
                "tables": [{"columns": ["STT", "Hạng mục", "Đơn vị", "Khối lượng"],
                            "header": ["STT", "Hạng mục", "Đơn vị", "Khối lượng"],
                            "rows": [["1", "Đào đất", "m3", "100"],
                                     ["2", "Bê tông", "m3", "50"],
                                     ["3", "Thép", "tấn", "5"]],
                            "is_continuation": False, "table_kind": "boq", "note": ""}],
                "page_summary": "Trang hợp đồng kèm bảng khối lượng",
                "continues_previous": False,
                "section_title": "Điều 4. Giá hợp đồng", "page_reading": "",
            }
        return {
            "fields": [
                {"field": "contract_value", "value": "20,000,000,000 VND",
                 "evidence": "Phụ lục ghi giá trị điều chỉnh 20 tỷ",
                 "certainty": "clear"},
            ],
            "tables": [{"columns": ["STT", "Hạng mục", "Đơn vị", "Khối lượng"],
                        "header": [],
                        "rows": [["4", "Cốp pha", "m2", "200"]],
                        "is_continuation": True, "table_kind": "boq",
                        "note": "nối trang trước"}],
            "page_summary": "Phụ lục điều chỉnh giá trị",
            "continues_previous": True,
            "section_title": "Phụ lục 01", "page_reading": "",
        }

    def available(self):
        return True

    def close(self):
        pass


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.pdf = make_mixed_pdf(Path(cls.tmp.name) / "mixed.pdf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _config(self, root: Path, **kwargs):
        return cfg.PdfSemanticConfig(
            mode="FAST", cache_dir=root / "cache", work_dir=root / "work",
            pause_file=root / "pause.request", **kwargs)

    def test_full_run_mixed_pdf(self):
        FakeVlm.calls = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # verify_critical=True (bất kể mode FAST): mô tả khẳng định chỉ
            # chứa giá trị critical đã verified qua model thứ hai (prompt #4).
            config = self._config(root, verify_critical=True)
            with patch("silver_transfer.pdf_semantic.pipeline.OllamaClient", FakeVlm):
                result = process_pdf(self.pdf, config, folder_hint="P123/Hoa Binh Complex")
            self.assertEqual(result.category, "contract")
            # Review prompt #3: conflict contract_value (15 vs 20 tỷ) + giá trị
            # critical chưa verified → trích xuất đủ nhưng chất lượng chưa
            # chứng minh được = REQUIRES_REVIEW, không phải SUCCESS.
            self.assertEqual(result.status, "REQUIRES_REVIEW")
            self.assertTrue(result.complete)
            self.assertTrue(result.requires_review)  # conflict contract_value
            # Mọi trang được kiểm kê trạng thái.
            states = result.page_states
            self.assertEqual(len(states), 6)
            self.assertEqual(states["2"]["state"], "SKIPPED_BLANK")
            self.assertEqual(states["1"]["state"], "VERIFIED")
            self.assertIn(states["3"]["state"], ("EXTRACTED", "REQUIRES_REVIEW"))
            # Native text của trang 1 được giữ nguyên.
            native = [c for c in result.chunks
                      if c["provenance"]["stage"] == "pdf_text"]
            self.assertTrue(any("HD-2024-001" in c["content"] for c in native))
            # Chunk ngữ nghĩa có source_pages và bảng BOQ gộp 2 trang.
            semantic = [c for c in result.chunks
                        if c["provenance"]["stage"] == "pdf_semantic"]
            self.assertTrue(semantic)
            table_chunks = [c for c in semantic
                            if c["provenance"].get("table_id")]
            self.assertTrue(table_chunks)
            self.assertIn("Cốp pha", table_chunks[0]["content"])
            # Không có vector nhúng nào trong output (nhãn trang "vector_drawing"
            # là loại trang, không phải dữ liệu vector).
            for chunk in result.chunks:
                self.assertNotIn("vector", chunk)
                self.assertNotIn("embedding", chunk)
            self.assertFalse(
                any(isinstance(v, list) and v and isinstance(v[0], (int, float))
                    for v in result.tools.values()))
            self.assertIn("HD-2024-001", result.description)
            # Memory có fact kèm evidence và conflict được ghi.
            memory = DocumentMemory(result.memory_path)
            facts = memory.facts(field="contract_number")
            self.assertTrue(facts and facts[0]["evidence"])
            self.assertEqual(len(memory.conflicts()), 1)
            # Silver record tương thích schema.
            record = _silver_record(result, self.pdf, "a" * 64)
            json.dumps(record, ensure_ascii=False)
            coverage = result.metadata["pdf_semantic"]["page_coverage"]
            self.assertEqual(coverage["unaccounted"], 0)
            memory.close()

    def test_pause_resume_and_retry(self):
        FakeVlm.calls = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            (root / "pause.request").touch()
            with patch("silver_transfer.pdf_semantic.pipeline.OllamaClient", FakeVlm):
                with self.assertRaises(PausedSignal):
                    process_pdf(self.pdf, config)
            self.assertTrue((root / "work" / "state.json").is_file())
            (root / "pause.request").unlink()
            calls_before = len(FakeVlm.calls)
            with patch("silver_transfer.pdf_semantic.pipeline.OllamaClient", FakeVlm):
                result = process_pdf(self.pdf, config)
            extraction_calls = [p for p in FakeVlm.calls[calls_before:]
                                if "THÔNG TIN MỚI" in p]
            self.assertTrue(extraction_calls)  # các trang chưa xong được chạy
            # FAST không verify critical → gate giữ lại giá trị critical
            # pending → REQUIRES_REVIEW (review prompt #3).
            self.assertEqual(result.status, "REQUIRES_REVIEW")
            # Chạy lại lần nữa: không gọi extraction nào mới (resume hoàn toàn).
            calls_before = len(FakeVlm.calls)
            with patch("silver_transfer.pdf_semantic.pipeline.OllamaClient", FakeVlm):
                again = process_pdf(self.pdf, config)
            extraction_calls = [p for p in FakeVlm.calls[calls_before:]
                                if "THÔNG TIN MỚI" in p]
            self.assertEqual(extraction_calls, [])
            native = [c for c in again.chunks if c["provenance"]["stage"] == "pdf_text"]
            self.assertTrue(any("HD-2024-001" in c["content"] for c in native))
            self.assertEqual(again.status, "REQUIRES_REVIEW")

    def test_vlm_failure_marks_page_failed_without_killing_document(self):
        class BrokenVlm(FakeVlm):
            def generate(self, model, prompt, schema, images=None, *, cache_key=None,
                         num_predict=None):
                from silver_transfer.pdf_semantic.vlm import VlmError
                if "THÔNG TIN MỚI" in prompt:
                    raise VlmError("model sập giữa chừng")
                return super().generate(model, prompt, schema, images=images,
                                        cache_key=cache_key)

        FakeVlm.calls = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self._config(root)
            with patch("silver_transfer.pdf_semantic.pipeline.OllamaClient", BrokenVlm):
                result = process_pdf(self.pdf, config)
            self.assertEqual(result.status, "PARTIAL")
            self.assertFalse(result.complete)
            self.assertIn("2 trang lỗi", result.detail)
            self.assertEqual(result.page_states["3"]["state"], "FAILED")


class FillAdapterTests(unittest.TestCase):
    def test_adapter_enriches_record(self):
        from silver_transfer.pdf_semantic import fill_adapter
        fake = ProcessResult(
            chunks=[{"content": "x", "page_number": 1, "section_title": "PDF text",
                     "provenance": {"stage": "pdf_text"}}],
            page_count=1, detail="ok", status="SUCCESS", complete=True,
            description="Hợp đồng thi công dự án X.", requires_review=False,
            category="contract",
            metadata={"project_name": "X", "pdf_semantic": {"category": "contract"},
                      "pdf_metadata": {"title": "HD"}},
            tools={"stage": "pdf_semantic"})
        record = {"metadata": {"uploaded_at": "2026-01-01"}, "tools": {"old": 1}}
        with patch.object(fill_adapter, "process_pdf", return_value=fake):
            chunks, pages, detail, status, complete = \
                fill_adapter.fill_pdf_record(record, Path("x.pdf"),
                                             cfg.PdfSemanticConfig())
        self.assertEqual((pages, status, complete), (1, "SUCCESS", True))
        self.assertEqual(record["description"], "Hợp đồng thi công dự án X.")
        self.assertEqual(record["metadata"]["uploaded_at"], "2026-01-01")
        self.assertEqual(record["metadata"]["pdf_semantic"]["category"], "contract")
        self.assertEqual(record["tools"]["old"], 1)
        self.assertEqual(record["tools"]["stage"], "pdf_semantic")


class CliWiringTests(unittest.TestCase):
    def test_cli_exposes_pdf_semantic_command(self):
        from silver_transfer import cli
        self.assertIn("pdf-semantic", cli.COMMANDS)

    def test_fill_silver_accepts_pdf_semantic_flags(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from silver_transfer import fill_silver
        with self.assertRaises(SystemExit):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                fill_silver.main(["--help"])


if __name__ == "__main__":
    unittest.main(verbosity=2)