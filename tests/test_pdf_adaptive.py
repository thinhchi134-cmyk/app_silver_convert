"""Tests for the pdf_adaptive package: routing, full/semantic policy
boundaries, OCR integration with a mocked engine, dedup, determinism,
edge cases (blank/encrypted/corrupt/paused) and fill_silver wiring."""
import dataclasses
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

from silver_transfer.pdf_adaptive import (AdaptiveConfig, PausedAdaptive,
                                          extract_pdf, fill_pdf_record)
from silver_transfer.pdf_adaptive import extract as ex
from silver_transfer.pdf_adaptive import summarize as sm


def ocr_row(text, page, bbox=(150, 1200, 1400, 1260), conf=0.92):
    return {"page_number": page, "section_title": "OCR", "content": text,
            "provenance": {"stage": "ocr", "model": "tesseract/vie",
                           "confidence": conf, "bbox": bbox,
                           "coordinate_space": "pdf_pixels_216dpi"}}


class MockOcr:
    """Stands in for core.ocr.ocr_router.OCR without any engine."""

    def __init__(self, page_rows=None, region_rows=None, fail_pages=()):
        self.page_rows = page_rows or {}
        self.region_rows = region_rows or []
        self.fail_pages = set(fail_pages)
        self.calls = {"pdf_page": 0, "pdf_image_retry": 0, "pdf_region": 0}

    def pdf_page(self, page):
        self.calls["pdf_page"] += 1
        if page.number + 1 in self.fail_pages:
            raise RuntimeError("ocr timeout")
        return [dict(row) for row in self.page_rows.get(page.number + 1, [])]

    def pdf_image_retry(self, page):
        self.calls["pdf_image_retry"] += 1
        if page.number + 1 in self.fail_pages:
            raise RuntimeError("ocr timeout")
        return []

    def pdf_region(self, page, clip):
        self.calls["pdf_region"] += 1
        return [dict(row) for row in self.region_rows]


def make_native_pdf(path, pages=3):
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 100), f"Trang {i + 1}: Bao cao khao sat dia chat "
                                    f"cong trinh du an A - TCVN 9362-2:2012.",
                         fontsize=11)
    doc.save(path)
    doc.close()
    return Path(path)


def make_scan_page(doc, rows_text):
    scan = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 595, 842))
    scan.set_rect(scan.irect, (240, 240, 235))
    for y in range(80, 760, 24):
        scan.set_rect(pymupdf.IRect(60, y, 520, y + 8), (60, 60, 60))
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(0, 0, 595, 842), pixmap=scan)
    return page


def make_long_pdf(path, pages=12):
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 40), "CONG TY ACONS - TAI LIEU NOI BO", fontsize=10)
        page.insert_text((72, 120), f"PHAN {i + 1}. NOI DUNG RIENG BIET", fontsize=14)
        page.insert_text((72, 160), f"Tai lieu so HD-{i + 1:02d}/2026 cap nhat "
                                    f"ngay {i + 1:02d}/05/2026.", fontsize=11)
        page.insert_text((72, 190), "Boi canh: du an dang thuc hien theo TCVN "
                                    "5574:2018 va thuyet minh thiet ke.", fontsize=11)
        page.insert_text((72, 240), "Dieu kien tien: van ban nay duoc lap theo "
                                    "quy dinh hien hanh.", fontsize=11)
    doc.save(path)
    doc.close()
    return Path(path)


def feats(**over):
    base = {"chars": 0, "invalid_ratio": 0.0, "issues": [], "text_coverage": 0.0,
            "image_count": 0, "image_coverage": 0.0, "image_text_overlap": 0.0,
            "drawings": 0, "width": 595.0, "height": 842.0, "rotation": 0}
    base.update(over)
    return base


class ConfigTests(unittest.TestCase):
    def test_target_chunks_table(self):
        cfg = AdaptiveConfig()
        self.assertEqual(cfg.target_chunks(1), 10)
        self.assertEqual(cfg.target_chunks(10), 10)
        self.assertEqual(cfg.target_chunks(11), 20)
        self.assertEqual(cfg.target_chunks(50), 20)
        self.assertEqual(cfg.target_chunks(51), 30)
        self.assertEqual(cfg.target_chunks(100), 30)
        self.assertEqual(cfg.target_chunks(101), 50)
        self.assertEqual(cfg.target_chunks(300), 50)
        self.assertEqual(cfg.target_chunks(301), 80)
        self.assertEqual(cfg.target_chunks(500), 80)
        self.assertEqual(cfg.target_chunks(5000), 80)

    def test_blocks_per_page_bounded(self):
        cfg = AdaptiveConfig()
        self.assertLessEqual(cfg.blocks_per_page(1000), cfg.BLOCKS_PER_PAGE_MAX)
        self.assertGreaterEqual(cfg.blocks_per_page(100000), cfg.BLOCKS_PER_PAGE_MIN)


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.cfg = AdaptiveConfig()

    def route(self, f):
        return ex._route_page(self.cfg, f)

    def test_blank(self):
        self.assertEqual(self.route(feats()), ex.BLANK)

    def test_image_scan(self):
        self.assertEqual(self.route(feats(image_count=1, image_coverage=0.9)),
                         ex.IMAGE_SCAN)

    def test_image_only(self):
        self.assertEqual(self.route(feats(image_count=1, image_coverage=0.3)),
                         ex.IMAGE_ONLY)

    def test_unknown_vector_without_text(self):
        self.assertEqual(self.route(feats(drawings=100)), ex.UNKNOWN)

    def test_ocr_layer(self):
        self.assertEqual(self.route(feats(chars=500, image_count=1,
                                          image_coverage=0.95)), ex.OCR_LAYER)

    def test_mixed_content(self):
        self.assertEqual(self.route(feats(chars=500, image_count=1,
                                          image_coverage=0.3,
                                          image_text_overlap=0.1)),
                         ex.MIXED_CONTENT)

    def test_vector_drawing(self):
        self.assertEqual(self.route(feats(chars=500, drawings=100)),
                         ex.VECTOR_DRAWING)

    def test_native_text(self):
        self.assertEqual(self.route(feats(chars=500)), ex.NATIVE_TEXT)

    def test_routing_disabled(self):
        cfg = dataclasses.replace(self.cfg, ENABLE_PAGE_ROUTING=False)
        self.assertEqual(ex._route_page(cfg, feats(chars=500)), ex.NATIVE_TEXT)
        self.assertEqual(ex._route_page(cfg, feats()), ex.IMAGE_SCAN)


class PatternTests(unittest.TestCase):
    def test_note_markers_accent_variants(self):
        for text in ("LƯU Ý: kiểm tra lại", "Lưu ý quan trọng", "CẢNH BÁO an toàn",
                     "NOTE: check", "KẾT LUẬN chung", "Phụ lục A"):
            self.assertTrue(ex.is_note(text), text)
        self.assertFalse(ex.is_note("Van ban thuong"))

    def test_section_words(self):
        for text in ("Chương I. Giới thiệu", "PHẦN A", "Điều 3", "PHỤ LỤC B",
                     "Section 2", "Table of Contents"):
            self.assertTrue(ex.is_section_word(text), text)
        self.assertFalse(ex.is_section_word("Van ban thuong"))

    def test_identifiers_and_dates(self):
        found = ex.IDENT_RE.findall("Bản vẽ HDLV-01/TCT, 25mm, KH-12, 500 kN, "
                                    "1.500.000 VND, 90%")
        for needle in ("HDLV-01/TCT", "25mm", "KH-12", "500 kN"):
            self.assertIn(needle, found)
        self.assertEqual(ex.DATE_RE.findall("ngày 12/05/2024 và 1-1-2025"),
                         ["12/05/2024", "1-1-2025"])
        self.assertTrue(ex.STANDARD_RE.search("theo TCVN 9362-2:2012"))


class FullModeTests(unittest.TestCase):
    def test_short_native_pdf_full_extraction(self):
        with TemporaryDirectory() as tmp:
            path = make_native_pdf(Path(tmp) / "native.pdf")
            res = extract_pdf(path, None)
            self.assertEqual(res.mode, ex.FULL_EXTRACTION)
            self.assertEqual(res.status, "SUCCESS")
            self.assertTrue(res.complete)
            self.assertEqual(res.page_count, 3)
            self.assertEqual(len(res.chunks), 3)
            self.assertEqual([c["page_number"] for c in res.chunks], [1, 2, 3])
            self.assertIn("TCVN 9362-2:2012", res.chunks[0]["content"])
            self.assertEqual(res.metadata["ocr_calls"], 0)
            self.assertEqual(res.chunks[0]["provenance"]["stage"], "pdf_adaptive")

    def test_page_threshold_boundary(self):
        with TemporaryDirectory() as tmp:
            ten = make_native_pdf(Path(tmp) / "ten.pdf", pages=10)
            eleven = make_native_pdf(Path(tmp) / "eleven.pdf", pages=11)
            self.assertEqual(extract_pdf(ten, None).mode, ex.FULL_EXTRACTION)
            self.assertEqual(extract_pdf(eleven, None).mode,
                             ex.SEMANTIC_EXTRACTION)

    def test_char_threshold_boundary(self):
        with TemporaryDirectory() as tmp:
            path = make_native_pdf(Path(tmp) / "native.pdf")
            base = extract_pdf(path, None)
            total = base.metadata["extracted_chars"]
            self.assertGreater(total, 0)
            at = dataclasses.replace(AdaptiveConfig(), FULL_EXTRACT_MAX_CHARS=total)
            under = dataclasses.replace(AdaptiveConfig(), FULL_EXTRACT_MAX_CHARS=total - 1)
            self.assertEqual(extract_pdf(path, None, config=at).mode,
                             ex.FULL_EXTRACTION)
            self.assertEqual(extract_pdf(path, None, config=under).mode,
                             ex.SEMANTIC_EXTRACTION)

    def test_ocr_unnecessary_for_native(self):
        with TemporaryDirectory() as tmp:
            path = make_native_pdf(Path(tmp) / "native.pdf")
            ocr = MockOcr()
            res = extract_pdf(path, ocr)
            self.assertEqual(ocr.calls, {"pdf_page": 0, "pdf_image_retry": 0,
                                         "pdf_region": 0})
            self.assertEqual(res.status, "SUCCESS")


class SemanticModeTests(unittest.TestCase):
    def test_semantic_extraction_and_dedup(self):
        with TemporaryDirectory() as tmp:
            path = make_long_pdf(Path(tmp) / "long.pdf")
            res = extract_pdf(path, None)
            self.assertEqual(res.mode, ex.SEMANTIC_EXTRACTION)
            self.assertFalse(res.complete)
            self.assertIn(res.status, ("SUCCESS", "PARTIAL"))
            joined = "\n".join(c["content"] for c in res.chunks)
            # every distinct document identifier survives
            for i in range(1, 13):
                self.assertIn(f"HD-{i:02d}/2026", joined, f"missing HD-{i:02d}")
            # repeated header/boilerplate kept exactly once
            self.assertEqual(joined.count("CONG TY ACONS - TAI LIEU NOI BO"), 1)
            self.assertEqual(joined.count("Dieu kien tien:"), 1)
            # page provenance preserved
            for chunk in res.chunks:
                self.assertTrue(chunk["provenance"]["source_pages"])
                self.assertLessEqual(len(chunk["content"]), 2 * AdaptiveConfig().MAX_CHUNK_CHARS + 50)
            self.assertIn("12 trang", res.detail)
            self.assertLessEqual(len(res.chunks), 20 + max(5, 20 // 4) + 12)

    def test_deterministic(self):
        with TemporaryDirectory() as tmp:
            path = make_long_pdf(Path(tmp) / "long.pdf")
            first = extract_pdf(path, None)
            second = extract_pdf(path, None)
            self.assertEqual(json.dumps(first.chunks, ensure_ascii=False, sort_keys=True),
                             json.dumps(second.chunks, ensure_ascii=False, sort_keys=True))
            self.assertEqual(first.detail, second.detail)
            self.assertEqual(first.status, second.status)


class OcrRouteTests(unittest.TestCase):
    def test_scanned_page_uses_ocr_once(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            make_scan_page(doc, None)
            path = Path(tmp) / "scan.pdf"
            doc.save(path)
            doc.close()
            ocr = MockOcr(page_rows={1: [
                ocr_row("BIEN BAN HOI DONG NGHI DINH", 1, (150, 240, 1600, 300)),
                ocr_row("Ngay 12/05/2026 tai van phong ACONS", 1, (150, 320, 1500, 380)),
            ]})
            res = extract_pdf(path, ocr)
            self.assertEqual(res.metadata["routes"], {"IMAGE_SCAN": 1})
            self.assertEqual(ocr.calls["pdf_page"], 1)
            self.assertEqual(ocr.calls["pdf_image_retry"], 0)  # quality gate passed
            joined = "\n".join(c["content"] for c in res.chunks)
            self.assertIn("BIEN BAN HOI DONG NGHI DINH", joined)
            self.assertEqual(res.chunks[0]["section_title"], "OCR")

    def test_empty_ocr_is_not_blank(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            make_scan_page(doc, None)
            path = Path(tmp) / "scan.pdf"
            doc.save(path)
            doc.close()
            res = extract_pdf(path, MockOcr())
            self.assertEqual(res.metadata["routes"], {"IMAGE_SCAN": 1})
            self.assertNotIn("BLANK", res.metadata["routes"])
            self.assertEqual(res.chunks, [])
            self.assertEqual(res.status, "METADATA_ONLY")
            self.assertFalse(res.complete)

    def test_ocr_failure_does_not_kill_document(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((72, 100), "Trang native tot so 1 voi du du TCVN.", fontsize=11)
            make_scan_page(doc, None)
            path = Path(tmp) / "mixed.pdf"
            doc.save(path)
            doc.close()
            ocr = MockOcr(fail_pages={2})
            res = extract_pdf(path, ocr)
            self.assertEqual(res.status, "PARTIAL")
            self.assertFalse(res.complete)
            self.assertEqual(len(res.chunks), 1)  # page 1 survived
            self.assertEqual(res.metadata["routes"]["IMAGE_SCAN"], 1)
            self.assertTrue(any("page 2" in e for e in res.metadata["errors"]))

    def test_reliable_ocr_layer_is_reused_without_ocr(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            page = make_scan_page(doc, None)
            layer = ("Day la lop chu OCR co san tren trang scan voi chat luong tot, "
                     "du du de tai su dung khong can OCR lai lan nua.")
            page.insert_text((72, 100), layer, fontsize=11)
            path = Path(tmp) / "layer.pdf"
            doc.save(path)
            doc.close()
            ocr = MockOcr()
            res = extract_pdf(path, ocr)
            self.assertEqual(res.metadata["routes"], {"OCR_LAYER": 1})
            self.assertEqual(ocr.calls["pdf_page"], 0)
            self.assertIn("lop chu OCR co san", res.chunks[0]["content"])

    def test_damaged_ocr_layer_is_rerun(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            page = make_scan_page(doc, None)
            page.insert_text((72, 100), "BF-2024-\ufffd??\ufffd\ufffd", fontsize=12)
            path = Path(tmp) / "layer.pdf"
            doc.save(path)
            doc.close()
            ocr = MockOcr(page_rows={1: [
                ocr_row("BIEN BAN KIEM DINH NHAn su", 1, (150, 240, 1600, 300)),
            ]})
            res = extract_pdf(path, ocr)
            self.assertEqual(res.metadata["routes"], {"OCR_LAYER": 1})
            self.assertGreaterEqual(ocr.calls["pdf_page"], 1)
            joined = "\n".join(c["content"] for c in res.chunks)
            self.assertIn("BIEN BAN KIEM DINH", joined)

    def test_mixed_page_keeps_native_and_adds_region_ocr(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((72, 100), "NGUON VAN BAN GOC cua trang nay.", fontsize=11)
            # raster region away from the native text
            scan = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 450, 300))
            scan.set_rect(scan.irect, (200, 200, 200))
            page.insert_image(pymupdf.Rect(60, 400, 510, 700), pixmap=scan)
            path = Path(tmp) / "mixed.pdf"
            doc.save(path)
            doc.close()
            # find the real bbox of the native word "NGUON" in 216dpi space
            with pymupdf.open(path) as check:
                words = check[0].get_text("words")
            target = next(w for w in words if w[4] == "NGUON")
            dup_bbox = tuple(round(v * 3) for v in target[:4])
            ocr = MockOcr(region_rows=[
                ocr_row("ANH KE KEM PHU LUC", 1, (180, 1230, 1500, 1290)),
                ocr_row("NGUON", 1, dup_bbox),  # duplicate of native text
            ])
            res = extract_pdf(path, ocr)
            self.assertEqual(res.metadata["routes"], {"MIXED_CONTENT": 1})
            self.assertGreaterEqual(ocr.calls["pdf_region"], 1)
            joined = "\n".join(c["content"] for c in res.chunks)
            self.assertIn("ANH KE KEM PHU LUC", joined)   # new region text kept
            self.assertEqual(joined.count("NGUON"), 1)    # native kept, OCR dup dropped
            self.assertIn("VAN BAN GOC", joined)          # verified native untouched

    def test_region_ocr_fallback_when_unavailable(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((72, 100), "NGUON VAN BAN GOC.", fontsize=11)
            scan = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 450, 300))
            scan.set_rect(scan.irect, (200, 200, 200))
            page.insert_image(pymupdf.Rect(60, 400, 510, 700), pixmap=scan)
            path = Path(tmp) / "mixed.pdf"
            doc.save(path)
            doc.close()

            class NoRegion(MockOcr):
                pdf_region = None

            ocr = NoRegion(page_rows={1: [
                ocr_row("Van ban o anh rieng biet", 1, (150, 1200, 1400, 1260)),
            ]})
            res = extract_pdf(path, ocr)
            self.assertEqual(res.metadata["routes"], {"MIXED_CONTENT": 1})
            self.assertEqual(ocr.calls["pdf_page"], 1)  # bounded full-page fallback
            joined = "\n".join(c["content"] for c in res.chunks)
            self.assertIn("Van ban o anh rieng biet", joined)
            self.assertEqual(joined.count("NGUON"), 1)


class EdgeCaseTests(unittest.TestCase):
    def test_blank_only_document(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            doc.new_page()
            doc.new_page()
            path = Path(tmp) / "blank.pdf"
            doc.save(path)
            doc.close()
            res = extract_pdf(path, None)
            self.assertEqual(res.metadata["routes"], {"BLANK": 2})
            self.assertEqual(res.chunks, [])
            self.assertEqual(res.status, "METADATA_ONLY")
            self.assertFalse(res.complete)

    def test_encrypted_pdf_fails_cleanly(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            doc.new_page().insert_text((72, 100), "Mat bi ma hoa.", fontsize=11)
            path = Path(tmp) / "secret.pdf"
            doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256,
                     owner_pw="owner", user_pw="user")
            doc.close()
            res = extract_pdf(path, None)
            self.assertEqual(res.status, "FAILED")
            self.assertFalse(res.complete)
            self.assertIn("mã hóa", res.detail)

    def test_corrupt_pdf_does_not_return_content(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "corrupt.pdf"
            path.write_bytes(b"%PDF-1.5\nnot really a pdf body")
            try:
                res = extract_pdf(path, None)
            except Exception:
                return  # unreadable file: caller marks FAILED, batch continues
            self.assertEqual(res.status, "FAILED")
            self.assertFalse(res.complete)

    def test_cancel_raises_paused_with_partial(self):
        with TemporaryDirectory() as tmp:
            path = make_native_pdf(Path(tmp) / "native.pdf")
            with self.assertRaises(PausedAdaptive) as ctx:
                extract_pdf(path, None, cancel=lambda: True)
            self.assertEqual(ctx.exception.result.status, "PAUSED")
            self.assertEqual(ctx.exception.result.page_count, 3)
            self.assertFalse(ctx.exception.result.complete)

    def test_no_ocr_available_marks_pages_failed(self):
        with TemporaryDirectory() as tmp:
            doc = pymupdf.open()
            make_scan_page(doc, None)
            path = Path(tmp) / "scan.pdf"
            doc.save(path)
            doc.close()
            res = extract_pdf(path, None)
            self.assertEqual(res.status, "FAILED")
            self.assertTrue(any("OCR" in e for e in res.metadata["errors"]))


class AdapterTests(unittest.TestCase):
    def test_fill_pdf_record_enriches_record(self):
        with TemporaryDirectory() as tmp:
            path = make_long_pdf(Path(tmp) / "long.pdf")
            record = {"file_name": "long.pdf", "metadata": {}}
            res = fill_pdf_record(record, path, None)
            self.assertIn("pdf_adaptive", record["metadata"])
            self.assertEqual(record["metadata"]["pdf_adaptive"]["mode"],
                             ex.SEMANTIC_EXTRACTION)
            self.assertTrue(record["requires_review"])
            self.assertEqual(res.processing["parser_name"], "pdf-adaptive")
            self.assertTrue(res.processing["config_hash"])
            self.assertEqual(res.chunks and len(res.chunks) > 0, True)

    def test_pause_file_cancellation(self):
        with TemporaryDirectory() as tmp:
            path = make_native_pdf(Path(tmp) / "native.pdf")
            pause = Path(tmp) / "pause.request"
            pause.touch()
            record = {}
            with self.assertRaises(PausedAdaptive):
                fill_pdf_record(record, path, None, pause_file=pause)


class FillSilverWiringTests(unittest.TestCase):
    def test_pdf_adaptive_flag_end_to_end(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            make_native_pdf(raw / "doc.pdf")
            record = {"schema_version": "1.0", "document_id": "d1",
                      "version_id": "v1", "file_name": "doc.pdf",
                      "file_path": "doc.pdf", "content_hash": "",
                      "title": "doc.pdf", "status": "PENDING", "chunks": [],
                      "detail": "", "page_count": None,
                      "content_complete": False, "proposed_label_codes": []}
            tmpl = Path(tmp) / "template.jsonl"
            tmpl.write_text(json.dumps(record, ensure_ascii=False) + "\n",
                            encoding="utf-8")
            out = Path(tmp) / "silver.jsonl"
            fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                              "--output", str(out), "--pdf-adaptive"])
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(written["status"], "SUCCESS")
            self.assertEqual(written["page_count"], 3)
            self.assertTrue(written["content_complete"])
            self.assertEqual(written["processing"]["parser_name"], "pdf-adaptive")
            self.assertIn("pdf_adaptive", written["metadata"])
            self.assertGreaterEqual(len(written["chunks"]), 3)

    def test_conflicting_flags_rejected(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            make_native_pdf(raw / "doc.pdf")
            tmpl = Path(tmp) / "template.jsonl"
            tmpl.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                                  "--output", str(Path(tmp) / "o.jsonl"),
                                  "--pdf-semantic", "--pdf-adaptive"])
            self.assertEqual(ctx.exception.code, 2)

    def test_pause_writes_paused_record_and_exit_75(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            make_native_pdf(raw / "doc.pdf", pages=5)
            pause = Path(tmp) / "pause.request"
            pause.touch()
            record = {"schema_version": "1.0", "document_id": "d1",
                      "version_id": "v1", "file_name": "doc.pdf",
                      "file_path": "doc.pdf", "content_hash": "",
                      "title": "doc.pdf", "status": "PENDING", "chunks": [],
                      "detail": "", "page_count": None,
                      "content_complete": False, "proposed_label_codes": []}
            tmpl = Path(tmp) / "template.jsonl"
            tmpl.write_text(json.dumps(record, ensure_ascii=False) + "\n",
                            encoding="utf-8")
            out = Path(tmp) / "silver.jsonl"
            with self.assertRaises(SystemExit) as ctx:
                fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                                  "--output", str(out), "--pdf-adaptive",
                                  "--pause-file", str(pause)])
            self.assertEqual(ctx.exception.code, 75)
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(written["status"], "PAUSED")
            self.assertFalse(written["content_complete"])
            self.assertIn("Tạm dừng", written["detail"])


if __name__ == "__main__":
    unittest.main()