"""Tests for the word_adaptive package: ordered structure extraction,
FULL/SEMANTIC policy boundaries, mocked image OCR, dedup, determinism,
structure edge cases (track changes/hidden runs/textboxes/formulas/notes/
merged cells), corrupt/empty/paused inputs, legacy .doc conversion and
fill_silver wiring."""
import hashlib
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from lxml import etree
from PIL import Image

from silver_transfer.word_adaptive import (WordAdaptiveConfig, PausedWord,
                                           extract_word, fill_word_record)
from silver_transfer.word_adaptive import extract as ex

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
V_NS = "urn:schemas-microsoft-com:vml"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
W = "{%s}" % W_NS
M = "{%s}" % M_NS

NS_DECL = (f'xmlns:w="{W_NS}" xmlns:m="{M_NS}" xmlns:v="{V_NS}" '
           f'xmlns:r="{R_NS}"')


class MockOcr:
    """Stands in for core.ocr.ocr_router.OCR without any engine."""

    def __init__(self, rows=None, fail=False):
        self.rows = rows if rows is not None else ["Chữ trong ảnh quét"]
        self.fail = fail
        self.calls = 0

    def image(self, stream):
        self.calls += 1
        if self.fail:
            raise RuntimeError("ocr timeout")
        return [{"content": text,
                 "provenance": {"stage": "ocr", "model": "tesseract/vie",
                                "confidence": 0.9, "bbox": [0, 0, 10, 10],
                                "coordinate_space": "image_pixels"}}
                for text in self.rows]


def build_doc(path, sections=3, table_rows=3, header=None, picture=None):
    """A small-but-representative engineering document built with python-docx."""
    doc = Document()
    if header is not None:
        section = doc.sections[0]
        section.header.is_linked_to_previous = False
        section.header.paragraphs[0].text = header
    doc.add_heading("Báo cáo khảo sát địa chất", level=0)
    for i in range(sections):
        doc.add_heading(f"Mục {i + 1}", level=1)
        for j in range(4):
            doc.add_paragraph(
                f"Đoạn văn {i + 1}.{j + 1} mô tả vị trí khoan BH-{i + 1:03d} "
                f"độ sâu {-12.5 - i} m theo TCVN 9362:2012.")
    if table_rows >= 0:
        table = doc.add_table(rows=1 + table_rows, cols=3)
        for c, name in enumerate(["STT", "Độ sâu (m)", "R0 (kPa)"]):
            table.rows[0].cells[c].text = name
        for r in range(1, 1 + table_rows):
            table.rows[r].cells[0].text = str(r)
            table.rows[r].cells[1].text = f"{r * 2}.0"
            table.rows[r].cells[2].text = str(150 + r)
    if picture is not None:
        doc.add_picture(str(picture))
    doc.add_paragraph("Kết luận: chọn móng nông trên lớp sét pha dẻo trung bình.")
    doc.save(path)
    return Path(path)


def make_png(path, size=(200, 100), color=(200, 30, 30)):
    Image.new("RGB", size, color).save(path)
    return Path(path)


def _rewrite(docx_path, part_name, payload):
    tmp = docx_path.with_name(docx_path.stem + ".tmp.docx")
    with zipfile.ZipFile(docx_path) as zin, \
            zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = payload if item.filename == part_name else zin.read(item.filename)
            zout.writestr(item, data)
    tmp.replace(docx_path)


def _document_xml(docx_path):
    with zipfile.ZipFile(docx_path) as zf:
        return etree.fromstring(zf.read("word/document.xml"))


def _save_xml(docx_path, root):
    payload = etree.tostring(root, xml_declaration=True,
                             encoding="UTF-8", standalone=True)
    _rewrite(docx_path, "word/document.xml", payload)


def _find_paragraph(root, anchor):
    for p in root.iter(W + "p"):
        text = "".join(t.text or "" for t in p.iter(W + "t"))
        if anchor in text:
            return p
    raise AssertionError(f"anchor not found: {anchor}")


def inject(docx_path, anchor, fragment, mode="run"):
    """Insert raw XML (declared with the shared namespace wrapper) next to
    (block) or inside (run) the paragraph containing anchor text."""
    root = _document_xml(docx_path)
    target = _find_paragraph(root, anchor)
    frag = etree.fromstring(f"<root {NS_DECL}>{fragment}</root>")
    for child in list(frag):
        if mode == "run":
            target.append(child)
        else:
            parent = target.getparent()
            index = list(parent).index(target)
            parent.insert(index + 1 + list(frag).index(child), child)
    _save_xml(docx_path, root)
    return docx_path


def append_part(docx_path, name, payload):
    with zipfile.ZipFile(docx_path, "a", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(name, payload)
    return docx_path


def full_text(result):
    return "\n".join(c["content"] for c in result.chunks)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class StructureTests(unittest.TestCase):
    def test_full_mode_small_document(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            before = sha256(path)
            res = extract_word(path)
            self.assertEqual(res.mode, ex.FULL_EXTRACTION)
            self.assertEqual(res.status, "SUCCESS")
            self.assertTrue(res.complete)
            self.assertFalse(res.requires_review)
            self.assertEqual(sha256(path), before)          # original untouched
            self.assertEqual(res.page_count, 1)             # docProps/app.xml
            self.assertEqual(res.metadata["pages_source"], "docProps/app.xml")
            self.assertIn("TCVN 9362:2012", full_text(res))
            self.assertIn("151", full_text(res))            # table rows kept raw
            titles = [c["section_title"] for c in res.chunks]
            self.assertTrue(any(t and "Mục 1" in t for t in titles))

    def test_semantic_mode_forced(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            cfg = WordAdaptiveConfig(FULL_EXTRACT_MAX_PAGES=0)
            res = extract_word(path, config=cfg)
            self.assertEqual(res.mode, ex.SEMANTIC_EXTRACTION)
            self.assertFalse(res.complete)
            self.assertTrue(res.requires_review)
            self.assertIn("TCVN", full_text(res))
            self.assertLessEqual(len(res.chunks), 12)

    def test_deterministic(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx", sections=5)
            a = extract_word(path)
            b = extract_word(path)
            self.assertEqual(json.dumps(a.chunks, sort_keys=True),
                             json.dumps(b.chunks, sort_keys=True))
            self.assertEqual(a.detail, b.detail)

    def test_table_row_budget_forces_semantic(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx", table_rows=8)
            cfg = WordAdaptiveConfig(FULL_EXTRACT_MAX_TABLE_ROWS=5)
            res = extract_word(path, config=cfg)
            self.assertEqual(res.mode, ex.SEMANTIC_EXTRACTION)
            self.assertIn("Dữ liệu: 8 dòng", full_text(res))

    def test_track_changes_accepted_view(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            inject(path, "Kết luận",
                   '<w:p><w:r><w:t>Giữ nguyên. </w:t></w:r>'
                   '<w:ins w:id="2" w:author="X"><w:r><w:t>Đoạn được thêm.</w:t></w:r></w:ins>'
                   '<w:del w:id="3" w:author="Y"><w:r><w:delText>Bị xóa vĩnh viễn.</w:delText></w:r></w:del>'
                   '</w:p>', mode="block")
            res = extract_word(path)
            text = full_text(res)
            self.assertIn("Đoạn được thêm.", text)          # insertions stay
            self.assertNotIn("Bị xóa vĩnh viễn.", text)     # deletions dropped
            self.assertGreaterEqual(res.metadata["revisions"]["inserted"], 1)
            self.assertGreaterEqual(res.metadata["revisions"]["deleted"], 1)

    def test_hidden_runs_skipped_and_counted(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            inject(path, "Kết luận",
                   '<w:r><w:rPr><w:vanish/></w:rPr><w:t>Ký tự ẩn kín.</w:t></w:r>')
            res = extract_word(path)
            self.assertNotIn("ẩn kín", full_text(res).casefold())
            self.assertGreaterEqual(res.metadata["revisions"]["hidden_runs"], 1)

    def test_textbox_harvested(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            inject(path, "Kết luận",
                   '<w:p><w:r><w:pict><v:shape id="s1" style="width:120pt;height:40pt">'
                   '<v:textbox><w:txbxContent><w:p><w:r>'
                   '<w:t>Nội dung trong khung chữ nhật.</w:t>'
                   '</w:r></w:p></w:txbxContent></v:textbox></v:shape></w:pict></w:r></w:p>',
                   mode="block")
            res = extract_word(path)
            self.assertIn("khung chữ nhật", full_text(res))

    def test_formula_harvested(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            inject(path, "Kết luận",
                   '<w:p><m:oMath><m:r><m:t>P = q &#183; B</m:t></m:r></m:oMath></w:p>',
                   mode="block")
            res = extract_word(path)
            self.assertIn("P = q", full_text(res))

    def test_footnote_inlined(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            inject(path, "Kết luận", '<w:r><w:footnoteReference w:id="1"/></w:r>')
            append_part(path, "word/footnotes.xml",
                        f'<w:footnotes {NS_DECL}>'
                        '<w:footnote w:type="separator" w:id="0"><w:p/></w:footnote>'
                        '<w:footnote w:id="1"><w:p><w:r>'
                        '<w:t>Ghi chú: tham chiếu TCVN 4286:2022.</w:t>'
                        '</w:r></w:p></w:footnote></w:footnotes>')
            res = extract_word(path)
            self.assertIn("TCVN 4286:2022", full_text(res))

    def test_header_text_extracted(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx",
                             header="ACONS — Tài liệu nội bộ")
            res = extract_word(path)
            self.assertIn("Tài liệu nội bộ", full_text(res))

    def test_comments_counted_not_extracted(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            append_part(path, "word/comments.xml",
                        f'<w:comments {NS_DECL}>'
                        '<w:comment w:id="1" w:author="A"><w:p><w:r>'
                        '<w:t>Bình mật khẩu nội bộ.</w:t></w:r></w:p></w:comment>'
                        '</w:comments>')
            res = extract_word(path)
            self.assertEqual(res.metadata["comments_not_extracted"], 1)
            self.assertNotIn("Bình mật khẩu", full_text(res))

    def test_embedded_object_counted_never_executed(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            inject(path, "Kết luận",
                   '<w:p><w:r><w:object w:dxaOrig="100"><v:shape id="o1"/></w:object></w:r></w:p>',
                   mode="block")
            res = extract_word(path)
            self.assertGreaterEqual(res.metadata["embedded_objects"], 1)

    def test_merged_cells_not_duplicated(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            inject(path, "Kết luận",
                   '<w:tbl><w:tblGrid><w:gridCol w:w="2400"/>'
                   '<w:gridCol w:w="2400"/></w:tblGrid>'
                   '<w:tr><w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr>'
                   '<w:p><w:r><w:t>Gộp ô</w:t></w:r></w:p></w:tc>'
                   '<w:tc><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc></w:tr>'
                   '<w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr>'
                   '<w:p><w:r><w:t>Giá trị trùng lặp</w:t></w:r></w:p></w:tc>'
                   '<w:tc><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc></w:tr></w:tbl>',
                   mode="block")
            res = extract_word(path)
            text = full_text(res)
            self.assertIn("Gộp ô", text)
            self.assertNotIn("Giá trị trùng lặp", text)

    def test_docm_macros_ignored(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "macro.docm")
            with zipfile.ZipFile(path, "a") as zf:
                zf.writestr("word/vbaProject.bin", b"\xd0\xcf\x11\xe0" + b"\x00" * 64)
            res = extract_word(path)
            self.assertTrue(res.metadata["macros_ignored"])
            self.assertIn(res.status, ("SUCCESS", "PARTIAL", "METADATA_ONLY"))
            self.assertIn("TCVN", full_text(res))           # content extracted anyway




class ImageOcrTests(unittest.TestCase):
    def test_image_ocr_and_dedup(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "img.png")
            path = build_doc(Path(tmp) / "doc.docx", picture=png)
            # second reference to the identical image (python-docx dedups the
            # media part; both drawings resolve to the same bytes)
            doc = Document(str(path))
            doc.add_picture(str(png))
            doc.save(path)
            ocr = MockOcr()
            res = extract_word(path, ocr)
            self.assertIn("Chữ trong ảnh quét", full_text(res))
            meta = res.metadata["images"]
            self.assertEqual(meta["unique"], 1)
            self.assertEqual(meta["ocr_calls"], 1)          # hash dedup: one call
            self.assertGreaterEqual(meta["repeated"], 1)

    def test_decorative_image_skipped(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "tiny.png", size=(10, 10))
            path = build_doc(Path(tmp) / "doc.docx", picture=png)
            ocr = MockOcr()
            res = extract_word(path, ocr)
            self.assertEqual(ocr.calls, 0)
            self.assertGreaterEqual(res.metadata["images"]["decorative_skipped"], 1)

    def test_ocr_failure_marks_partial(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "img.png")
            path = build_doc(Path(tmp) / "doc.docx", picture=png)
            res = extract_word(path, MockOcr(fail=True))
            self.assertEqual(res.status, "PARTIAL")
            self.assertEqual(res.metadata["images"]["failed"], 1)

    def test_ocr_empty_is_uncertain_not_failed(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "img.png")
            path = build_doc(Path(tmp) / "doc.docx", picture=png)
            res = extract_word(path, MockOcr(rows=[]))
            self.assertEqual(res.status, "SUCCESS")
            self.assertFalse(res.complete)                  # may_hide: uncertain
            self.assertEqual(res.metadata["images"]["empty"], 1)


class EdgeCaseTests(unittest.TestCase):
    def test_corrupt_zip_failed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.docx"
            path.write_bytes(b"PK\x03\x04" + b"garbage" * 40)
            res = extract_word(path)
            self.assertEqual(res.status, "FAILED")
            self.assertFalse(res.complete)

    def test_wrong_magic_failed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fake.docx"
            path.write_bytes(b"%PDF-1.4 not a word file")
            res = extract_word(path)
            self.assertEqual(res.status, "FAILED")

    def test_unsupported_extension(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.xlsx"
            path.write_bytes(b"whatever")
            res = extract_word(path)
            self.assertEqual(res.status, "UNSUPPORTED")

    def test_empty_document_metadata_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.docx"
            Document().save(path)
            res = extract_word(path)
            self.assertEqual(res.status, "METADATA_ONLY")
            self.assertFalse(res.complete)

    def test_pause_raises_with_partial(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "big.docx", sections=30)
            with self.assertRaises(PausedWord) as ctx:
                extract_word(path, cancel=lambda: True)
            self.assertEqual(ctx.exception.result.status, "PAUSED")
            self.assertFalse(ctx.exception.result.complete)

    @unittest.skipUnless(
        Path("C:/Program Files/LibreOffice/program/soffice.exe").exists(),
        "LibreOffice not installed")
    def test_legacy_doc_converted(self):
        import subprocess
        with TemporaryDirectory() as tmp:
            source = build_doc(Path(tmp) / "legacy_src.docx")
            subprocess.run(
                ["C:/Program Files/LibreOffice/program/soffice.exe",
                 "--headless", "--convert-to", "doc", "--outdir", tmp, str(source)],
                check=True, capture_output=True, timeout=180)
            legacy = Path(tmp) / "legacy_src.doc"
            self.assertTrue(legacy.exists())
            res = extract_word(legacy)
            self.assertIn(res.status, ("SUCCESS", "PARTIAL", "METADATA_ONLY"))
            self.assertEqual(res.metadata.get("converted_from"), ".doc")
            self.assertIn("TCVN", full_text(res))


class AdapterTests(unittest.TestCase):
    def test_fill_word_record_enriches_record(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "doc.docx")
            record = {"file_name": "doc.docx", "metadata": {}}
            res = fill_word_record(record, path)
            self.assertIn("word_adaptive", record["metadata"])
            self.assertEqual(record["metadata"]["word_adaptive"]["mode"],
                             ex.FULL_EXTRACTION)
            self.assertFalse(record["requires_review"])
            self.assertEqual(res.processing["parser_name"], "word-adaptive")
            self.assertTrue(res.processing["config_hash"])
            self.assertTrue(res.chunks)

    def test_pause_file_cancellation(self):
        with TemporaryDirectory() as tmp:
            path = build_doc(Path(tmp) / "big.docx", sections=30)
            pause = Path(tmp) / "pause.request"
            pause.touch()
            with self.assertRaises(PausedWord):
                fill_word_record({}, path, None, pause_file=pause)


def silver_record(name):
    return {"schema_version": "1.0", "document_id": "d1", "version_id": "v1",
            "file_name": name, "file_path": name, "content_hash": "",
            "title": name, "status": "PENDING", "chunks": [], "detail": "",
            "page_count": None, "content_complete": False,
            "proposed_label_codes": []}


class FillSilverWiringTests(unittest.TestCase):
    def test_word_adaptive_flag_end_to_end(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            build_doc(raw / "doc.docx")
            tmpl = Path(tmp) / "template.jsonl"
            tmpl.write_text(json.dumps(silver_record("doc.docx"),
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            out = Path(tmp) / "silver.jsonl"
            fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                              "--output", str(out), "--word-adaptive"])
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(written["status"], "SUCCESS")
            self.assertEqual(written["page_count"], 1)
            self.assertTrue(written["content_complete"])
            self.assertEqual(written["processing"]["parser_name"], "word-adaptive")
            self.assertIn("word_adaptive", written["metadata"])
            self.assertGreaterEqual(len(written["chunks"]), 1)

    def test_docm_end_to_end(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            build_doc(raw / "macro.docm")
            with zipfile.ZipFile(raw / "macro.docm", "a") as zf:
                zf.writestr("word/vbaProject.bin", b"\xd0\xcf\x11\xe0" + b"\x00" * 64)
            tmpl = Path(tmp) / "template.jsonl"
            tmpl.write_text(json.dumps(silver_record("macro.docm"),
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            out = Path(tmp) / "silver.jsonl"
            fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                              "--output", str(out), "--word-adaptive"])
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(written["status"], "SUCCESS")
            self.assertEqual(written["processing"]["parser_name"], "word-adaptive")
            self.assertTrue(
                written["metadata"]["word_adaptive"]["macros_ignored"])

    def test_without_flag_legacy_path_unchanged(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            build_doc(raw / "doc.docx")
            tmpl = Path(tmp) / "template.jsonl"
            tmpl.write_text(json.dumps(silver_record("doc.docx"),
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            out = Path(tmp) / "silver.jsonl"
            fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                              "--output", str(out)])
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertNotEqual(written["processing"]["parser_name"], "word-adaptive")
            self.assertNotIn("word_adaptive", written.get("metadata") or {})

    def test_pause_writes_paused_record_and_exit_75(self):
        from silver_transfer import fill_silver
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            raw.mkdir()
            build_doc(raw / "big.docx", sections=30)
            pause = Path(tmp) / "pause.request"
            pause.touch()
            tmpl = Path(tmp) / "template.jsonl"
            tmpl.write_text(json.dumps(silver_record("big.docx"),
                                       ensure_ascii=False) + "\n", encoding="utf-8")
            out = Path(tmp) / "silver.jsonl"
            with self.assertRaises(SystemExit) as ctx:
                fill_silver.main(["--raw-root", str(raw), "--template", str(tmpl),
                                  "--output", str(out), "--word-adaptive",
                                  "--pause-file", str(pause)])
            self.assertEqual(ctx.exception.code, 75)
            written = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(written["status"], "PAUSED")
            self.assertFalse(written["content_complete"])
            self.assertIn("Tạm dừng", written["detail"])


if __name__ == "__main__":
    unittest.main()