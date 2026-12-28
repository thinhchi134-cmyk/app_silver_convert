"""Tests for the pptx_adaptive package: per-slide structure extraction,
FULL / SELECTIVE_COMPONENT_PROFILING / HIERARCHICAL_SEMANTIC policy
boundaries (spec §11: 29,999/30,000/30,001 chars; 99/100/101 table rows;
199/200/201 chart points; slide count alone never forces compression),
mocked image OCR + dedup, groups/merged cells/notes/hidden slides,
SmartArt diagram parts and AlternateContent orphans (zip surgery),
corrupt/encrypted/empty/paused inputs and fill_silver wiring.

EMF native-text and real WMF/SmartArt fixtures are NOT synthesizable with
python-pptx; those paths are covered by the guarded code plus the real-file
bench, and are not claimed as tested here.
"""
import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE
from pptx.util import Inches

from silver_transfer.pptx_adaptive import (PptxAdaptiveConfig, PausedPpt,
                                           PptResult, extract_pptx,
                                           fill_ppt_record)
from silver_transfer.pptx_adaptive import extract as ex

MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
MC = "{%s}" % MC_NS
A = "{%s}" % A_NS
P = "{%s}" % P_NS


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


def new_deck():
    prs = Presentation()
    return prs, prs.slides.add_slide(prs.slide_layouts[6])   # Blank


def add_text(slide, text, top=1.0, left=1.0, width=8.0, height=1.0):
    box = slide.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    box.text = text
    return box


def add_table(slide, data_rows, headers=("STT", "Độ sâu (m)", "R0"), left=1.0):
    frame = slide.shapes.add_table(1 + data_rows, len(headers),
                                   Inches(left), Inches(1.0),
                                   Inches(7.0), Inches(0.4 * (data_rows + 1)))
    table = frame.table
    for col, name in enumerate(headers):
        table.cell(0, col).text = name
    for row in range(1, 1 + data_rows):
        table.cell(row, 0).text = str(row)
        table.cell(row, 1).text = f"{row}.0"
        table.cell(row, 2).text = f"R{row:03d}"
    return table


def add_chart(slide, points):
    data = CategoryChartData()
    data.categories = [f"C{i}" for i in range(1, points + 1)]
    data.add_series("S", tuple(float(i) for i in range(1, points + 1)))
    frame = slide.shapes.add_chart(XL_CHART_TYPE.LINE, Inches(1), Inches(1),
                                   Inches(7), Inches(4), data)
    return frame.chart


def make_png(path, size=(300, 200), color=(10, 200, 30)):
    Image.new("RGB", size, color).save(path)
    return Path(path)


def set_descr(shape, descr):
    for element in shape._element.iter():
        if element.tag.endswith("}cNvPr"):
            element.set("descr", descr)
            return


def _rewrite(pptx_path, replacements: dict, additions: dict = None):
    """Replace/add zip members of a saved pptx (zip surgery helper)."""
    additions = additions or {}
    tmp = pptx_path.with_name(pptx_path.stem + ".tmp.pptx")
    with zipfile.ZipFile(pptx_path) as zin, \
            zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        seen = set()
        for item in zin.infolist():
            data = replacements.get(item.filename, zin.read(item.filename))
            if item.filename in replacements:
                seen.add(item.filename)
            zout.writestr(item, data)
        for name, payload in additions.items():
            if name not in seen:
                zout.writestr(name, payload)
    tmp.replace(pptx_path)


def silver_record(name):
    return {"schema_version": "1.0", "document_id": "d1", "version_id": "v1",
            "file_name": name, "file_path": name, "content_hash": "",
            "title": name, "status": "PENDING", "chunks": [], "detail": "",
            "page_count": None, "content_complete": False,
            "proposed_label_codes": []}


def joined(res: PptResult) -> str:
    return "\n".join(c["content"] for c in res.chunks)


class ConfigTests(unittest.TestCase):
    def test_spec_defaults(self):
        cfg = PptxAdaptiveConfig()
        self.assertEqual(cfg.FULL_EXTRACT_MAX_CHARS, 30_000)
        self.assertEqual(cfg.TABLE_PROFILE_THRESHOLD_ROWS, 100)
        self.assertEqual(cfg.CHART_PROFILE_THRESHOLD_POINTS, 200)
        self.assertEqual(cfg.SLIDE_GROUPING_THRESHOLD, 30)
        self.assertEqual(cfg.MAX_DETAIL_CHARS, 1_500)
        self.assertEqual(cfg.MAX_CHUNK_CHARS, 1_000)
        self.assertEqual(cfg.TARGET_SEMANTIC_CHUNKS, 30)
        self.assertTrue(cfg.ENABLE_COMPONENT_PROFILING)
        self.assertTrue(cfg.ENABLE_IMAGE_OCR)
        self.assertTrue(cfg.ENABLE_IMAGE_DEDUPLICATION)
        self.assertFalse(cfg.ENABLE_LLM)

    def test_sampling_never_allowed(self):
        # Spec §3: full inspection is absolute; sampling flags are coerced.
        cfg = PptxAdaptiveConfig(INSPECT_ALL_SLIDES=False, SAMPLE_SLIDES=True)
        self.assertTrue(cfg.INSPECT_ALL_SLIDES)
        self.assertFalse(cfg.SAMPLE_SLIDES)


class PolicyBoundaryTests(unittest.TestCase):
    def _char_deck(self, path, chars, slides=1):
        prs = Presentation()
        for i in range(slides):
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            if i == 0:
                # Split across boxes so the per-shape extraction cap cannot
                # interfere with the document-wide character boundary.
                parts = [chars // 5] * 4
                parts.append(chars - sum(parts))
                top = 0.5
                for part in parts:
                    add_text(slide, "A" * part, top=top, height=0.8)
                    top += 1.0
            else:
                add_text(slide, f"slide {i}")
        prs.save(path)

    def test_chars_boundary_full_full_selective(self):
        with TemporaryDirectory() as tmp:
            modes = {}
            for chars in (29_999, 30_000, 30_001):
                path = Path(tmp) / f"deck_{chars}.pptx"
                self._char_deck(path, chars)
                res = extract_pptx(path)
                modes[chars] = res
                self.assertEqual(res.metadata["extracted_chars"], chars)
            self.assertEqual(modes[29_999].mode, ex.FULL_EXTRACTION)
            self.assertEqual(modes[30_000].mode, ex.FULL_EXTRACTION)
            self.assertTrue(modes[29_999].complete)
            self.assertTrue(modes[30_000].complete)
            # Over the char budget with ≤30 slides: full emission, oversized
            # components only would be profiled (nothing here to profile).
            self.assertEqual(modes[30_001].mode, ex.SELECTIVE_COMPONENT_PROFILING)

    def test_slide_count_alone_never_forces_compression(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "many.pptx"
            self._char_deck(path, 50, slides=31)      # 31 slides, tiny text
            res = extract_pptx(path)
            self.assertEqual(res.mode, ex.FULL_EXTRACTION)
            self.assertEqual(res.page_count, 31)
            self.assertTrue(res.complete)

    def test_selective_mode_keeps_every_slide(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "selective.pptx"
            prs = Presentation()
            for i in range(25):
                slide = prs.slides.add_slide(prs.slide_layouts[6])
                add_text(slide, f"Mức chịu tải thiết kế BH-{i:03d} " + "x" * 1380)
            prs.save(path)
            res = extract_pptx(path)
            self.assertEqual(res.mode, ex.SELECTIVE_COMPONENT_PROFILING)
            self.assertTrue(res.complete)
            self.assertEqual(len(res.chunks), 25)     # one chunk per slide
            self.assertEqual({c["page_number"] for c in res.chunks},
                             set(range(1, 26)))

    def test_semantic_mode_groups_slides(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "semantic.pptx"
            prs = Presentation()
            for i in range(35):
                slide = prs.slides.add_slide(prs.slide_layouts[6])
                add_text(slide, f"Quy trình thi công mốc {i + 1}: " + "nội dung" * 200)
            prs.save(path)
            res = extract_pptx(path)
            self.assertEqual(res.mode, ex.HIERARCHICAL_SEMANTIC)
            self.assertEqual(res.status, "SUCCESS")
            self.assertFalse(res.complete)
            self.assertTrue(res.requires_review)
            titles = [c["section_title"] for c in res.chunks]
            self.assertTrue(any(t.startswith("Nhóm slide") for t in titles),
                            f"grouped titles expected: {titles[:6]}")
            self.assertTrue(all(isinstance(c["page_number"], int)
                                for c in res.chunks))

    def test_table_rows_boundary(self):
        with TemporaryDirectory() as tmp:
            results = {}
            for rows in (99, 100, 101):
                prs, slide = new_deck()
                add_table(slide, rows)
                path = Path(tmp) / f"table_{rows}.pptx"
                prs.save(path)
                results[rows] = extract_pptx(path)
            for rows in (99, 100):
                res = results[rows]
                self.assertEqual(res.metadata["tables_profiled"], 0)
                self.assertIn(f"{rows} | {rows}.0 | R{rows:03d}", joined(res))
                self.assertTrue(res.complete)
            res = results[101]
            self.assertEqual(res.metadata["tables_profiled"], 1)
            content = joined(res)
            self.assertIn("Dữ liệu: 101 dòng", content)
            self.assertNotIn("R101", content)         # literal rows compacted
            self.assertFalse(res.complete)

    def test_chart_points_boundary(self):
        with TemporaryDirectory() as tmp:
            results = {}
            for points in (199, 200, 201):
                prs, slide = new_deck()
                add_chart(slide, points)
                path = Path(tmp) / f"chart_{points}.pptx"
                prs.save(path)
                results[points] = extract_pptx(path)
            for points in (199, 200):
                res = results[points]
                self.assertEqual(res.metadata["charts_profiled"], 0)
                self.assertIn(f"C{points} | {points}", joined(res))
                self.assertTrue(res.complete)
            res = results[201]
            self.assertEqual(res.metadata["charts_profiled"], 1)
            content = joined(res)
            self.assertIn("min=1,", content)          # compact profile stats
            self.assertNotIn("C201 | 201", content)
            self.assertFalse(res.complete)

    def test_component_profiling_can_be_disabled(self):
        with TemporaryDirectory() as tmp:
            prs, slide = new_deck()
            add_table(slide, 150)
            path = Path(tmp) / "noprof.pptx"
            prs.save(path)
            res = extract_pptx(path, config=PptxAdaptiveConfig(
                ENABLE_COMPONENT_PROFILING=False))
            self.assertEqual(res.metadata["tables_profiled"], 0)
            self.assertIn("150 | 150.0 | R150", joined(res))


class StructureTests(unittest.TestCase):
    def test_title_and_slide_labels(self):
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[5])   # Title Only
        for ph in slide.placeholders:
            if ph.placeholder_format.idx == 0:
                ph.text = "Quy trình khoan nhồi"
                break
        add_text(slide, "Tuổi thọ công trình 50 năm.")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "title.pptx"
            prs.save(path)
            res = extract_pptx(path)
        self.assertIn("Quy trình khoan nhồi", joined(res))
        self.assertEqual(res.chunks[0]["section_title"], "Quy trình khoan nhồi")
        self.assertEqual(res.chunks[0]["page_number"], 1)

    def test_group_becomes_diagram_block(self):
        prs, slide = new_deck()
        first = add_text(slide, "Móng cọc", top=1.0, width=2.0, height=0.5)
        second = add_text(slide, "Thân pile", top=2.0, width=2.0, height=0.5)
        third = add_text(slide, "Đài cọc", top=3.0, width=2.0, height=0.5)
        slide.shapes.add_group_shape([first, second, third])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "group.pptx"
            prs.save(path)
            res = extract_pptx(path)
        content = joined(res)
        self.assertEqual(res.metadata["groups"], 1)
        for label in ("Móng cọc", "Thân pile", "Đài cọc"):
            self.assertEqual(content.count(label), 1)   # once, not scattered

    def test_nested_group_depth_capped(self):
        prs, slide = new_deck()
        inner = add_text(slide, "nhãn trong", top=1.0, width=2.0, height=0.5)
        group1 = slide.shapes.add_group_shape([inner])
        outer_box = add_text(slide, "x", top=5.0, width=1.0, height=0.5)
        outer_box._element.getparent().remove(outer_box._element)
        # Depth cap exercised through recursion guard only; a plain two-level
        # group must still extract its labels.
        group2 = slide.shapes.add_group_shape([group1])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested.pptx"
            prs.save(path)
            res = extract_pptx(path)
        self.assertIn("nhãn trong", joined(res))

    def test_merged_cells_not_duplicated(self):
        prs, slide = new_deck()
        frame = slide.shapes.add_table(2, 2, Inches(1), Inches(1),
                                       Inches(5), Inches(2))
        table = frame.table
        table.cell(0, 0).text = "HÒP HAI"
        table.cell(0, 1).text = "Cột B"
        table.cell(1, 1).text = "ô dưới"
        table.cell(0, 0).merge(table.cell(1, 0))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "merge.pptx"
            prs.save(path)
            res = extract_pptx(path)
        self.assertEqual(joined(res).count("HÒP HAI"), 1)

    def test_speaker_notes_extracted(self):
        prs, slide = new_deck()
        add_text(slide, "Nội dung slide chính.")
        slide.notes_slide.notes_text_frame.text = "Ghi chú: kiểm tra R0 ≥ 250 kPa."
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.pptx"
            prs.save(path)
            res = extract_pptx(path)
        self.assertEqual(res.metadata["notes_slides"], 1)
        self.assertIn("kiểm tra R0 ≥ 250 kPa", joined(res))

    def test_hidden_slide_labelled(self):
        prs = Presentation()
        first = prs.slides.add_slide(prs.slide_layouts[6])
        add_text(first, "Slide mở.")
        hidden = prs.slides.add_slide(prs.slide_layouts[6])
        hidden._element.set("show", "0")
        add_text(hidden, "Slide ẩn nhưng vẫn trích xuất.")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hidden.pptx"
            prs.save(path)
            res = extract_pptx(path)
        self.assertEqual(res.metadata["hidden_slides"], 1)
        self.assertIn("Slide ẩn nhưng vẫn trích xuất", joined(res))
        self.assertTrue(any(c["section_title"].endswith("(ẩn)")
                            for c in res.chunks))

    def test_master_prompts_never_become_content(self):
        prs, slide = new_deck()
        add_text(slide, "Nội dung thật.")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "boiler.pptx"
            prs.save(path)
            res = extract_pptx(path)
        content = joined(res)
        self.assertNotIn("Click to edit", content)
        self.assertNotIn("Click to add", content)

    def test_smartart_diagram_part_harvested(self):
        prs, slide = new_deck()
        add_text(slide, "Slide có SmartArt.")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "smartart.pptx"
            prs.save(path)
            rels_name = "ppt/slides/_rels/slide1.xml.rels"
            with zipfile.ZipFile(path) as zf:
                rels = etree.fromstring(zf.read(rels_name))
                content_types = etree.fromstring(zf.read("[Content_Types].xml"))
            rel = etree.SubElement(rels, "{%s}Relationship" % REL_NS)
            rel.set("Id", "rId500")
            rel.set("Type", f"{R_NS}/diagramData")
            rel.set("Target", "../diagrams/data1.xml")
            override = etree.SubElement(content_types, "{%s}Override" % CT_NS)
            override.set("PartName", "/ppt/diagrams/data1.xml")
            override.set("ContentType",
                         "application/vnd.openxmlformats-officedocument."
                         "drawingml.diagramData+xml")
            data_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<dgm:directDataList xmlns:dgm="http://schemas.openxmlformats.org/'
                f'officeDocument/2006/diagram" xmlns:a="{A_NS}" xmlns:r="{R_NS}">'
                '<dgm:pt><dgm:txBody><a:p><a:r><a:t>Nút sơ đồ tổ chức</a:t>'
                '</a:r></a:p></dgm:txBody></dgm:pt></dgm:directDataList>'
            ).encode("utf-8")
            _rewrite(path,
                     {rels_name: etree.tostring(rels, xml_declaration=True,
                                                encoding="UTF-8", standalone=True),
                      "[Content_Types].xml": etree.tostring(
                          content_types, xml_declaration=True, encoding="UTF-8",
                          standalone=True)},
                     {"ppt/diagrams/data1.xml": data_xml})
            res = extract_pptx(path)
        self.assertEqual(res.metadata["smartart_parts"], 1)
        self.assertIn("Nút sơ đồ tổ chức", joined(res))

    def test_alternate_content_orphan_harvested_once(self):
        prs, slide = new_deck()
        add_text(slide, "Slide chuẩn.")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "alt.pptx"
            prs.save(path)
            with zipfile.ZipFile(path) as zf:
                root = etree.fromstring(zf.read("ppt/slides/slide1.xml"))
            sp_tree = root.find("{%s}cSld/{%s}spTree" % (P_NS, P_NS))
            alt = etree.SubElement(sp_tree, MC + "AlternateContent")
            choice = etree.SubElement(alt, MC + "Choice", Requires="a14")
            fallback = etree.SubElement(alt, MC + "Fallback")

            def make_sp(parent, text):
                sp = etree.SubElement(parent, P + "sp")
                nv = etree.SubElement(sp, P + "nvSpPr")
                cnv = etree.SubElement(nv, P + "cNvPr", id="99", name="AltBox")
                cnv.set("descr", "alt content box")
                etree.SubElement(nv, P + "cNvSpPr")
                sp_pr = etree.SubElement(sp, P + "spPr")
                xfrm = etree.SubElement(sp_pr, A + "xfrm")
                etree.SubElement(xfrm, A + "off", x="914400", y="3657600")
                etree.SubElement(xfrm, A + "ext", cx="2743200", cy="914400")
                body = etree.SubElement(sp, P + "txBody")
                etree.SubElement(body, A + "bodyPr")
                etree.SubElement(body, A + "lstStyle")
                para = etree.SubElement(body, A + "p")
                run = etree.SubElement(para, A + "r")
                etree.SubElement(run, A + "rPr", lang="vi-VN")
                etree.SubElement(run, A + "t").text = text

            make_sp(choice, "NỘI DUNG CHOICE XYZ")
            make_sp(fallback, "NỘI DUNG FALLBACK XYZ")
            _rewrite(path, {"ppt/slides/slide1.xml": etree.tostring(
                root, xml_declaration=True, encoding="UTF-8", standalone=True)})
            res = extract_pptx(path)
        content = joined(res)
        self.assertEqual(content.count("NỘI DUNG CHOICE XYZ"), 1)
        self.assertNotIn("NỘI DUNG FALLBACK XYZ", content)
        self.assertEqual(res.metadata["alt_content_orphans"], 1)


class ImageTests(unittest.TestCase):
    def test_ocr_alt_text_and_dedup(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "scan.png")
            ocr = MockOcr(rows=["Cường độ chịu tải 250 kPa"])
            prs, slide = new_deck()
            first = slide.shapes.add_picture(str(png), Inches(1), Inches(1),
                                             Inches(3), Inches(2))
            set_descr(first, "Sơ đồ móng công trình")
            slide.shapes.add_picture(str(png), Inches(5), Inches(1),
                                     Inches(3), Inches(2))
            path = Path(tmp) / "pics.pptx"
            prs.save(path)
            res = extract_pptx(path, ocr)
        content = joined(res)
        self.assertEqual(ocr.calls, 1)                # dedup by content hash
        self.assertEqual(res.metadata["images"]["repeated"], 1)
        self.assertEqual(res.metadata["images"]["ocr_calls"], 1)
        self.assertIn("Sơ đồ móng công trình", content)
        self.assertIn("Cường độ chịu tải 250 kPa", content)

    def test_decorative_image_skipped(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "tiny.png", size=(10, 10))
            ocr = MockOcr()
            prs, slide = new_deck()
            slide.shapes.add_picture(str(png), Inches(1), Inches(1),
                                     Inches(0.2), Inches(0.2))
            path = Path(tmp) / "tiny.pptx"
            prs.save(path)
            res = extract_pptx(path, ocr)
        self.assertEqual(ocr.calls, 0)
        self.assertEqual(res.metadata["images"]["decorative_skipped"], 1)

    def test_ocr_failure_marks_partial(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "scan.png")
            prs, slide = new_deck()
            slide.shapes.add_picture(str(png), Inches(1), Inches(1),
                                     Inches(3), Inches(2))
            path = Path(tmp) / "fail.pptx"
            prs.save(path)
            res = extract_pptx(path, MockOcr(fail=True))
        self.assertEqual(res.status, "PARTIAL")
        self.assertFalse(res.complete)

    def test_ocr_empty_is_uncertain_not_failed(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "scan.png")
            prs, slide = new_deck()
            slide.shapes.add_picture(str(png), Inches(1), Inches(1),
                                     Inches(3), Inches(2))
            path = Path(tmp) / "empty.pptx"
            prs.save(path)
            res = extract_pptx(path, MockOcr(rows=[]))
        self.assertEqual(res.status, "SUCCESS")
        self.assertFalse(res.complete)
        self.assertEqual(res.metadata["images"]["empty"], 1)

    def test_no_engine_flags_uncertainty(self):
        with TemporaryDirectory() as tmp:
            png = make_png(Path(tmp) / "scan.png")
            prs, slide = new_deck()
            slide.shapes.add_picture(str(png), Inches(1), Inches(1),
                                     Inches(3), Inches(2))
            path = Path(tmp) / "noengine.pptx"
            prs.save(path)
            res = extract_pptx(path, None)
        self.assertEqual(res.status, "SUCCESS")
        self.assertFalse(res.complete)                # image text not searched
        self.assertEqual(res.metadata["images"]["ocr_calls"], 0)


class ErrorTests(unittest.TestCase):
    def test_encrypted_ole_failed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "locked.pptx"
            path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 100)
            res = extract_pptx(path)
        self.assertEqual(res.status, "FAILED")
        self.assertIn("mã hóa", res.detail)

    def test_wrong_magic_failed(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "junk.pptx"
            path.write_bytes(b"not a zip at all" * 4)
            res = extract_pptx(path)
        self.assertEqual(res.status, "FAILED")

    def test_truncated_zip_failed(self):
        with TemporaryDirectory() as tmp:
            prs, slide = new_deck()
            add_text(slide, "Nội dung.")
            path = Path(tmp) / "trunc.pptx"
            prs.save(path)
            blob = path.read_bytes()
            path.write_bytes(blob[:len(blob) // 2])
            res = extract_pptx(path)
        self.assertEqual(res.status, "FAILED")

    def test_unsupported_extension(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text("hello", encoding="utf-8")
            res = extract_pptx(path)
        self.assertEqual(res.status, "UNSUPPORTED")

    def test_empty_deck_metadata_only(self):
        with TemporaryDirectory() as tmp:
            prs = Presentation()
            path = Path(tmp) / "empty.pptx"
            prs.save(path)
            res = extract_pptx(path)
        self.assertEqual(res.status, "METADATA_ONLY")
        self.assertEqual(res.page_count, 0)
        self.assertFalse(res.complete)

    def test_pause_raises_with_partial(self):
        prs = Presentation()
        for i in range(5):
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            add_text(slide, f"slide {i} " + "nội dung" * 50)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pause.pptx"
            prs.save(path)
            with self.assertRaises(PausedPpt) as ctx:
                extract_pptx(path, cancel=lambda: True)
        result = ctx.exception.result
        self.assertEqual(result.status, "PAUSED")
        self.assertEqual(result.mode, "INTERRUPTED")
        self.assertFalse(result.complete)

    def test_fill_ppt_record_enriches(self):
        prs, slide = new_deck()
        add_text(slide, "Nội dung cần tìm.")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fill.pptx"
            prs.save(path)
            record = silver_record("fill.pptx")
            res = fill_ppt_record(record, path)
        self.assertIn("ppt_adaptive", record["metadata"])
        self.assertEqual(record["metadata"]["ppt_adaptive"]["slide_count"], 1)
        self.assertEqual(res.page_count, 1)
        self.assertIn("Nội dung cần tìm", joined(res))

    def test_fill_ppt_record_pause_file(self):
        prs, slide = new_deck()
        add_text(slide, "Nội dung.")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "fill.pptx"
            prs.save(path)
            pause = Path(tmp) / "pause.request"
            pause.touch()
            with self.assertRaises(PausedPpt):
                fill_ppt_record(silver_record("fill.pptx"), path,
                                pause_file=pause)

    def test_deterministic(self):
        prs, slide = new_deck()
        add_text(slide, "Kết luận: chọn móng nông trên lớp sét pha.")
        add_table(slide, 5)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "det.pptx"
            prs.save(path)
            first = extract_pptx(path)
            second = extract_pptx(path)
        self.assertEqual(json.dumps(first.chunks, ensure_ascii=False, sort_keys=True),
                         json.dumps(second.chunks, ensure_ascii=False, sort_keys=True))
        self.assertEqual(first.processing["config_hash"],
                         second.processing["config_hash"])


class FillSilverWiringTests(unittest.TestCase):
    def _run(self, tmp, extra_args=(), pause=None):
        from silver_transfer import fill_silver
        raw = Path(tmp) / "raw"
        raw.mkdir()
        prs, slide = new_deck()
        add_text(slide, "Nội dung e2e cho slide kiểm thử.")
        prs.save(raw / "deck.pptx")
        tmpl = Path(tmp) / "template.jsonl"
        tmpl.write_text(json.dumps(silver_record("deck.pptx"),
                                   ensure_ascii=False) + "\n", encoding="utf-8")
        out = Path(tmp) / "silver.jsonl"
        argv = ["--raw-root", str(raw), "--template", str(tmpl),
                "--output", str(out), *extra_args]
        if pause:
            argv += ["--pause-file", str(pause)]
        fill_silver.main(argv)
        return json.loads(out.read_text(encoding="utf-8").splitlines()[0])

    def test_ppt_adaptive_flag_end_to_end(self):
        with TemporaryDirectory() as tmp:
            written = self._run(tmp, extra_args=["--ppt-adaptive"])
        self.assertEqual(written["status"], "SUCCESS")
        self.assertEqual(written["page_count"], 1)
        self.assertTrue(written["content_complete"])
        self.assertEqual(written["processing"]["parser_name"], "pptx-adaptive")
        self.assertIn("ppt_adaptive", written["metadata"])
        self.assertGreaterEqual(len(written["chunks"]), 1)

    def test_without_flag_legacy_path_unchanged(self):
        with TemporaryDirectory() as tmp:
            written = self._run(tmp)
        self.assertNotEqual(written["processing"]["parser_name"], "pptx-adaptive")
        self.assertNotIn("ppt_adaptive", written.get("metadata") or {})

    def test_pause_writes_paused_record_and_exit_75(self):
        with TemporaryDirectory() as tmp:
            pause = Path(tmp) / "pause.request"
            pause.touch()
            from silver_transfer import fill_silver
            with self.assertRaises(SystemExit) as ctx:
                self._run(tmp, extra_args=["--ppt-adaptive"], pause=pause)
            self.assertEqual(ctx.exception.code, 75)
            out = Path(tmp) / "silver.jsonl"
            written = json.loads(out.read_text(encoding="utf-8")
                                .splitlines()[0])
            self.assertEqual(written["status"], "PAUSED")
            self.assertFalse(written["content_complete"])
            self.assertIn("Tạm dừng", written["detail"])


if __name__ == "__main__":
    unittest.main()