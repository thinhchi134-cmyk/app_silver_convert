"""Tests for the legacy office readers after the shape/textbox supplement:
docx_reader must additionally extract DrawingML/VML textbox content
(deduplicated against mc:Fallback, including nested boxes), headers,
footers, footnotes/endnotes and comments, while the base extraction of
plain documents stays byte-identical to the old behaviour. pptx_reader
must flatten nested group shapes and extract speaker notes."""
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

from docx import Document
from lxml import etree
from pptx import Presentation
from pptx.util import Inches

from core.readers import docx_reader, pptx_reader

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
WPS_NS = "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"
V_NS = "urn:schemas-microsoft-com:vml"
W = "{%s}" % W_NS

# AlternateContent with the SAME text in mc:Choice (wps) and mc:Fallback
# (v:textbox): a correct reader must emit it exactly once.
TEXTBOX_AC = f'''<w:p xmlns:w="{W_NS}" xmlns:mc="{MC_NS}">
 <w:r><mc:AlternateContent>
  <mc:Choice Requires="wps">
   <w:drawing xmlns:wps="{WPS_NS}"><wps:wsp><wps:txbx><w:txbxContent>
    <w:p><w:r><w:t>{'{text}'}</w:t></w:r></w:p>
   </w:txbxContent></wps:txbx></wps:wsp></w:drawing>
  </mc:Choice>
  <mc:Fallback>
   <w:pict xmlns:v="{V_NS}"><v:shape><v:textbox><w:txbxContent>
    <w:p><w:r><w:t>{'{text}'}</w:t></w:r></w:p>
   </w:txbxContent></v:textbox></v:shape></w:pict>
  </mc:Fallback>
 </mc:AlternateContent></w:r>
</w:p>'''

# Outer textbox whose paragraph hosts an inner textbox (nested boxes):
# outer text and inner text must each appear exactly once.
TEXTBOX_NESTED = f'''<w:p xmlns:w="{W_NS}" xmlns:mc="{MC_NS}">
 <w:r><mc:AlternateContent>
  <mc:Choice Requires="wps">
   <w:drawing xmlns:wps="{WPS_NS}"><wps:wsp><wps:txbx><w:txbxContent>
    <w:p>
     <w:r><w:t>OUTER BOX</w:t></w:r>
     <w:r><w:drawing xmlns:wps="{WPS_NS}"><wps:wsp><wps:txbx><w:txbxContent>
       <w:p><w:r><w:t>INNER BOX</w:t></w:r></w:p>
     </w:txbxContent></wps:txbx></wps:wsp></w:drawing></w:r>
    </w:p>
   </w:txbxContent></wps:txbx></wps:wsp></w:drawing>
  </mc:Choice>
  <mc:Fallback>
   <w:pict xmlns:v="{V_NS}"><v:shape><v:textbox><w:txbxContent>
    <w:p><w:r><w:t>OUTER BOX</w:t></w:r></w:p>
   </w:txbxContent></v:textbox></v:shape></w:pict>
  </mc:Fallback>
 </mc:AlternateContent></w:r>
</w:p>'''

FOOTNOTES_XML = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:footnotes xmlns:w="{W_NS}">
 <w:footnote w:id="0" w:type="separator"><w:p><w:r><w:separator/></w:r></w:p></w:footnote>
 <w:footnote w:id="1"><w:p><w:r><w:t>First footnote body</w:t></w:r></w:p></w:footnote>
 <w:footnote w:id="2" w:type="continuationSeparator"><w:p><w:r><w:t>SKIP ME</w:t></w:r></w:p></w:footnote>
</w:footnotes>'''

COMMENTS_XML = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:comments xmlns:w="{W_NS}">
 <w:comment w:id="1" w:author="Reviewer"><w:p><w:r><w:t>Review comment text</w:t></w:r></w:p></w:comment>
</w:comments>'''


def _patch_docx(path, document_xml=None, additions=None):
    """Rewrite a docx zip in place: optionally replace word/document.xml
    with raw bytes and add extra parts (footnotes/comments)."""
    with zipfile.ZipFile(str(path)) as archive:
        data = {info.filename: archive.read(info.filename)
                for info in archive.infolist()}
    if document_xml is not None:
        data['word/document.xml'] = document_xml
    for name, blob in (additions or {}).items():
        data[name] = blob
    with zipfile.ZipFile(str(path), 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, blob in data.items():
            archive.writestr(name, blob)


def _inject_paragraphs(path, xml_fragments):
    root = etree.fromstring(_read_part(path, 'word/document.xml'))
    body = root.find(W + 'body')
    for fragment in xml_fragments:
        body.append(etree.fromstring(fragment.encode('utf-8')))
    blob = etree.tostring(root, xml_declaration=True, encoding='UTF-8',
                          standalone=True)
    _patch_docx(path, document_xml=blob)


def _read_part(path, name):
    with zipfile.ZipFile(str(path)) as archive:
        return archive.read(name)


def _docx_by_chunks(chunks):
    return {c['section_title']: c['content'] for c in chunks}


class DocxReaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _make(self, name='doc.docx'):
        return self.dir / name

    def test_plain_docx_base_unchanged(self):
        path = self._make()
        doc = Document()
        doc.add_paragraph('Hello world')
        doc.add_paragraph('Second line')
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = 'A'
        table.cell(0, 1).text = 'B'
        table.cell(1, 0).text = 'C'
        table.cell(1, 1).text = 'D'
        doc.save(str(path))
        chunks, pages, detail, status, complete = docx_reader.read(path, '.docx', None)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['section_title'], 'Document text')
        self.assertEqual(chunks[0]['content'],
                         'Hello world\nSecond line\nA | B\nC | D')
        self.assertEqual(pages, None)
        self.assertEqual(complete, False)
        self.assertEqual(status, 'SUCCESS')
        self.assertEqual(detail, 'Embedded images not visually described.')

    def test_textbox_extracted_once_despite_fallback(self):
        path = self._make()
        doc = Document()
        doc.add_paragraph('Body paragraph')
        doc.save(str(path))
        _inject_paragraphs(path, [TEXTBOX_AC.format(text=escape('ORG CHART LINE'))])
        chunks, _, detail, status, _ = docx_reader.read(path, '.docx', None)
        by_label = _docx_by_chunks(chunks)
        self.assertEqual(by_label['Document text'], 'Body paragraph')
        self.assertEqual(by_label['Textbox text'].count('ORG CHART LINE'), 1)
        self.assertIn('Textbox text', detail)
        self.assertEqual(status, 'SUCCESS')

    def test_nested_textboxes_each_once(self):
        path = self._make()
        doc = Document()
        doc.save(str(path))
        _inject_paragraphs(path, [TEXTBOX_NESTED])
        chunks, _, _, _, _ = docx_reader.read(path, '.docx', None)
        text = _docx_by_chunks(chunks)['Textbox text']
        self.assertEqual(text.count('OUTER BOX'), 1)
        self.assertEqual(text.count('INNER BOX'), 1)

    def test_header_and_footer(self):
        path = self._make()
        doc = Document()
        doc.add_paragraph('Body')
        section = doc.sections[0]
        section.header.is_linked_to_previous = False
        section.header.paragraphs[0].text = 'Company header line'
        section.footer.is_linked_to_previous = False
        section.footer.paragraphs[0].text = 'Confidential footer'
        doc.save(str(path))
        chunks, _, _, status, _ = docx_reader.read(path, '.docx', None)
        by_label = _docx_by_chunks(chunks)
        self.assertEqual(by_label['Document text'], 'Body')
        self.assertIn('Company header line', by_label['Header text'])
        self.assertIn('Confidential footer', by_label['Footer text'])
        self.assertEqual(status, 'SUCCESS')

    def test_footnote_separator_skipped_and_comment(self):
        path = self._make()
        doc = Document()
        doc.save(str(path))
        _patch_docx(path, additions={'word/footnotes.xml': FOOTNOTES_XML.encode('utf-8'),
                                     'word/comments.xml': COMMENTS_XML.encode('utf-8')})
        chunks, _, _, _, _ = docx_reader.read(path, '.docx', None)
        by_label = _docx_by_chunks(chunks)
        self.assertEqual(by_label['Footnote text'], 'First footnote body')
        self.assertNotIn('SKIP ME', by_label['Footnote text'])
        self.assertEqual(by_label['Comment text'], 'Review comment text')

    def test_empty_docx_is_metadata_only(self):
        path = self._make()
        Document().save(str(path))
        chunks, pages, detail, status, complete = docx_reader.read(path, '.docx', None)
        self.assertEqual(chunks, [])
        self.assertEqual(pages, None)
        self.assertEqual(status, 'METADATA_ONLY')
        self.assertEqual(complete, False)

    def test_registry_dispatch(self):
        from core.readers.registry import extract
        path = self._make()
        doc = Document()
        doc.add_paragraph('Registry route')
        doc.save(str(path))
        chunks, pages, detail, status, complete = extract(path, detected_extension='.docx')
        self.assertEqual(status, 'SUCCESS')
        self.assertEqual(chunks[0]['content'], 'Registry route')


class PptxReaderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_plain_pptx_unchanged(self):
        path = self.dir / 'plain.pptx'
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
        box.text_frame.text = 'Slide one title'
        prs.save(str(path))
        chunks, pages, detail, status, complete = pptx_reader.read(path, '.pptx', None)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]['section_title'], 'Slide text')
        self.assertEqual(chunks[0]['content'], 'Slide one title')
        self.assertEqual(chunks[0]['page_number'], 1)
        self.assertEqual(pages, 1)
        self.assertEqual(status, 'SUCCESS')
        self.assertEqual(complete, False)
        self.assertEqual(detail, 'Embedded slide images not visually described.')

    def test_nested_group_shapes_flattened(self):
        path = self.dir / 'grouped.pptx'
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        deep = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(2), Inches(1))
        deep.text_frame.text = 'Deep inside group'
        inner = slide.shapes.add_group_shape([deep])
        top = slide.shapes.add_textbox(Inches(1), Inches(3), Inches(2), Inches(1))
        top.text_frame.text = 'Top of outer group'
        inner.shapes.add_group_shape([top])
        slide.shapes.add_textbox(Inches(6), Inches(1), Inches(2), Inches(1)).text_frame.text = 'Plain shape'
        prs.save(str(path))
        chunks, pages, _, _, _ = pptx_reader.read(path, '.pptx', None)
        self.assertEqual(len(chunks), 1)
        content = chunks[0]['content']
        for expected in ('Deep inside group', 'Top of outer group', 'Plain shape'):
            self.assertEqual(content.count(expected), 1, expected)
        self.assertEqual(pages, 1)

    def test_notes_become_separate_chunk(self):
        path = self.dir / 'notes.pptx'
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)).text_frame.text = 'Title'
        slide.notes_slide.notes_text_frame.text = 'Speaker note for slide one.'
        prs.save(str(path))
        chunks, pages, detail, status, _ = pptx_reader.read(path, '.pptx', None)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]['section_title'], 'Slide text')
        self.assertEqual(chunks[1]['section_title'], 'Slide notes')
        self.assertEqual(chunks[1]['content'], 'Speaker note for slide one.')
        self.assertEqual(chunks[1]['page_number'], 1)
        self.assertIn('ghi chú diễn giả', detail)
        self.assertEqual(pages, 1)
        self.assertEqual(status, 'SUCCESS')

    def test_registry_dispatch(self):
        from core.readers.registry import extract
        path = self.dir / 'route.pptx'
        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)).text_frame.text = 'Route works'
        prs.save(str(path))
        chunks, pages, _, status, _ = extract(path, detected_extension='.pptx')
        self.assertEqual(status, 'SUCCESS')
        self.assertEqual(chunks[0]['content'], 'Route works')


if __name__ == '__main__':
    unittest.main()