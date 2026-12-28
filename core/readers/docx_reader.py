from .base_reader import chunk

# DOCX không chỉ có văn bản trong các đoạn và bảng của thân tài liệu: nội dung
# textbox/shape (w:txbxContent bên trong w:drawing hoặc v:textbox), header,
# footer, footnote, endnote và comment hoàn toàn vô hình với python-docx.
# Reader này giữ nguyên trích xuất cơ sở cũ (đoạn + bảng của thân tài liệu)
# rồi bổ sung các phần ẩn bằng cách đọc trực tiếp các thành phần XML của
# package DOCX (chỉ trong bộ nhớ, không ghi tệp). mc:Fallback bị loại bỏ
# trước khi thu hoạch textbox để văn bản trùng lặp trong mc:AlternateContent
# không xuất hiện hai lần. Trích xuất bổ sung thất bại thì bỏ qua, không ảnh
# hưởng phần cơ sở.

W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
MC = '{http://schemas.openxmlformats.org/markup-compatibility/2006}'


def _para_text(p):
    """Văn bản hiển thị của một đoạn w:p: w:t nối lại, w:tab -> '\\t',
    w:br/w:cr -> '\\n'. Việc duyệt dừng tại w:txbxContent lồng nhau — văn bản
    của box lồng được thu hoạch kèm các đoạn văn bản của chính nó nên không
    bị lặp. Văn bản bị xóa (w:delText) và mã trường (w:instrText) nằm ở thẻ
    khác nên tự động bị loại."""
    parts = []

    def walk(node):
        for child in node:
            if child.tag == W + 'txbxContent':
                continue
            if child.tag == W + 't':
                parts.append(child.text or '')
            elif child.tag == W + 'tab':
                parts.append('\t')
            elif child.tag in (W + 'br', W + 'cr'):
                parts.append('\n')
            else:
                walk(child)

    walk(p)
    return ''.join(parts)


def _nearest(node, tag):
    parent = node.getparent()
    while parent is not None:
        if parent.tag == tag:
            return parent
        parent = parent.getparent()
    return None


def _strip_fallback(root):
    for fb in list(root.iter(MC + 'Fallback')):
        parent = fb.getparent()
        if parent is not None:
            parent.remove(fb)


def _supplement(path):
    """Trả về danh sách (nhãn, văn bản) cho các phần python-docx không đọc
    được: Textbox text, Header text, Footer text, Footnote/Endnote/Comment text."""
    added = []
    try:
        import zipfile
        from lxml import etree

        def parse(data):
            try:
                return etree.fromstring(data, etree.XMLParser(
                    resolve_entities=False, no_network=True, load_dtd=False,
                    dtd_validation=False, huge_tree=False))
            except etree.XMLSyntaxError:
                return etree.fromstring(data, etree.XMLParser(
                    recover=True, resolve_entities=False, no_network=True))

        with zipfile.ZipFile(str(path)) as archive:
            names = {info.filename for info in archive.infolist()}

            # 1) textbox/shape trong thân tài liệu: mọi đoạn văn có tổ tiên
            #    gần nhất là w:txbxContent (textbox lồng nhau mỗi đoạn chỉ
            #    xuất hiện một lần)
            if 'word/document.xml' in names:
                root = parse(archive.read('word/document.xml'))
                _strip_fallback(root)
                lines = []
                for p in root.iter(W + 'p'):
                    if _nearest(p, W + 'txbxContent') is None:
                        continue
                    text = _para_text(p).strip()
                    if text:
                        lines.append(text)
                if lines:
                    added.append(('Textbox text', '\n'.join(lines)))

            # 2) header/footer (mỗi thành phần một cụm)
            for part in sorted(names):
                base = part.rsplit('/', 1)[-1]
                if not part.startswith('word/') or not part.endswith('.xml'):
                    continue
                if not (base.startswith('header') or base.startswith('footer')):
                    continue
                root = parse(archive.read(part))
                _strip_fallback(root)
                lines = []
                for p in root.iter(W + 'p'):
                    text = _para_text(p).strip()
                    if text:
                        lines.append(text)
                if lines:
                    label = 'Header text' if base.startswith('header') else 'Footer text'
                    added.append((label, '\n'.join(lines)))

            # 3) footnote/endnote/comment (mỗi thành phần một cụm)
            for part, tag, label in (
                    ('word/footnotes.xml', W + 'footnote', 'Footnote text'),
                    ('word/endnotes.xml', W + 'endnote', 'Endnote text'),
                    ('word/comments.xml', W + 'comment', 'Comment text')):
                if part not in names:
                    continue
                root = parse(archive.read(part))
                lines = []
                for note in root.iter(tag):
                    if (note.get(W + 'type') or '') in ('separator', 'continuationSeparator'):
                        continue
                    text = '\n'.join(t for t in (_para_text(p).strip()
                                                 for p in note.iter(W + 'p')) if t)
                    if text:
                        lines.append(text)
                if lines:
                    added.append((label, '\n'.join(lines)))
    except Exception:
        pass  # bổ sung hỏng thì giữ phần cơ sở, không làm fail cả tệp
    return added


def read(path, ext, ocr):
    chunks = []
    from docx import Document
    doc = Document(str(path))
    blocks = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            blocks.append(' | '.join(c.text for c in row.cells))
    joined = '\n'.join(blocks)
    detail = 'Embedded images not visually described.'
    if joined.strip():
        chunks.append(chunk(1, joined, 'Document text'))
    added = _supplement(path)
    if added:
        for label, text in added:
            chunks.append(chunk(len(chunks) + 1, text, label))
        detail += ' Đã bổ sung trích xuất: ' + ', '.join(
            label for label, _ in added) + '.'
    return chunks, None, detail, 'SUCCESS' if chunks else 'METADATA_ONLY', False