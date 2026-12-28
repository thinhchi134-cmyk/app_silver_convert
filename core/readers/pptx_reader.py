from .base_reader import chunk

# PPTX: văn bản nằm không chỉ ở các hình dạng cấp cao nhất của slide — hình
# dạng lồng trong nhóm (group shape) bị bỏ sót nếu chỉ duyệt slide.shapes,
# và ghi chú của diễn giả (notes slide) là một phần nội dung riêng. Reader
# này duyệt đệ quy group shape (giới hạn chiều sâu 6) và tách ghi chú thành
# cụm "Slide notes" có số trang.

_GROUP_MAX_DEPTH = 6


def _walk_shapes(shapes, depth=0):
    """Duyệt toàn bộ hình dạng của một slide, làm phẳng group shape lồng nhau
    (nhóm không có text riêng nên chỉ cần con của nó)."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE
    for shape in shapes:
        try:
            is_group = depth < _GROUP_MAX_DEPTH and shape.shape_type == MSO_SHAPE_TYPE.GROUP
        except (AttributeError, NotImplementedError):
            is_group = False
        if is_group:
            yield from _walk_shapes(shape.shapes, depth + 1)
        else:
            yield shape


def read(path, ext, ocr):
    chunks = []
    from pptx import Presentation
    prs = Presentation(str(path))
    page_count = len(prs.slides)
    notes_count = 0
    for i, slide in enumerate(prs.slides):
        pieces = []
        for shape in _walk_shapes(slide.shapes):
            if getattr(shape, 'has_text_frame', False) and shape.text.strip():
                pieces.append(shape.text)
            if getattr(shape, 'has_table', False) and shape.has_table:
                for row in shape.table.rows:
                    pieces.append(' | '.join(cell.text for cell in row.cells))
        if pieces:
            c = chunk(len(chunks) + 1, '\n'.join(pieces), 'Slide text')
            c['page_number'] = i + 1
            chunks.append(c)
        if slide.has_notes_slide:
            frame = slide.notes_slide.notes_text_frame
            if frame is not None and frame.text.strip():
                c = chunk(len(chunks) + 1, frame.text.strip(), 'Slide notes')
                c['page_number'] = i + 1
                chunks.append(c)
                notes_count += 1
    detail = 'Embedded slide images not visually described.'
    if notes_count:
        detail += f' Đã bổ sung ghi chú diễn giả của {notes_count} slide.'
    return chunks, page_count, detail, 'SUCCESS' if chunks else 'METADATA_ONLY', False