from .base_reader import chunk
# xử lý tệp PPTX, trích xuất văn bản từ các hình dạng và bảng trên các trang trình chiếu, kết hợp chúng thành một chuỗi duy nhất cho mỗi trang.
#  Nếu có văn bản, trả về một danh sách các cụm với số đoạn tăng dần, nhãn là "Slide text" và nội dung là văn bản đã kết hợp.
# Nếu không có văn bản, trả về danh sách rỗng. Cũng trả về số lượng trang, thông báo về hình ảnh nhúng và trạng thái.   
def read(path, ext, ocr):
    chunks = []
    from pptx import Presentation
    prs = Presentation(str(path))
    page_count = len(prs.slides)
    for i, slide in enumerate(prs.slides):
        pieces = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text.strip(): pieces.append(shape.text)
            if shape.has_table:
                for row in shape.table.rows:
                    pieces.append(' | '.join(cell.text for cell in row.cells))
        if pieces:
            c = chunk(len(chunks)+1, '\n'.join(pieces), 'Slide text')
            c['page_number'] = i + 1
            chunks.append(c)
    return chunks, page_count, 'Embedded slide images not visually described.', 'SUCCESS' if chunks else 'METADATA_ONLY', False
