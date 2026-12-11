from .base_reader import chunk

# đọc tệp DOCX, trích xuất văn bản từ các đoạn và bảng, kết hợp chúng thành một chuỗi duy nhất.
#  Nếu có văn bản, trả về một danh sách chứa một cụm với số đoạn là 1, nhãn là "Document text" và nội dung là văn bản đã kết hợp. 
# Nếu không có văn bản, trả về danh sách rỗng. Cũng trả về None cho metadata, thông báo về hình ảnh nhúng và trạng thái.
def read(path, ext, ocr):
    chunks = []
    from docx import Document
    doc = Document(str(path))
    blocks = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            blocks.append(' | '.join(c.text for c in row.cells))
    joined = '\n'.join(blocks)
    if joined.strip(): chunks = [chunk(1,joined,'Document text')]
    return chunks,None,'Embedded images not visually described.','SUCCESS' if chunks else 'METADATA_ONLY',False
