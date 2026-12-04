from .base_reader import chunk


def read(path, ext, ocr):
    chunks = []
    content = path.read_text(encoding='utf-8-sig', errors='replace')
    if content.strip():
        chunks = [chunk(1, content, 'Extracted text')]
    return chunks, None, '', 'SUCCESS', bool(chunks)
