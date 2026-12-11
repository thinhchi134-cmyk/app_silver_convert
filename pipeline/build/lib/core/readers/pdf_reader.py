from .base_reader import chunk


def read_xps(path, ext, ocr):
    return read(path, ext, ocr, filetype="xps")

# xử lý tệp PDF, trích xuất văn bản từ các trang có văn bản nhúng bằng pymupdf. Nếu một trang không có văn bản nhúng và đối tượng OCR được cung cấp, cố gắng trích xuất văn bản bằng OCR.
def read(path, ext, ocr, *, filetype=None):
    chunks = []
    import fitz
    scanned_pages = 0
    errors = []
    with fitz.open(path, filetype=filetype) as doc:
        page_count = len(doc)
        for i, page in enumerate(doc):
            text = page.get_text('text')
            if text.strip():
                c = chunk(len(chunks)+1, text, 'XPS sheet text' if filetype == "xps" else 'PDF text')
                c['page_number'] = i + 1
                chunks.append(c)
            else:
                scanned_pages += 1
                if ocr is not None:
                    try:
                        chunks.extend(ocr.pdf_page(page))
                    except Exception as error:
                        errors.append(f'{i + 1} ({type(error).__name__})')
    if scanned_pages and ocr is not None:
        detail = f'OCR attempted on {scanned_pages} pages without embedded text; review for completeness.'
        if errors:
            detail += ' OCR failed on pages: ' + ', '.join(errors) + '.'
        return chunks, page_count, detail, 'PARTIAL' if chunks else 'METADATA_ONLY', False
    state = 'SUCCESS' if chunks else 'METADATA_ONLY'
    detail = 'Some or all pages lack embedded text; check for scans.' if scanned_pages else ''
    return chunks, page_count, detail, state, bool(chunks) and not scanned_pages
