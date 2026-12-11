# tao một từ điển đại diện cho một đoạn văn bản, bao gồm số đoạn, số trang (không xác định), tiêu đề phần và nội dung.
def chunk(n, text, label):
    return {'chunk_no': n, 'page_number': None, 'section_title': label, 'content': text}
