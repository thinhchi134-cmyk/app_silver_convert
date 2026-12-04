#đọc tệp hình ảnh, trích xuất siêu dữ liệu về định dạng, kích thước và số khung. 
# Nếu có đối tượng OCR được cung cấp, cố gắng trích xuất văn bản từ hình ảnh.
#  Trả về danh sách các cụm văn bản (nếu có), metadata (None), thông tin chi tiết về hình ảnh và trạng thái xử lý.
def read(path, ext, ocr):
    chunks = []
    from PIL import Image
    try:
        with Image.open(path) as im:
            size = im.size
            fmt = im.format or ext[1:].upper()
            frames = getattr(im, 'n_frames', 1)
    except Image.DecompressionBombError:
        import pyvips
        header = pyvips.Image.new_from_file(str(path), access='sequential')
        size = (header.width, header.height)
        fmt = ext[1:].upper()
        frames = header.get('n-pages') if header.get_typeof('n-pages') else 1
    detail = f'Image metadata: format={fmt}; width={size[0]}; height={size[1]}; frames={frames}.'
    if ocr is not None:
        try:
            chunks = ocr.image(path)
        except Exception as error:
            detail += f' OCR failed: {type(error).__name__}.'
        else:
            if chunks:
                return chunks, None, detail + ' OCR text needs review.', 'PARTIAL', False
            detail += ' No OCR text passed the confidence filter.'
    return [], None, detail, 'METADATA_ONLY', False
