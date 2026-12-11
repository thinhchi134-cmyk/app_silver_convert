"""Split extracted text at readable boundaries before writing Silver."""

import re
#tạo các cụm chữ từ văn bản đã trích xuất, ưu tiên các ranh giới trong nửa sau của văn bản. Giới hạn số ký tự tối đa cho mỗi cụm là 1000.
# Các ranh giới ưu tiên: dòng trống, xuống dòng, dấu câu kết thúc câu, khoảng trắng.
MAX_CHUNK_CHARS = 1000
BOUNDARIES = (
    re.compile(r"\n[ \t]*\n"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?])\s+"),
    re.compile(r"\s+"),
)

# tách văn bản thành các cụm chữ, ưu tiên các ranh giới trong nửa sau của văn bản. Nếu không tìm thấy ranh giới, cắt tại MAX_CHUNK_CHARS.
def split_text(text):
    """Preserve the extracted text and prefer boundaries in the latter half."""
    start = 0
    while len(text) - start > MAX_CHUNK_CHARS:
        window = text[start:start + MAX_CHUNK_CHARS]
        cut = MAX_CHUNK_CHARS
        for pattern in BOUNDARIES:
            matches = list(pattern.finditer(window, MAX_CHUNK_CHARS // 2))
            if matches:
                cut = matches[-1].end()
                break
        yield text[start:start + cut]
        start += cut
    if start < len(text):
        yield text[start:]

# tách các cụm chữ từ danh sách các bản ghi, thêm số thứ tự cho từng cụm và loại bỏ các cụm trống.
def split_chunks(chunks):
    result = []
    for chunk in chunks:
        for part in split_text(chunk["content"]):
            if part.strip():
                result.append({**chunk, "chunk_no": len(result) + 1, "content": part})
    return result
