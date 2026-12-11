import codecs

from .base_reader import chunk

#đọc những file code bằng cách xác định mã hóa, kiểm tra ký tự điều khiển nhị phân và tạo ra một cụm duy nhất với số đoạn là 1, nhãn là "Source text" và nội dung là văn bản đã trích xuất.
CODE_EXTENSIONS = {
    ".lsp", ".f2k", ".e2k", ".js", ".css", ".bat", ".cmd", ".ps1",
    ".c", ".h", ".cpp", ".cs", ".java", ".ts", ".sh", ".ini", ".cfg",
    ".$et", ".$2k", ".s2k",
}


def read_code(path, ext, ocr):
    data = path.read_bytes()
    try:
        if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            content = data.decode("utf-32")
        elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
            content = data.decode("utf-16")
        else:
            try:
                content = data.decode("utf-8-sig")
            except UnicodeDecodeError:
                content = data.decode("cp1252")
    except UnicodeDecodeError:
        return [], None, "Chưa xác định được mã hóa văn bản.", "UNSUPPORTED", False
    if any(ord(char) < 32 and char not in "\t\n\r\f" for char in content):
        return [], None, "Tệp có ký tự điều khiển nhị phân, chưa xác nhận là văn bản.", "UNSUPPORTED", False
    if not content.strip():
        return [], None, "Tệp không có nội dung văn bản.", "METADATA_ONLY", False
    return [chunk(1, content, "Source text")], None, "", "SUCCESS", True


def read(path, ext, ocr):
    chunks = []
    content = path.read_text(encoding='utf-8-sig', errors='replace')
    if content.strip():
        chunks = [chunk(1, content, 'Extracted text')]
    return chunks, None, '', 'SUCCESS', bool(chunks)
