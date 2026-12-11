"""Trích tĩnh mã VBA từ dự án CAD dạng OLE."""

from .base_reader import chunk


def read(path, ext, ocr):
    with path.open("rb") as stream:
        if stream.read(8) != bytes.fromhex("d0cf11e0a1b11ae1"):
            return [], None, "DVB chưa khớp chữ ký container OLE.", "UNSUPPORTED", False
    try:
        from oletools.olevba import VBA_Parser
    except ImportError:
        return [], None, "Cần oletools để trích mã VBA.", "UNSUPPORTED", False
    parser = VBA_Parser(str(path))
    try:
        chunks = [
            chunk(index, code, module[:200])
            for index, (_, _, module, code) in enumerate(parser.extract_macros(), 1)
            if code and code.strip()
        ]
    finally:
        parser.close()
    return chunks, None, "Đã kiểm tra tĩnh dự án VBA.", "PARTIAL" if chunks else "METADATA_ONLY", False
