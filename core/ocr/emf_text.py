"""Read literal Unicode records in vector EMF. Fall back on mixed/unsupported content."""
from pathlib import Path
from struct import unpack_from


def native_lines(source):
    with Path(source).open("rb") as stream:
        data = stream.read(8 * 1024 * 1024 + 1)
    if not 88 <= len(data) <= 8 * 1024 * 1024 or data[40:44] != b" EMF":
        return []
    if unpack_from("<I", data, 48)[0] != len(data):
        return []
    offset = 0
    chunks = []
    while offset + 8 <= len(data):
        kind, size = unpack_from("<II", data, offset)
        if size < 8 or size % 4 or offset + size > len(data):
            return []
        if not offset and (kind != 1 or size < 88):
            return []
        if kind == 14:
            return chunks if offset + size == len(data) else []
        if kind == 84:
            if size < 76 or len(chunks) >= 10000:
                return []
            count, start, flags = unpack_from("<III", data, offset + 44)
            if flags & 0x10 or start < 76 or start + count * 2 > size:
                return []
            pos = offset + start
            try:
                text = data[pos:pos + count*2].decode("utf-16-le").strip()
            except UnicodeError:
                return []
            if text and not text.isprintable():
                return []
            if text:
                chunks.append({"page_number": None, "section_title": "EMF", "content": text,
                               "provenance": {"stage": "emf_text", "record_offset": offset,
                                              "coordinate_space": "emf_device",
                                              "bbox": unpack_from("<4i", data, offset + 8)}})
        elif kind not in {1, 9, 11, 15, 17, 18, 22, 24, 25, 27, 37, 39, 40, 42, 43, 54,
                          75, 82, 86, 87, 95}:
            return []
        offset += size
    return []
