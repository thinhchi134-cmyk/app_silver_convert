"""Đọc văn bản và biểu thức trong worksheet XML của Mathcad."""

from .base_reader import chunk


def read(path, ext, ocr):
    from defusedxml import ElementTree

    root = ElementTree.parse(path).getroot()
    namespace, _, name = root.tag.rpartition("}")
    if name != "worksheet" or not any(vendor in namespace.casefold() for vendor in ("mathcad", "mathsoft")):
        return [], None, "XML chưa xác nhận được là worksheet Mathcad.", "UNSUPPORTED", False
    chunks = []
    for region in root.iter():
        if region.tag.rsplit("}", 1)[-1] != "region":
            continue
        for item in region:
            kind = item.tag.rsplit("}", 1)[-1]
            if kind == "text":
                content = " ".join(part.strip() for part in item.itertext() if part.strip())
            elif kind == "math":
                content = ElementTree.tostring(item, encoding="unicode")
            else:
                continue
            if content:
                label = "Ghi chú Mathcad" if kind == "text" else "Công thức Mathcad (XML)"
                chunks.append(chunk(len(chunks) + 1, content, label))
    return chunks, None, "Trích nội dung vùng văn bản và công thức đã lưu.", "PARTIAL" if chunks else "METADATA_ONLY", False
