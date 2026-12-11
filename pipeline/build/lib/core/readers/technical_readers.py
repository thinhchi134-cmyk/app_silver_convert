"""Đọc tài liệu CAD/BIM và các bản xuất đi kèm."""

from pathlib import PurePosixPath
from zipfile import ZipFile, is_zipfile

from xml.etree.ElementTree import ParseError

from . import ifc_reader, pdf_reader, text_reader
from .base_reader import chunk


EXPORTS = {
    ".dwf": (".pdf",),
    ".dwfx": (".pdf",),
    ".rfa": (".ifc", ".pdf"),
    ".rte": (".ifc", ".pdf"),
    ".dgn": (".dxf", ".pdf"),
    ".skp": (".dxf", ".pdf"),
    ".edb": (".e2k", ".$et"),
    ".fdb": (".f2k",),
    ".sdb": (".$2k", ".s2k"),
    ".mcdx": (".pdf",),
    ".cpt": (".pdf",),
}
EXTENSIONS = frozenset(EXPORTS)
CSI_MODELS = frozenset({".edb", ".fdb", ".sdb"})


def companion_candidates(path, ext):
    for suffix in EXPORTS[ext]:
        yield path.with_name(path.name + suffix)
    if ext in CSI_MODELS:
        for suffix in EXPORTS[ext]:
            yield path.with_suffix(suffix)


def read_export(path, ext, ocr):
    stale = []
    candidates = dict.fromkeys(
        candidate.with_suffix(suffix)
        for candidate in companion_candidates(path, ext)
        for suffix in (candidate.suffix, candidate.suffix.upper())
    )
    for companion in candidates:
        if not companion.is_file() or companion.resolve().parent != path.parent.resolve():
            continue
        if companion.stat().st_mtime_ns < path.stat().st_mtime_ns:
            stale.append(companion.name)
            continue
        suffix = companion.suffix.casefold()
        if suffix == ".dxf":
            from core.converters.cad.oda_converter import read_dxf_modelspace

            result = read_dxf_modelspace(companion)
        elif suffix == ".ifc":
            result = ifc_reader.read(companion)
        elif suffix in text_reader.CODE_EXTENSIONS:
            result = text_reader.read_code(companion, suffix, ocr)
        else:
            result = pdf_reader.read(companion, suffix, ocr)
        chunks, pages, detail, status, _ = result
        state = "PARTIAL" if chunks else status
        return (chunks, pages, f"Nguồn dẫn xuất: {companion.name}. {detail}".strip(), state, False), stale
    return None, stale


def dwf_package(path):
    if not is_zipfile(path):
        return []
    from defusedxml import ElementTree
    from defusedxml.common import DefusedXmlException

    with ZipFile(path) as archive:
        manifest = next((entry for entry in archive.infolist()
                         if PurePosixPath(entry.filename).name.casefold() == "manifest.xml"), None)
        if not manifest or manifest.file_size > 1024 * 1024:
            return []
        try:
            with archive.open(manifest) as stream:
                document = ElementTree.fromstring(stream.read(1024 * 1024 + 1))
        except (ParseError, DefusedXmlException):
            return []
    titles = []
    for element in document.iter():
        if element.tag.rsplit("}", 1)[-1].casefold() != "section":
            continue
        title = next((value for name, value in element.attrib.items()
                      if name.rsplit("}", 1)[-1].casefold() == "title" and value.strip()), None)
        if title:
            titles.append(title.strip()[:250])
        if len(titles) == 200:
            break
    return list(dict.fromkeys(titles))


def read(path, ext, ocr):
    if ext == ".dwfx":
        import pymupdf

        try:
            chunks, pages, detail, _, _ = pdf_reader.read_xps(path, ext, ocr)
        except pymupdf.FileDataError:
            detail = "Chưa mở được gói DWFx bằng bộ đọc XPS."
        else:
            if chunks:
                return chunks, pages, f"Đã đọc chữ từ các sheet DWFx. {detail}".strip(), "PARTIAL", False
            detail = "Gói DWFx chưa có chữ trích xuất được."
    else:
        detail = f"Tệp kỹ thuật {ext[1:].upper()}."

    exported, stale = read_export(path, ext, ocr)
    if exported is not None:
        return exported
    if ext == ".dwf":
        titles = dwf_package(path)
        if titles:
            chunks = [chunk(index, title, "DWF sheet") for index, title in enumerate(titles, 1)]
            return chunks, None, "Đã đọc tên sheet trong manifest DWF.", "PARTIAL", False
    if stale:
        detail += f" Bản xuất cũ hơn nguồn: {', '.join(stale)}."
    choices = " hoặc ".join(candidate.name for candidate in companion_candidates(path, ext))
    return [], None, f"{detail} Có thể đặt bản xuất cạnh nguồn với tên {choices}.", "METADATA_ONLY", False
