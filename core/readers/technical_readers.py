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
ETABS_EXPORT_MARKERS = (b"ETABS", b"PROGRAM CONTROL", b"TABLE:  PROGRAM CONTROL")


def _looks_like_etabs_export(path):
    """Require textual ETABS evidence before associating an export with an EDB."""
    try:
        with path.open("rb") as stream:
            sample = stream.read(65536)
    except OSError:
        return False
    if not sample or b"\x00" in sample:
        return False
    printable = sum(byte in (9, 10, 12, 13) or 32 <= byte <= 126 or byte >= 160 for byte in sample)
    return printable / len(sample) >= 0.9 and any(marker in sample.upper() for marker in ETABS_EXPORT_MARKERS)


def read_edb(path, ocr):
    """Read a validated same-stem ETABS text export, otherwise keep EDB metadata."""
    candidates = [path.with_suffix(suffix) for suffix in (".e2k", ".$et", ".E2K", ".$ET")]
    stale = []
    for companion in dict.fromkeys(candidates):
        if not companion.is_file() or companion.resolve().parent != path.parent.resolve():
            continue
        if companion.stem.casefold() != path.stem.casefold():
            continue
        if companion.stat().st_mtime_ns < path.stat().st_mtime_ns:
            stale.append(companion.name)
            continue
        if not _looks_like_etabs_export(companion):
            continue
        chunks, pages, detail, status, complete = text_reader.read_code(
            companion, companion.suffix.casefold(), ocr,
        )
        if chunks:
            for item in chunks:
                item["section_title"] = f"ETABS export · {item.get('section_title') or companion.name}"
            return (
                chunks, pages,
                f"Đã đọc bản xuất ETABS {companion.name}; cùng thư mục, cùng tên mô hình và có dấu hiệu nội dung ETABS. {detail}",
                "PARTIAL", False,
            )

    with path.open("rb") as stream:
        header = stream.read(16).hex(" ")
    size = path.stat().st_size
    content = f"Tệp EDB {path.name}; kích thước {size} byte; header 16 byte: {header or '(rỗng)'}."
    notes = ["Chưa trích xuất được nội dung mô hình EDB độc lập."]
    if stale:
        notes.append(f"Bỏ qua bản xuất cũ hơn EDB: {', '.join(stale)}.")
    notes.append("Chỉ ghép khi có bản .e2k hoặc .$ET cùng thư mục, cùng tên mô hình, mới hơn và có nội dung nhận diện ETABS.")
    return [chunk(1, content, "Metadata EDB")], None, " ".join(notes), "METADATA_ONLY", False


def companion_candidates(path, ext):
    for suffix in EXPORTS[ext]:
        yield path.with_name(path.name + suffix)
    if ext in CSI_MODELS:
        for suffix in EXPORTS[ext]:
            yield path.with_suffix(suffix)


def read_export(path, ext, ocr):
    notes = []
    candidates = dict.fromkeys(
        candidate.with_suffix(suffix)
        for candidate in companion_candidates(path, ext)
        for suffix in (candidate.suffix, candidate.suffix.upper())
    )
    for companion in candidates:
        if not companion.is_file() or companion.resolve().parent != path.parent.resolve():
            continue
        if companion.stat().st_mtime_ns < path.stat().st_mtime_ns:
            notes.append(f"Export {companion.name} is older than the source file.")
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
        if chunks:
            return (
                chunks, pages,
                f"Extracted from companion {companion.name}; same folder and base filename. {detail}".strip(),
                "PARTIAL", False,
            ), notes
        notes.append(f"Could not extract content from companion {companion.name}: {detail}")
    return None, notes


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
    if ext == ".edb":
        return read_edb(path, ocr)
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

    exported, export_notes = read_export(path, ext, ocr)
    if exported is not None:
        return exported
    if ext == ".dwf":
        titles = dwf_package(path)
        if titles:
            chunks = [
                chunk(index, f"Tệp DWF {path.name}; sheet: {title}", "DWF sheet")
                for index, title in enumerate(titles, 1)
            ]
            return chunks, None, "Đã đọc tên sheet trong manifest DWF.", "PARTIAL", False
    if export_notes:
        detail += " " + " ".join(export_notes[:10])
    choices = " hoặc ".join(candidate.name for candidate in companion_candidates(path, ext))
    metadata = (
        f"Tệp {path.name}; định dạng {ext[1:].upper()}; kích thước {path.stat().st_size} byte. "
        f"{detail} Bản xuất phù hợp có thể là {choices}."
    )
    return [chunk(1, metadata, f"Metadata {ext[1:].upper()}")], None, metadata, "METADATA_ONLY", False
