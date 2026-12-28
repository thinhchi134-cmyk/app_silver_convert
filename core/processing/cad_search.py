"""Pack repaired CAD text for search, separately per drawing and section."""
from pathlib import PureWindowsPath
import re

from .content_cleaner import MAX_CHUNK_CHARS, split_text

CAD = {".dwg", ".bak", ".dxf"}
_BAD_GLYPH = re.compile(
    r"[\ufffd\ue000-\uf8ff]|\(cid:\d+\)|(?<=[^\W\d_])(?:\?+|[£»¸¶])(?=[^\W\d_])", re.I)
_NUMBER = re.compile(r"[+\-±]?\d+(?:[.,]\d+)?\s*(?:mm|cm|m|°)?", re.I)


def clean_line(line):
    # Only high-confidence damage. A missing font file alone is not evidence.
    from .text_correction import _CONTROL, _MOJIBAKE, _BROKEN_VIETNAMESE, _legacy_term
    line = line.strip()
    if not line or line.startswith("Bảng ACAD_TABLE:"):
        return ""
    def damaged(match):
        token = match.group()
        if (_BAD_GLYPH.search(token) or _CONTROL.search(token) or _MOJIBAKE.search(token)
                or (_BROKEN_VIETNAMESE.search(token) and re.search("[A-Za-z]", token))):
            return " "
        if _legacy_term(token) != token:
            return " "
        return token

    return " ".join(re.sub(r"\S+", damaged, line).split())


def compact(record, extension):
    source = record.get("chunks") or []
    if not source:
        return
    output = []
    seen = set()
    groups = {}
    drawing = False
    for item in source:
        meta = item.get("provenance") or {}
        member = meta.get("archive_member", "")
        suffix = (meta.get("member_extension") or PureWindowsPath(member).suffix).lower() if member else extension
        stage = meta.get("stage")
        title = item.get("section_title") or ""
        if stage == "cad_proxy_inventory" or title == "DXF proxy class inventory":
            drawing = True
            continue
        if suffix not in CAD and stage != "cad_dxf":
            output.append(item)
            continue
        drawing = True
        if title in ("Layout", "Tên bản vẽ", "Tên khung nhìn", "Bảng bản vẽ"):
            section = title
        elif "ACAD_TABLE" in title or meta.get("acad_table"):
            section = "Bảng bản vẽ"
        else:
            section = "Nội dung bản vẽ"
        key = (member, section)
        for line in item["content"].splitlines():
            text = clean_line(line)
            if not text:
                continue
            if section == "Nội dung bản vẽ" and (
                not any(c.isalnum() for c in text) or _NUMBER.fullmatch(text)
                or (len(text) == 1 and text.isascii())
            ):
                continue
            if section != "Bảng bản vẽ":
                if (key, text) in seen:
                    continue
                seen.add((key, text))
            for part in split_text(text):
                previous = groups.get(key)
                if previous and len(previous["content"]) + len(part) + 1 <= MAX_CHUNK_CHARS:
                    previous["content"] += "\n" + part
                    continue
                provenance = {"stage": "cad_dxf"}
                if member:
                    provenance.update(archive_member=member, member_extension=suffix)
                current = dict(content=part, section_title=section, page_number=None, provenance=provenance)
                output.append(current)
                groups[key] = current
    if not drawing:
        return
    for number, item in enumerate(output, 1):
        item["chunk_no"] = number
    record["chunks"] = output
    if extension in CAD:
        record.pop("derived_extraction", None)
        record["content_complete"] = False
        if record.get("status") not in {"FAILED", "UNSUPPORTED", "MISSING"}:
            record["status"] = "PARTIAL" if output else "METADATA_ONLY"
        if output:
            record["detail"] = f"Bản vẽ: {record.get('file_name', '')}"
            if isinstance(record.get("processing"), dict):
                from core.converters.cad.oda_converter import VERSION
                record["processing"].update(parser_name="cad-text-search", parser_version=VERSION)
        else:
            record["detail"] = "Không còn chữ đọc được sau khi lọc CAD."

