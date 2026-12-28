"""Bounded search summaries for CSI text exports. Never evaluate model data."""
import codecs
import hashlib
import json
import re
from dataclasses import dataclass, field

from .base_reader import chunk

EXTENSIONS = frozenset({".e2k", ".$et", ".s2k", ".$2k", ".f2k"})
MAX_SECTIONS, MAX_CHUNKS, MAX_BYTES, MAX_LINE = 256, 30, 50000, 16384
TABLE = re.compile(r'^TABLE\s*:\s*"?([^"]+)"?$', re.I)
PROGRAM = re.compile(r'\bPROGRAM(?:NAME)?\s*(?:=\s*|\s+)"?(ETABS|SAFE|SAP2000)\b', re.I)
VERSION = re.compile(r'\bVERSION\s*(?:=\s*|\s+)"?([\d.]+)', re.I)
RECORD = re.compile(r'^(STORY|MATERIAL|FRAMESECTION|SHELLPROP|LOADPATTERN|LOADCASE|COMBO|POINT|LINE|AREA|POINTASSIGN|LINEASSIGN|AREAASSIGN|DIAPHRAGM|PIER|SPANDREL|UNITS)\s+("[^"]+"|\S+)', re.I)
KNOWN = re.compile(r'STOR(?:Y|IES)|MATERIAL|SECTION|LOAD (?:PATTERN|CASE|COMBINATION)|JOINT COORDINATES|POINT COORDINATES|CONNECTIVITY|OBJECT GEOMETRY|RESTRAINT|DIAPHRAGM|DESIGN CODE|SLAB PROPERT|GRID LINE|COMBO', re.I)
DENSE = re.compile(r'COORDINATES|CONNECTIVITY|MESH|OBJECT GEOMETRY|^((POINT|LINE|AREA)S?)( OBJECTS?)?$', re.I)
ALERT = re.compile(r'\b(WARNING|ERROR|INSTABILITY|UNSTABLE)\b', re.I)
ASSIGNED = re.compile(r'\b(?:\w*Section\w*|MatProp|Material|PropName|SlabProp|Restraint|Diaphragm|LoadPat|Pattern|Property|U[123]|R[123])(?:\s*=\s*|\s+)(?:"[^"]+"|[^\s]+)', re.I)


def parser_metadata(profile):
    config = f"{profile}|csi-v1|{MAX_SECTIONS}|{MAX_CHUNKS}|{MAX_BYTES}|{MAX_LINE}"
    return dict(parser_name="csi-structural-text", parser_version="1",
                config_hash=hashlib.sha256(config.encode()).hexdigest())


@dataclass
class Group:
    count: int = 0
    examples: dict = field(default_factory=dict)
    size: int = 0

    def add(self, value):
        self.count += 1
        if not value or self.size >= 850:
            return
        value = value if len(value) <= 210 else value[:209] + "…"
        if value not in self.examples and self.size + len(value) + 3 <= 850:
            self.examples[value] = None
            self.size += len(value) + 3


def records(stream):
    pending = ""
    while True:
        line = stream.readline(MAX_LINE)
        if not line:
            break
        if re.search(r'[\x00-\x08\x0b\x0e-\x1f]', line):
            raise ValueError("binary")
        if len(line) == MAX_LINE and not line.endswith("\n"):
            tail = line
            while tail and not tail.endswith("\n"):
                tail = stream.readline(MAX_LINE)
            line = line[:MAX_LINE-1] + "…"
        line = line.strip()
        if not line:
            continue
        if line.endswith(" _"):
            pending = (pending + line[:-1])[:MAX_LINE]
            continue
        yield (pending + line)[:MAX_LINE]
        pending = ""
    if pending:
        yield pending


def summarize(stream, expected):
    groups = {}
    alerts = Group()
    header = Group()
    name = program = version = ""
    table = valid = seen = False
    skipped = 0
    for line in records(stream):
        seen = True
        if ALERT.search(line):
            alerts.add(line)
            if ALERT.match(line) and "=" not in line:
                continue
        match = TABLE.match(line)
        if match or line.startswith("$"):
            table = bool(match)
            name = (match[1] if match else line[1:]).strip()[:100].upper()
            continue
        if line.upper() in {"END TABLE DATA", "END"}:
            name, table = "", False
            continue
        if line.startswith(("!", "//", "#")):
            continue
        identity = PROGRAM.search(line) if name == "PROGRAM CONTROL" else PROGRAM.match(line)
        if identity:
            program = identity[1].upper()
            if expected and expected != program:
                return [], None, "Sai phần mềm nguồn.", "UNSUPPORTED", False
            v = VERSION.search(line)
            version = v[1][:32] if v else ""
            header.add(line)
            valid = True
            continue
        if line.upper().startswith("UNITS "):
            header.add(line)
            continue
        rec = RECORD.match(line)
        if (rec and rec[2].startswith('"')) or (KNOWN.search(name) and table and "=" in line):
            valid = True
        key = name or (rec[1].upper() if rec else "OTHER")
        if key not in groups and len(groups) >= (MAX_SECTIONS if KNOWN.search(key) else MAX_SECTIONS - 64):
            skipped += 1
            continue
        if key not in groups:
            groups[key] = Group()
        group = groups[key]
        if DENSE.search(key) or (rec and rec[1].upper() in {"POINT", "LINE", "AREA"}):
            group.add("")
        elif "ASSIGN" in key or "RESTRAINT" in key:
            group.add(" ".join(ASSIGNED.findall(line)))
        else:
            group.add(line)

    if not seen:
        return [], None, "Tệp trống.", "METADATA_ONLY", False
    if not valid or (expected and program != expected):
        return [], None, "Không nhận diện được mô hình CSI.", "UNSUPPORTED", False

    title = f"{program or 'CSI'} {version}".strip()
    chunks = []
    used = 2
    omitted = 0
    ordered = sorted(groups.items(), key=lambda pair: (
        0 if KNOWN.search(pair[0]) and not DENSE.search(pair[0]) else
        1 if DENSE.search(pair[0]) else 2))
    for label, group in [("Thông tin mô hình", header), ("Cảnh báo", alerts), *ordered]:
        if not group.count:
            continue
        content = f"{label} · {group.count} bản ghi"
        if group.examples:
            content += "\n" + " | ".join(group.examples)
        item = chunk(len(chunks)+1, content, title + " · " + label)
        size = len(json.dumps(item, ensure_ascii=False).encode()) + 2
        if len(chunks) >= MAX_CHUNKS or used + size > MAX_BYTES - 1600:
            omitted += 1
            continue
        chunks.append(item)
        used += size
    detail = (f"{title} · Tóm tắt theo nhóm, chỉ giữ mẫu. {len(groups)} nhóm dữ liệu, "
              f"{alerts.count} dòng có từ khóa cảnh báo. Bỏ qua {omitted} nhóm và {skipped} bản ghi vượt giới hạn.")
    return chunks, None, detail[:500], "PARTIAL", False


def read(path, ext, ocr, *, expected=None):
    with path.open("rb") as stream:
        prefix = stream.read(4)
    if prefix.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        encodings = ("utf-32",)
    elif prefix.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encodings = ("utf-16",)
    else:
        encodings = ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            with path.open(encoding=encoding) as stream:
                return summarize(stream, expected)
        except UnicodeDecodeError:
            continue
        except ValueError:
            break
    return [], None, "Dữ liệu nhị phân hoặc lỗi mã hóa.", "UNSUPPORTED", False
