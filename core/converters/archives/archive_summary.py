"""Archive-only dispatch, exact duplicate references and a shared output budget."""
from collections import Counter
import hashlib
import heapq
import json
import os
from pathlib import PurePosixPath

from core.processing.content_cleaner import split_text

TEXT = {".txt", ".log", ".slog", ".tlog", ".err", ".wrn", ".lst"}
WORD = {".doc", ".docx", ".docm"}
PPT = {".pptx", ".pptm", ".ppsx"}
TABLES = {".csv", ".tsv", ".xls", ".xlsx", ".xlsm", ".mpp"}
DATABASES = {".db", ".sqlite", ".sqlite3", ".mdb", ".accdb"}
# Only independent formats. Companion-dependent CAD/ETABS files must be read in context.
REUSABLE = TEXT | WORD | TABLES | DATABASES | {".pdf", ".pptx"}
DEFAULT_BYTES = 1024 * 1024

_STRUCTURED_EXTS_CACHE = None


def _structured_exts():
    """STRUCTURED_EXTS của structured_adaptive, import lười và cache lại.

    Package import nhẹ (~0.07s, yaml/lxml chỉ nạp trong handler); ImportError
    (thiếu dependency) => tập rỗng: thành viên archive về lại đường đọc cũ.
    """
    global _STRUCTURED_EXTS_CACHE
    if _STRUCTURED_EXTS_CACHE is None:
        try:
            from silver_transfer.structured_adaptive import STRUCTURED_EXTS
            _STRUCTURED_EXTS_CACHE = STRUCTURED_EXTS
        except ImportError:
            _STRUCTURED_EXTS_CACHE = frozenset()
    return _STRUCTURED_EXTS_CACHE


def adaptive(path, suffix, ocr):
    if suffix in TEXT:
        from silver_transfer.text_adaptive import extract_text
        result = extract_text(path)
    elif suffix in WORD:
        from silver_transfer.word_adaptive import extract_word
        result = extract_word(path, ocr)
    elif suffix in PPT:
        from silver_transfer.pptx_adaptive import extract_pptx
        result = extract_pptx(path, ocr)
    elif suffix == ".pdf":
        from silver_transfer.pdf_adaptive import extract_pdf
        result = extract_pdf(path, ocr)
    elif suffix in _structured_exts():
        from silver_transfer.structured_adaptive import extract_structured
        result = extract_structured(path, ocr)
    else:
        return None
    return result.chunks, result.page_count, result.detail, result.status, result.complete


def reusable_key(path, suffix, digest=None):
    if suffix not in REUSABLE:
        return None
    if digest is None:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return suffix, digest.digest()


def finished(suffix, items, status, complete, detail):
    if complete or status == "SUCCESS":
        return True
    if status != "PARTIAL" or not items:
        return False
    from core.readers.structural_model_reader import EXTENSIONS
    if suffix in TABLES or suffix in EXTENSIONS:
        return True
    if suffix in DATABASES:
        return (detail.startswith(("SQLite:", "Microsoft Access"))
                and "Không đọc hết" not in detail and "ODBC không đọc được" not in detail)
    return False


def _size(item):
    return len(json.dumps(item, ensure_ascii=False).encode("utf-8")) + 16


class ArchiveChunks:
    """Reserve coverage before allocating additional chunks to large members."""
    def __init__(self, limit=None):
        self.limit = limit or int(os.environ.get("SILVER_ARCHIVE_JSON_BYTES", DEFAULT_BYTES))
        if self.limit < 4096:
            raise ValueError("SILVER_ARCHIVE_JSON_BYTES must be at least 4096")
        self.groups = {}
        self.truncated = set()
        self.used = 0
        self.extras = []

    def add(self, item):
        member = item["provenance"]["archive_member"]
        group = self.groups.setdefault(member, [])
        for part in split_text(item["content"]):
            if not part.strip():
                continue
            entry = {**item, "content": part}
            size = _size(entry)
            # First chunks always win. Trim verbose diagnostics and the deepest
            # tails first, keeping the beginning of every member in source order.
            ext = entry["provenance"].get("member_extension")
            rank = 0 if ext in TEXT - {".txt"} else 1
            priority = (rank, -len(group))
            while self.used + size > self.limit and self.extras:
                if group and self.extras[0][:2] >= priority:
                    break
                _, _, previous, cost = heapq.heappop(self.extras)
                self.groups[previous].pop()
                self.truncated.add(previous)
                self.used -= cost
            if self.used + size > self.limit:
                self.truncated.add(member)
                break
            if group:
                heapq.heappush(self.extras, (*priority, member, size))
            group.append(entry)
            self.used += size

    def render(self):
        chunks = [c for group in self.groups.values() for c in group]
        for number, item in enumerate(chunks, 1):
            item["chunk_no"] = number
        return chunks


def unique_entries(entries, extension):
    """ZIP/RAR entries are opened by entry object; distinguish repeated paths."""
    if extension == ".7z":
        return entries  # py7zr selects by name, never silently pick a duplicate.
    reserved = {str(PurePosixPath(n.replace("\\", "/"))).casefold() for n, *_ in entries}
    seen = Counter()
    result = []
    for name, size, entry, regular in entries:
        path = PurePosixPath(name.replace("\\", "/"))
        key = str(path).casefold()
        seen[key] += 1
        if seen[key] > 1 and path.name and not path.is_absolute() and ".." not in path.parts:
            index = seen[key]
            while True:
                candidate = path.with_name(f"{path.stem} [entry {index}]{path.suffix}")
                if str(candidate).casefold() not in reserved:
                    break
                index += 1
            reserved.add(str(candidate).casefold())
            name = candidate.as_posix()
        result.append((name, size, entry, regular))
    return result
