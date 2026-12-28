"""Bounded output for relational tables and project sections."""
import json
import re
from collections import Counter, namedtuple
from datetime import date
from decimal import Decimal

from core.processing.content_cleaner import MAX_CHUNK_CHARS as MAX_CHARS
from .base_reader import chunk

MAX_CHUNKS = 24
MAX_COLUMNS = 64
BlobSize = namedtuple("BlobSize", "size")
ALERT = re.compile(r"\b(?:fail(?:ed)?|error|warning|late|overdue|không đạt|lỗi|quá hạn|cảnh báo)\b", re.I)
CODE = re.compile(r"\b(?:id|stt|code|mã|phone|zip|serial|no|index)\b|(?:ID|Code)$", re.I)


class Summary:
    """Give every section a first chunk before allocating space for extra details."""
    def __init__(self):
        self.sections = []
        self.omitted = 0
        self.notes = []

    def add(self, title, lines):
        parts = []
        current = ""
        for line in lines:
            if not line:
                continue
            if len(self.sections) >= MAX_CHUNKS:
                self.omitted += 1
                return
            if current and len(current) + 1 + len(line) > MAX_CHARS:
                parts.append(current)
                current = ""
                if len(parts) >= MAX_CHUNKS:
                    self.omitted += 1
                    break
            if len(line) > MAX_CHARS:
                # Split wide schemas/records rather than silently losing the last columns.
                for start in range(0, len(line), MAX_CHARS):
                    if len(parts) == MAX_CHUNKS:
                        self.omitted += 1
                        break
                    parts.append(line[start:start + MAX_CHARS])
                if len(parts) == MAX_CHUNKS:
                    self.omitted += 1
                    break
            else:
                current = (current + "\n" + line).strip()
        if current:
            parts.append(current)
        if parts:
            self.sections.append((title[:200], parts))

    def result(self, detail):
        chunks = []
        free = MAX_CHUNKS - len(self.sections)
        for title, parts in self.sections:
            take = min(len(parts), free + 1)
            free -= take - 1
            self.omitted += len(parts) - take
            for part in parts[:take]:
                chunks.append(chunk(len(chunks)+1, part, title))
        if self.omitted:
            detail += " Đã giới hạn nội dung, có phần bị lược bỏ."
        detail += " " + " ".join(dict.fromkeys(self.notes))
        return chunks, None, detail.strip()[:1500], "PARTIAL" if chunks else "METADATA_ONLY", False


class TableSummary(Summary):
    def __init__(self, family):
        super().__init__()
        self.family = family
        self.rows = self.tables = self.large = self.failed = 0
        self.binary = self.clipped = 0

    def table(self, table, columns, rows, keys=()):
        names = [name for name, kind in columns]
        schema = ", ".join(f"{name} ({kind})" if kind else name for name, kind in columns)
        title = f"{self.family} · {table}"
        raw, examples, alerts = [], [], []
        length = count = 0
        distinct = [Counter() for _ in names[:MAX_COLUMNS]]
        limits = {}
        nulls = Counter()
        for row in rows:
            count += 1
            record = {}
            warning = False
            for i, (name, value) in enumerate(zip(names, row)):
                if value is None:
                    nulls[i] += 1
                elif isinstance(value, (BlobSize, bytes, bytearray, memoryview)):
                    size = value.size if isinstance(value, BlobSize) else len(value)
                    value = f"[binary: {size} bytes]"
                    self.binary += 1
                elif isinstance(value, str):
                    warning |= bool(ALERT.search(value))
                    if len(value) > MAX_CHARS:
                        self.clipped += 1
                        value = value[:MAX_CHARS-1] + "…"
                if i < MAX_COLUMNS and value is not None:
                    text = str(value)[:100]
                    freq = distinct[i]
                    if text in freq or len(freq) < 32:
                        freq[text] += 1
                    kind = "date" if isinstance(value, date) else "number"
                    if kind == "date" or (type(value) in (int, float, Decimal)
                                          and not CODE.search(name.replace("_", " "))):
                        key = i, kind
                        v = value.isoformat() if kind == "date" else value
                        low, high = limits.get(key, (v, v))
                        limits[key] = min(low, v), max(high, v)
                record[name] = value
            if length <= MAX_CHARS * 2 or (warning and len(alerts) < 4):
                text = json.dumps(record, ensure_ascii=False, default=str)
                if warning and len(alerts) < 4:
                    alerts.append(text)
                if len(examples) < 2:
                    examples.append(text)
                length += len(text) + 1
                if length <= MAX_CHARS * 2:
                    raw.append(text)
        self.tables += 1
        self.rows += count
        lines = [f"Bảng {table} · {count} dòng", f"Cột: {schema}", *keys]
        if length <= MAX_CHARS * 2:
            lines.extend(raw)
        else:
            self.large += 1
            lines.extend(alerts)
            for i, freq in enumerate(distinct):
                facts = []
                for kind in ("number", "date"):
                    if (i, kind) in limits:
                        low, high = limits[i, kind]
                        facts.append(f"min={low}, max={high}")
                if freq and (not facts or any(n > 1 for n in freq.values())):
                    facts.append("ví dụ: " + ", ".join(v for v, n in freq.most_common(5)))
                if nulls[i]:
                    facts.append(f"NULL={nulls[i]}")
                if facts:
                    lines.append(f"{names[i]}: " + " | ".join(facts))
            lines.extend(e for e in examples if e not in alerts)
            if len(names) > MAX_COLUMNS:
                self.notes.append(f"Chỉ thống kê {MAX_COLUMNS} cột đầu.")
        self.add(title, lines)

    def finish(self):
        detail = f"{self.family}: {self.tables} bảng, {self.rows} dòng đọc được. Tóm tắt {self.large} bảng dài."
        if self.failed:
            detail += f" Không đọc hết {self.failed} bảng."
        if self.binary:
            detail += f" {self.binary} giá trị nhị phân chỉ ghi kích thước."
        if self.clipped:
            detail += f" Rút gọn {self.clipped} giá trị văn bản dài."
        return self.result(detail)
