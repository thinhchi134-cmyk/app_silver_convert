import collections
import csv
import re
from contextlib import closing
from datetime import date, datetime, time

from decimal import Decimal

from .base_reader import chunk


_Field = collections.namedtuple("_Field", "row column value data_type number_format font",
                                defaults=("", None))
_NUMBER = re.compile(r"[+-]?(?:0|[1-9][0-9]*)(?:[.][0-9]+)?")


def _field(row, col, text):
    # Leave padded identifiers and ambiguous thousands separators untouched.
    if len(text) <= 40 and _NUMBER.fullmatch(text):
        return _Field(row, col, Decimal(text) if "." in text else int(text), "n")
    if len(text) == 10 and text[4:5] == "-":
        try:
            return _Field(row, col, date.fromisoformat(text), "d")
        except ValueError:
            pass
    if text.startswith("="):
        return None
    return _Field(row, col, text, "s")


def _delimited_rows(reader):
    for number, row in enumerate(reader, 1):
        yield [cell for col, raw in enumerate(row, 1)
               if (text := raw.strip()) and (cell := _field(number, col, text)) is not None]


def read_delimited(path, ext, ocr):
    with path.open("rb") as source:
        bom = source.read(2)
    encoding = "utf-16" if bom in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    with path.open("r", encoding=encoding, errors="replace", newline="") as stream:
        sample = stream.read(8192)
        candidates = ("\t", ",", ";", "|") if ext == ".tsv" else (",", ";", "\t", "|")
        if ext == ".tsv" and "\t" in sample:
            delimiter = "\t"
            stream.seek(0)
        elif re.fullmatch(r"sep=[,;\t|]", sample.partition("\n")[0].rstrip("\r"), re.I):
            delimiter = sample[4]
            stream.seek(0)
            stream.readline()
        else:
            stream.seek(0)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters="".join(candidates)).delimiter
            except csv.Error:
                # Titles and footer rows often have fewer fields than the table.
                lines = sample.splitlines()[:50]
                delimiter = max(candidates, key=lambda d: sum(d in line for line in lines))
        rows = _delimited_rows(csv.reader(stream, delimiter=delimiter))
        return _summarize([(path.name, rows)], path.name, tabular=True)


def _display(value):
    if value is None:
        return ""
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return str(value)


MAX_DETAIL_CHARS = 1500
MAX_CHUNK_CHARS = 1000
TARGET_MAX_CHUNKS = 20
MAX_UNIQUE_EXAMPLES = 20
MAX_TRACKED_VALUES = 256
MAX_KEYWORDS = 50
MAX_HEADER_SCAN_ROWS = 50


def parser_metadata(profile, ext=".xlsx"):
    import hashlib
    import platform

    settings = (MAX_DETAIL_CHARS, MAX_CHUNK_CHARS, TARGET_MAX_CHUNKS,
                MAX_UNIQUE_EXAMPLES, MAX_TRACKED_VALUES, MAX_KEYWORDS, MAX_HEADER_SCAN_ROWS)
    config = f"{profile}|excel-semantic-v5|{settings}"
    if ext in {".csv", ".tsv"}:
        return dict(parser_name="csv-semantic", parser_version=platform.python_version(),
                    config_hash=hashlib.sha256(f"{config}|{ext}".encode()).hexdigest())
    import openpyxl
    return dict(parser_name="openpyxl-semantic", parser_version=openpyxl.__version__,
                config_hash=hashlib.sha256(config.encode()).hexdigest())


_REFERENCE = re.compile(r"\b(?:ISO|EN|DIN|ASTM|BS|ACI|IEC|TCVN|QCVN|ASME|JIS)\s*[-A-Z]*\d", re.I)
_ALERT = re.compile(r"\b(?:fail(?:ed)?|ng|nok|not ok|warning|error|không đạt|cảnh báo|lỗi)\b", re.I)
_NOTE = re.compile(r"^(?:note|remark|ghi chú|chú ý|description|mô tả)\b", re.I)
_CODE = re.compile(r"\b(?:id|no|stt|code|mã|serial|year|năm|index|zip|phone|số thứ tự)\b|(?:ID|Code)$", re.I)
_PARAM = re.compile(r"^(?:parameter|property|thông số|ký hiệu)\b", re.I)
_ORDINAL = re.compile(r"^(?:stt|số thứ tự|no\.?|#|index|s/n)$", re.I)
_AMOUNT = re.compile(
    r"\b(?:qty|quantity|unit price|price|amount|cost|revenue|sales|balance|salary|hours|count|"
    r"số lượng|đơn giá|thành tiền|doanh thu|chi phí|số đơn|tồn kho|lương|số tiền|"
    r"tỷ lệ|vnd|vnđ|usd|eur)\b", re.I)
_TOTAL = re.compile(
    r"^(?:tổng(?: cộng| tiền| giá trị)?|cộng|thành tiền|thuế(?: gtgt)?|vat|chiết khấu|"
    r"tạm tính|phải trả|grand total|sub[ -]?total|total|tax|discount|amount due|net total)"
    r"(?:$|[:\s(])", re.I)
_PERIOD = re.compile(r"^(?:tháng|quý|month|quarter|week|tuần|ngày|day)\b", re.I)
_IDENTIFIER = re.compile(r"^(?=.*\d)[A-Za-z]*[-_]?\d+(?:[-_][\w]+)*$")
_MEASURE = re.compile(r"width|length|thick|height|weight|area|volume|pressure|temperature|chiều|khối lượng|diện tích|\b(?:mm|cm|kg|mpa|kn|m²|m³)\b", re.I)
_UNIT = re.compile(r"(?:deg|°C|%|[kcmMGµ]?(?:m|g|N|Pa|W|V|A|s|L|Hz)[²³23]?)(?:[-./·][\w²³]+)*")



def _samples(counts):
    """Compress observed code runs only, retaining padding and gaps."""
    groups = {}
    for value, _ in counts.most_common(MAX_TRACKED_VALUES):
        match = re.fullmatch(r"([^\W\d_]+[-_]?)([0-9]+)", value)
        if not match:
            groups[value] = None
            continue
        prefix, digits = match.groups()
        width = len(digits) if digits.startswith("0") else 0
        groups.setdefault((prefix, width), {})[int(digits)] = value

    items = []
    for key, codes in groups.items():
        if codes is None:
            items.append(key)
            continue
        numbers = sorted(codes)
        start = 0
        for end, number in enumerate(numbers):
            if end + 1 < len(numbers) and numbers[end + 1] == number + 1:
                continue
            if end - start >= 2:
                items.append(f"{codes[numbers[start]]}–{codes[number]}")
            else:
                items.extend(codes[n] for n in numbers[start:end + 1])
            start = end + 1
    # Keep a compact list intact when it fits in a quarter of a chunk.
    limit = MAX_UNIQUE_EXAMPLES
    if len(", ".join(items)) <= MAX_CHUNK_CHARS // 4:
        limit = len(items)
    shortened = len(counts) > MAX_TRACKED_VALUES or len(items) > limit
    return ", ".join(items[:limit]) + (", …" if shortened else "")


def _pack(lines):
    """Break only between facts unless a single fact exceeds the budget."""
    part = ""
    for line in dict.fromkeys(lines):
        if part and len(part) + len(line) + 1 > MAX_CHUNK_CHARS:
            yield part
            part = ""
        while len(line) > MAX_CHUNK_CHARS:
            yield line[:MAX_CHUNK_CHARS]
            line = line[MAX_CHUNK_CHARS:]
        part = (part + "\n" + line).strip()
    if part:
        yield part


class _Region:
    def __init__(self, start):
        self.end = start
        self.head = []
        self.columns = {}
        self.units = {}
        self.raw = []
        self.size = self.rows = self.repeated = 0
        self.facts = {}
        self.examples = collections.defaultdict(collections.Counter)
        self.ranges = {}
        self.totals = {}
        self.numeric = set()
        self.samples = []
        self.headerless = False

    def add(self, cells, labels):
        self.end = cells[0].row
        values = {c.column: _display(c.value).strip() for c in cells}
        fields = []
        for index, (col, value) in enumerate(values.items()):
            if fields and values.get(col - 1, "").endswith("="):
                fields[-1] = fields[-1][:-1].rstrip() + " = " + value
            elif (index and cells[index - 1].column == col - 1
                  and cells[index - 1].data_type == "n" and _UNIT.fullmatch(value)):
                fields[-1] += " " + value
            else:
                fields.append(value)
        line = " | ".join(fields)
        if values == self.columns:
            self.repeated += 1
            return
        if self.size <= MAX_CHUNK_CHARS:
            self.size += len(line) + 1
            if self.size <= MAX_CHUNK_CHARS:
                self.raw.append(line)

        if (labels and not self.columns and len(values) > 1
                and _IDENTIFIER.fullmatch(next(iter(values.values())))):
            self.headerless = True
            labels = False
        # Pivot-style headers often mix a text label with numeric year columns.
        years = [c.value for c in cells if c.data_type == "n"] if not self.rows else []
        year_header = (len(years) >= 2 and len(set(years)) == len(years)
                       and all(isinstance(y, int) and 1900 <= y <= 2100 for y in years)
                       and cells[0].data_type == "s")
        if (labels or year_header) and not self.rows and len(self.head) < MAX_HEADER_SCAN_ROWS:
            units = self.columns and all(_UNIT.fullmatch(v) for v in values.values())
            if units:
                self.units.update(values)
            elif len(values) > 1 and (year_header or not self.columns or any(c.font and c.font.bold for c in cells)
                                     or len(values) > len(self.columns)):
                self.columns = values
            elif self.columns or self.head:
                labels = False
            if labels or year_header:
                self.head.append(line[:MAX_CHUNK_CHARS])
                return

        first = cells[0].column
        # Keep source totals separate from records and never add them to extrema.
        label = next((c for c in cells if c.data_type == "s"), None)
        if (label and _TOTAL.match(values[label.column])
                and any(c.data_type == "n" and c.column > label.column for c in cells)
                and (label.column == first or _ORDINAL.fullmatch(self.columns.get(first, "")))):
            parts = [values[label.column]]
            for c in cells:
                if c.column > label.column:
                    name = self.columns.get(c.column, "")
                    parts.append(f"{name}: {values[c.column]}" if name else values[c.column])
            key = " | ".join(parts)[:MAX_CHUNK_CHARS]
            self.totals[key] = None
            if len(self.totals) > MAX_UNIQUE_EXAMPLES:
                self.totals.pop(next(iter(self.totals)))
            return

        self.rows += 1
        if len(self.samples) < 2 and len(line) <= 250:
            # Preserve associations even when a row contains blank cells.
            sample = " | ".join(
                f"{self.columns[c.column]}: {values[c.column]}" if c.column in self.columns
                else values[c.column] for c in cells
                if not _ORDINAL.fullmatch(self.columns.get(c.column, "")))
            if sample and sample not in self.samples:
                self.samples.append(sample[:MAX_CHUNK_CHARS])
        if (len(self.facts) < MAX_UNIQUE_EXAMPLES and cells[0].data_type == "s" and len(cells) >= 2 and
                (not self.columns or _PARAM.search(self.columns.get(first, "")))):
            self.facts.setdefault((2, values[first][:160]), line[:MAX_CHUNK_CHARS])
        for c in cells:
            col = c.column
            value = values[col]
            if c.data_type == "e" or _ALERT.search(value):
                rank = 0
            elif _REFERENCE.search(value) or _NOTE.search(value) or (labels and len(value) > 120):
                rank = 1
            else:
                rank = None
            if rank is not None and len(self.facts) < MAX_KEYWORDS + (MAX_UNIQUE_EXAMPLES if rank == 0 else 0):
                fact = line if len(line) <= MAX_CHUNK_CHARS - 20 else value
                self.facts.setdefault((rank, value[:160]), fact[:MAX_CHUNK_CHARS])
            if col not in self.examples and len(self.examples) >= MAX_KEYWORDS:
                continue
            name = self.columns.get(col, "")
            if _ORDINAL.fullmatch(name):
                continue
            counts = self.examples[col]
            if isinstance(c.value, (date, datetime)):
                # ISO strings avoid comparisons between date and datetime objects.
                key = (col, "date")
                low, high = self.ranges.get(key, (value, value))
                self.ranges[key] = min(low, value), max(high, value)
                continue
            if c.data_type == "n":
                self.numeric.add(col)
                field = name.replace("_", " ")
                if not (_CODE.search(field) or _PERIOD.search(field)):
                    if col in self.units or _MEASURE.search(field) or _AMOUNT.search(field):
                        key = (col, "number")
                        low, high = self.ranges.get(key, (c.value, c.value))
                        self.ranges[key] = min(low, c.value), max(high, c.value)
                        continue
                    # Unknown numeric roles: retain examples without inventing a measure.
                    if len(counts) >= 3 and value not in counts:
                        continue
                if re.fullmatch(r"0{2,}", c.number_format) and isinstance(c.value, int):
                    value = str(c.value).zfill(len(c.number_format))
            if len(value) > 120:
                if len(self.facts) < MAX_KEYWORDS:
                    self.facts.setdefault((2, value[:160]), line[:MAX_CHUNK_CHARS])
                continue
            if value in counts or len(counts) <= MAX_TRACKED_VALUES:
                counts[value] += 1

    def render(self, sheet):
        title = f"Worksheet: {sheet}"
        lines = [sheet]
        if self.size <= MAX_CHUNK_CHARS:
            lines.extend(self.raw)
        else:
            lines.extend(self.head)
            lines.append(f"Dòng dữ liệu: {self.rows}." + (f" Tiêu đề lặp: {self.repeated}." if self.repeated else ""))
            lines.extend(reversed(self.totals))
            lines.extend(self.facts[key] for key in sorted(self.facts))
            for (col, kind), (low, high) in self.ranges.items():
                label = self.columns.get(col, "Ngày" if kind == "date" else "Giá trị")
                label = f"{label} {self.units.get(col, '')}".rstrip()
                lines.append(f"{label} min={low}, max={high}")
            for col, counts in self.examples.items():
                if counts and self.columns.get(col):
                    samples = _samples(counts)
                    lines.append(f"{self.columns[col]}: {samples}")
            if not self.columns or self.numeric.difference(col for col, _ in self.ranges):
                lines.extend(self.samples)
        return title, list(_pack(lines))


def _regions(rows):
    current = None
    for row in rows:
        cells = [c for c in row if c.value is not None and
                 (not isinstance(c.value, str) or c.value.strip())]
        if not cells:
            continue
        labels = all(c.data_type in ("s", "inlineStr") for c in cells)
        # A new text header after numeric records can also start a table without a gap.
        if current and current.rows and labels and len(cells) > 1:
            signature = {c.column: c.value.strip() for c in cells}
            role_count = sum(bool(_CODE.search(v) or _AMOUNT.search(v) or _PERIOD.search(v)
                                  or _MEASURE.search(v)) for v in signature.values())
            new_header = (signature != current.columns and len(set(signature.values())) == len(cells)
                          and ((not current.columns and not current.headerless)
                               or all(c.font and c.font.bold for c in cells)
                               or (current.numeric and role_count >= 2))
                          and not _IDENTIFIER.fullmatch(cells[0].value.strip())
                          and not any(_ALERT.search(v) for v in signature.values()))
        else:
            new_header = False
        if current and (cells[0].row > current.end + 1 or new_header):
            yield current
            current = None
        if current is None:
            current = _Region(cells[0].row)
        current.add(cells, labels)
    if current:
        yield current


def read(path, ext, ocr):
    from openpyxl import load_workbook

    def sheets(book):
        for sheet in book.worksheets:
            sheet.reset_dimensions()
            yield sheet.title, sheet.iter_rows()

    with closing(load_workbook(path, read_only=True, data_only=True, keep_links=False)) as book:
        identity = book.properties.title or path.stem
        description = f"{identity} · {len(book.worksheets)} worksheet: {', '.join(book.sheetnames)}"
        return _summarize(sheets(book), description)


def _summarize(sheets, description, tabular=False):
    primary, secondary = [], []
    total = merged = 0
    for name, rows in sheets:
        previous = None
        for index, region in enumerate(_regions(rows)):
            total += 1
            title, parts = region.render(name)
            if tabular:
                title = name
            # Combine short, adjacent sections on the same sheet under budget pressure.
            if (previous and len(previous) == len(parts) == 1
                    and (min(len(previous[0]), len(parts[0])) < MAX_CHUNK_CHARS // 4
                         or index >= TARGET_MAX_CHUNKS // 2)):
                combined = previous[-1] + "\n\n" + parts[0].removeprefix(name + "\n")
                if len(combined) <= MAX_CHUNK_CHARS:
                    previous[-1] = combined
                    merged += 1
                    continue
            bucket = primary if index == 0 else secondary
            previous = None
            if len(bucket) < TARGET_MAX_CHUNKS:
                bucket.append((total, (title, parts)))
                previous = parts

    # Reserve a first chunk per region before adding supplementary examples.
    groups = [group for _, group in sorted((primary + secondary)[:TARGET_MAX_CHUNKS])]
    omitted = total - merged - len(groups)
    chunks = []
    remaining = TARGET_MAX_CHUNKS - len(groups)
    for title, parts in groups:
        extra = min(remaining, len(parts) - 1)
        remaining -= extra
        omitted += len(parts) - extra - 1
        for part in parts[:1 + extra]:
            chunks.append(chunk(len(chunks) + 1, part, title))
    detail = f"{description}. Tóm tắt {total} vùng."
    if not tabular:
        detail += " Dữ liệu theo bản lưu, chưa xác minh kết quả."
    if omitted:
        detail = f"Giới hạn {TARGET_MAX_CHUNKS} chunks, bỏ {omitted} vùng hoặc phần bổ sung. " + detail
    return chunks, None, detail[:MAX_DETAIL_CHARS], "PARTIAL" if total else "METADATA_ONLY", False
