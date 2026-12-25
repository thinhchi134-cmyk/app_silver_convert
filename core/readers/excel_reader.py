import collections
import csv
import re
from datetime import date, datetime, time

from core.processing.content_cleaner import split_text

from .base_reader import chunk


def read_delimited(path, ext, ocr):
    chunks = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        sample = stream.read(8192)
        stream.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel_tab if ext == ".tsv" else csv.excel
        reader = csv.reader(stream, dialect)
        header = next(reader, [])
        count = 0
        for count, values in enumerate(reader, 1):
            content = "; ".join(value.strip() for value in values if value.strip())
            if content:
                chunks.extend(chunk(len(chunks)+2, part, "Table data") for part in split_text(content))
    description = (
        f"Table columns: {', '.join(header)}. Data rows: {count}. "
        f"Source: {path.name}."
    )
    return [chunk(1, description, "Table schema"), *chunks], None, "", "SUCCESS", True


def _display(value):
    if value is None:
        return ""
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return str(value)


# Chế độ trích theo kích thước sheet (đếm bằng dòng có nội dung):
# - Sheet nhỏ hơn ROW_MODE_MAX_ROWS dòng: 1 dòng = 1 chunk kèm toạ độ ô
#   (hành vi hiện tại, giữ nguyên từng ký tự).
# - Sheet từ ROW_MODE_MAX_ROWS dòng trở lên: các block liền kề, mỗi block
#   tối đa BLOCK_MAX_ROWS dòng / BLOCK_MAX_CHARS ký tự, dòng dạng
#   "R{số}: v1 | v2 | ..."; tiêu đề/cột/đơn vị đầu sheet giữ nguyên văn;
#   tiêu đề lặp lại ở giữa sheet bị bỏ và đếm trong digest.
ROW_MODE_MAX_ROWS = 50
BLOCK_MAX_ROWS = 50
BLOCK_MAX_CHARS = 8000
# Cap cứng chống sheet khổng lồ: vượt cap thì phần cuối không vào chỉ mục,
# digest ghi rõ số dòng bỏ sót (dữ liệu đầy đủ vẫn nằm trong file gốc/parquet).
MAX_SHEET_ROWS = 200_000
# Bớt nhiễu: số ô công thức giữ nguyên văn cho mỗi pattern khi thiếu giá
# trị cache; giới hạn số ô quét để đếm giá trị lặp trong digest.
MAX_FORMULA_EXAMPLES = 3
DIGEST_MAX_SCANNED_CELLS = 500_000
MAX_HEADER_ROWS = 10


def _looks_numeric(text):
    try:
        float(str(text).replace(",", "").strip())
    except ValueError:
        return False
    return True


def read(path, ext, ocr):
    from openpyxl import load_workbook

    # openpyxl không tính công thức. Workbook thứ hai chỉ cung cấp giá trị
    # công thức đã được Excel/LibreOffice tính và lưu trong file.
    formulas_book = load_workbook(path, read_only=True, data_only=False)
    values_book = load_workbook(path, read_only=True, data_only=True)
    chunks = []
    rows_total = 0
    formula_count = 0
    missing_cached_values = 0

    try:
        for sheet in formulas_book.worksheets:
            values_sheet = values_book[sheet.title]
            summary = chunk(len(chunks) + 1, "", f"Worksheet: {sheet.title}")
            chunks.append(summary)
            sheet.reset_dimensions()
            values_sheet.reset_dimensions()
            rows_read = 0

            # Trạng thái chế độ dòng (sheet nhỏ): buffer các dòng thô, render
            # y như hành vi cũ khi sheet kết thúc — 1 dòng = 1 chunk.
            pending = []
            mode = "row"
            # Trạng thái chế độ block: block liền kề ≤ BLOCK_MAX_ROWS dòng/
            # BLOCK_MAX_CHARS ký tự; vùng tiêu đề đầu sheet (dòng toàn chữ,
            # tối đa MAX_HEADER_ROWS) giữ nguyên văn; dòng lặp lại đúng tiêu
            # đề bị bỏ và đếm; text công thức khử trùng theo pattern.
            block_lines = []
            block_chars = 0
            block_start = None
            block_end = 0
            header_signatures = set()
            header_zone_left = 0
            repeated_headers = 0
            value_counts = collections.Counter()
            cells_scanned = 0
            formula_patterns = collections.Counter()
            formula_examples = {}
            formula_kept = collections.Counter()
            formula_missing_cache = 0
            sheet_formula_count = 0  # digest theo từng sheet, không dùng tổng file
            rows_capped = 0
            column_names = []

            def flush_block():
                nonlocal block_lines, block_chars, block_start, block_end
                if not block_lines:
                    return
                title = f"Worksheet: {sheet.title} · Rows {block_start}-{block_end}"
                if column_names:
                    columns = " | ".join(column_names)
                    title += f" · Cols: {columns[:120]}{'…' if len(columns) > 120 else ''}"
                chunks.append(chunk(len(chunks) + 1, "\n".join(block_lines), title))
                block_lines = []
                block_chars = 0
                block_start = None
                block_end = 0

            def emit_block_row(row_number, cells):
                """Một dòng dạng 'R{số}: v1 | v2 | ...' vào block hiện tại."""
                nonlocal block_lines, block_chars, block_start, block_end
                nonlocal header_zone_left, repeated_headers, cells_scanned
                nonlocal formula_count, missing_cached_values, formula_missing_cache
                nonlocal sheet_formula_count
                if header_zone_left > 0:
                    header_zone_left -= 1
                else:
                    signature = tuple(
                        text for text in (_display(value).strip()
                                          for _, dtype, value, _ in cells
                                          if dtype != "f")
                        if text)
                    if signature and signature in header_signatures:
                        repeated_headers += 1
                        return
                parts = []
                for _, dtype, value, cached in cells:
                    text = ""
                    if dtype == "f":
                        formula_count += 1
                        sheet_formula_count += 1
                        raw = _display(value).strip()
                        pattern = re.sub(r"\d+", "", raw)
                        formula_patterns[pattern] += 1
                        if pattern not in formula_examples:
                            formula_examples[pattern] = raw
                        cached_text = _display(cached).strip()
                        if cached_text:
                            text = cached_text
                        else:
                            missing_cached_values += 1
                            formula_missing_cache += 1
                            if formula_kept[pattern] < MAX_FORMULA_EXAMPLES:
                                formula_kept[pattern] += 1
                                text = raw
                    else:
                        text = _display(value).strip()
                    if text and cells_scanned < DIGEST_MAX_SCANNED_CELLS:
                        cells_scanned += 1
                        value_counts[text] += 1
                    parts.append(text)
                line = f"R{row_number}: " + " | ".join(parts)
                line = line.rstrip(" |")
                if block_lines and (len(block_lines) >= BLOCK_MAX_ROWS
                                    or block_chars + len(line) + 1 > BLOCK_MAX_CHARS):
                    flush_block()
                if block_start is None:
                    block_start = row_number
                block_lines.append(line)
                block_chars += len(line) + 1
                block_end = row_number

            rows = zip(sheet.iter_rows(), values_sheet.iter_rows())
            for row_number, (formula_row, value_row) in enumerate(rows, 1):
                cells = []
                has_content = False
                for formula_cell, value_cell in zip(formula_row, value_row):
                    value = formula_cell.value
                    cached = value_cell.value
                    dtype = formula_cell.data_type
                    # EmptyCell (ô trống ở cuối dòng sparse) không có .coordinate.
                    cells.append((getattr(formula_cell, "coordinate", ""), dtype, value, cached))
                    if dtype == "f" or value not in (None, ""):
                        has_content = True
                if not has_content:
                    continue
                rows_read += 1
                if rows_read > MAX_SHEET_ROWS:
                    rows_capped += 1
                    continue

                if mode == "row":
                    pending.append((row_number, cells))
                    if len(pending) < ROW_MODE_MAX_ROWS:
                        continue
                    # Dòng nội dung thứ ROW_MODE_MAX_ROWS: chuyển chế độ block.
                    mode = "block"
                    for _, row_cells in pending:
                        if header_zone_left >= MAX_HEADER_ROWS:
                            break
                        if any(dtype == "f" for _, dtype, _, _ in row_cells):
                            break
                        signature = tuple(
                            text for text in (_display(value).strip()
                                              for _, dtype, value, _ in row_cells
                                              if dtype != "f")
                            if text)
                        if not signature or any(_looks_numeric(text) for text in signature):
                            break
                        header_zone_left += 1
                        header_signatures.add(signature)
                        if not column_names and len(signature) >= 2:
                            column_names = list(signature)
                    for buffered_number, buffered_cells in pending:
                        emit_block_row(buffered_number, buffered_cells)
                    pending = []
                    continue
                emit_block_row(row_number, cells)

            if mode == "row":
                for row_number, cells in pending:
                    fields = []
                    for coord, dtype, value, cached in cells:
                        if dtype == "f":
                            formula_count += 1
                            cached_text = _display(cached)
                            if not cached_text:
                                cached_text = "chưa có giá trị tính được lưu trong file"
                                missing_cached_values += 1
                            fields.append(
                                f"{coord}; Công thức: "
                                f"{_display(value)}; Giá trị: {cached_text}"
                            )
                        elif value not in (None, ""):
                            fields.append(f"{coord}: {_display(value)}")
                    if not fields:
                        continue
                    row_content = "\n".join(fields)
                    parts = list(split_text(row_content))
                    for part_number, part in enumerate(parts, 1):
                        section = f"Worksheet: {sheet.title} · Row {row_number}"
                        if len(parts) > 1:
                            section += f" · Part {part_number}/{len(parts)}"
                        chunks.append(chunk(len(chunks) + 1, part, section))
                summary["content"] = (
                    f"Worksheet: {sheet.title}. Rows with data: {rows_read}."
                )
            else:
                flush_block()
                digest = [f"Worksheet: {sheet.title}. Rows with data: {rows_read}."]
                if column_names:
                    columns = " | ".join(column_names)
                    digest.append(f"Cột ({len(column_names)}): "
                                  f"{columns[:300]}{'…' if len(columns) > 300 else ''}")
                if repeated_headers:
                    digest.append(f"Đã bỏ {repeated_headers:,} dòng tiêu đề lặp lại.")
                if sheet_formula_count:
                    example = next(iter(formula_examples.values()), "")
                    digest.append(
                        f"Công thức: {sheet_formula_count:,} ô, "
                        f"{len(formula_patterns)} mẫu"
                        + (f" (ví dụ {example})" if example else "")
                        + (f"; thiếu giá trị cache: {formula_missing_cache:,} ô."
                           if formula_missing_cache else ".")
                    )
                if rows_capped:
                    digest.append(
                        f"Đạt cap {MAX_SHEET_ROWS:,} dòng: {rows_capped:,} dòng cuối "
                        "chưa vào chỉ mục (dữ liệu đầy đủ trong file gốc/parquet)."
                    )
                top = [f"{value} x{count:,}"
                       for value, count in value_counts.most_common(5) if count >= 10]
                if top:
                    digest.append("Giá trị lặp nhiều nhất: " + ", ".join(top) + ".")
                summary["content"] = "\n".join(digest)
            rows_total += rows_read
        sheet_count = len(formulas_book.worksheets)
    finally:
        formulas_book.close()
        values_book.close()

    detail = (
        f"Đã đọc {rows_total:,} dòng có dữ liệu trong {sheet_count:,} worksheet; "
        f"ghi nhận {formula_count:,} công thức kèm giá trị cache."
    )
    if missing_cached_values:
        detail += (
            f" {missing_cached_values:,} công thức chưa có giá trị tính được lưu sẵn; "
            "cần mở và tính lại bằng Excel hoặc LibreOffice nếu cần kết quả."
        )
    return chunks, None, detail, "PARTIAL" if rows_total else "METADATA_ONLY", False
