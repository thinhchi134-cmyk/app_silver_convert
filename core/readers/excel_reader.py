import csv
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

            rows = zip(sheet.iter_rows(), values_sheet.iter_rows())
            for row_number, (formula_row, value_row) in enumerate(rows, 1):
                fields = []
                for formula_cell, value_cell in zip(formula_row, value_row):
                    formula_or_value = formula_cell.value
                    cached_value = value_cell.value

                    if formula_cell.data_type == "f":
                        formula_count += 1
                        cached_text = _display(cached_value)
                        if not cached_text:
                            cached_text = "chưa có giá trị tính được lưu trong file"
                            missing_cached_values += 1
                        fields.append(
                            f"{formula_cell.coordinate}; Công thức: "
                            f"{_display(formula_or_value)}; Giá trị: {cached_text}"
                        )
                    elif formula_or_value not in (None, ""):
                        fields.append(
                            f"{formula_cell.coordinate}: {_display(formula_or_value)}"
                        )

                if not fields:
                    continue

                rows_read += 1
                row_content = "\n".join(fields)
                parts = list(split_text(row_content))
                for part_number, part in enumerate(parts, 1):
                    section = f"Worksheet: {sheet.title} · Row {row_number}"
                    if len(parts) > 1:
                        section += f" · Part {part_number}/{len(parts)}"
                    chunks.append(chunk(len(chunks) + 1, part, section))

            rows_total += rows_read
            summary["content"] = (
                f"Worksheet: {sheet.title}. Rows with data: {rows_read}."
            )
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
