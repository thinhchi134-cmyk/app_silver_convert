import csv

from .base_reader import chunk

# đọc tệp CSV hoặc TSV, trích xuất tiêu đề cột và số lượng hàng, tạo ra một cụm duy nhất với số đoạn là 1, nhãn là "Table schema" và nội dung là mô tả về bảng.
def read_delimited(path, ext, ocr):
    chunks = []
    delimiter = '\t' if ext == '.tsv' else ','
    with path.open('r',encoding='utf-8-sig',errors='replace',newline='') as f:
        sample=f.read(8192);f.seek(0)
        try: dialect=csv.Sniffer().sniff(sample, delimiters=',;\t|')
        except csv.Error: dialect=csv.excel_tab if ext=='.tsv' else csv.excel
        r=csv.reader(f,dialect)
        header=next(r,[])
        # Đếm số hàng theo luồng đọc để tiết kiệm bộ nhớ.
        count=sum(1 for _ in r)
    desc=f'Table columns: {", ".join(header)}. Data rows: {count}. Source: {path.name}.'
    return [chunk(1,desc,'Table schema')],None,'Only table schema is indexed here; rows remain in raw CSV.','SUCCESS',False


def read(path, ext, ocr):
    from openpyxl import load_workbook

    chunks = []
    rows_total = 0
    workbook = load_workbook(path, read_only=True, data_only=False)
    try:
        for sheet in workbook.worksheets:
            summary = chunk(len(chunks) + 1, "", f"Worksheet: {sheet.title}")
            chunks.append(summary)
            rows_read = 0
            sheet.reset_dimensions()
            for row_number, row in enumerate(sheet.iter_rows(), 1):
                cells = [
                    f"{cell.coordinate}: {getattr(cell.value, 'text', cell.value)}"
                    for cell in row if cell.value is not None and cell.value != ""
                ]
                if cells:
                    rows_read += 1
                    section = f"Worksheet: {sheet.title} · Row {row_number}"
                    chunks.append(chunk(len(chunks) + 1, "\n".join(cells), section))
            rows_total += rows_read
            summary["content"] = f"Worksheet: {sheet.title}. Số dòng có dữ liệu: {rows_read}."
        sheet_count = len(workbook.worksheets)
    finally:
        workbook.close()
    detail = (
        f"Đã đọc ô có dữ liệu ở {rows_total:,} dòng trong {sheet_count:,} trang tính. "
        "Công thức được ghi dưới dạng biểu thức."
    )
    return chunks, None, detail, "PARTIAL" if rows_total else "METADATA_ONLY", False
