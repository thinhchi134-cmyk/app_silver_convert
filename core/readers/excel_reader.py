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


# đọc tệp Excel (XLSX), trích xuất tên các trang tính, tiêu đề cột và số lượng hàng, tạo ra một cụm duy nhất với số đoạn là 1, nhãn là "Worksheet schema" và nội dung là mô tả về các trang tính.
def read(path, ext, ocr):
    chunks = []
    from openpyxl import load_workbook
    wb=load_workbook(path,read_only=True,data_only=True)
    for ws in wb.worksheets:
        header=next(ws.iter_rows(min_row=1,max_row=1,values_only=True),())
        values=', '.join(str(x) for x in header if x is not None)
        text=f'Worksheet: {ws.title}. Columns: {values}. Approximate total rows: {ws.max_row}.'
        chunks.append(chunk(len(chunks)+1,text,f'Worksheet: {ws.title}'))
    wb.close()
    return chunks,None,'Only worksheet schema recorded; values remain in workbook.','SUCCESS',False
