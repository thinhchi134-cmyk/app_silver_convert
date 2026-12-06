from pathlib import Path

from core.processing.filename_normalizer import clean_filename
from core.converters.archives.container_extract import ARCHIVES, LEGACY_OFFICE
from core.converters.revit import revit_reader
from . import docx_reader, excel_reader, ifc_reader, image_reader, other_readers, pdf_reader, pptx_reader, sqlite_reader, text_reader

IMAGE = {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.gif'}
TEXT = {'.txt','.md','.log','.json','.yaml','.yml','.xml','.html','.htm','.py','.sql'}
TABULAR = {'.csv','.tsv','.xlsx','.xlsm'}
DATABASES = {'.db', '.sqlite', '.sqlite3'}
SUPPORTED = IMAGE | TEXT | TABULAR | DATABASES | set(LEGACY_OFFICE) | ARCHIVES | {'.pdf','.pptx','.docx','.ifc','.rvt'}
# xuất các readers cho các đuôi file được hỗ trợ, bao gồm các định dạng văn bản, hình ảnh, bảng tính, cơ sở dữ liệu, PDF, DOCX, PPTX, IFC và RVT. 
#Các readers này sẽ được sử dụng để đọc và trích xuất nội dung từ các tệp tương ứng.
READERS = {
    **dict.fromkeys(DATABASES, sqlite_reader.read),
    **dict.fromkeys(IMAGE, image_reader.read),
    **dict.fromkeys(TEXT, text_reader.read),
    '.pdf': pdf_reader.read,
    '.docx': docx_reader.read,
    '.pptx': pptx_reader.read,
    '.ifc': ifc_reader.read,
    '.rvt': revit_reader.read,
    '.csv': excel_reader.read_delimited,
    '.tsv': excel_reader.read_delimited,
    '.xlsx': excel_reader.read,
    '.xlsm': excel_reader.read,
}

# trích xuất phần mở rộng của tệp từ đường dẫn, xác định reader thích hợp dựa trên phần mở rộng và gọi reader đó để đọc nội dung tệp.
def extract(path, ocr=None, *, oda_path=None, archive_temp_dir=None, archive_progress=None):
    ext = Path(clean_filename(path.name)).suffix.casefold()
    if ext in ARCHIVES or ext in LEGACY_OFFICE:
        return other_readers.read_container(
            path, ext, ocr, extract, SUPPORTED, oda_path, archive_temp_dir=archive_temp_dir,
            archive_progress=archive_progress,
        )
    reader = READERS.get(ext)
    if ext == '.jfif' and ocr is not None:
        reader = image_reader.read
    if reader is None:
        raise ValueError('unsupported extension')
    return reader(path, ext, ocr)
