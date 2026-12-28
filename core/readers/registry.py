from core.converters.archives.container_extract import ARCHIVES, LEGACY_OFFICE
from core.converters.revit import revit_reader
from . import backup_reader, database_reader, docx_reader, excel_reader, ifc_reader, image_reader, other_readers, pdf_reader, pptx_reader, text_reader
from .file_type_detector import detect_extension
from . import auxiliary_readers, etabs_companion_reader, structural_model_reader, exe_reader, font_readers, graphics_reader, technical_readers
from . import cad_template_reader, deepex_reader, mathcad_reader, matlab_reader, outlook_reader, project_reader
from . import sconcrete_reader, shortcut_reader, structural_binary_reader, vba_reader, video_reader

IMAGE = {'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff','.gif'} | graphics_reader.EXTENSIONS
TEXT = {'.txt','.md','.log','.json','.yaml','.yml','.xml','.html','.htm','.py','.sql'}
TABULAR = {'.csv','.tsv','.xlsx','.xlsm'}
DATABASES = {'.db', '.sqlite', '.sqlite3', '.mdb', '.accdb', '.edb', '.fdb', '.sdb', '.ldb', '.sst', '.leveldb', '.rocksdb'}
BACKUP_TYPES = {'.bak', '.rws', '.dat'}
SUPPORTED = IMAGE | TEXT | TABULAR | DATABASES | set(LEGACY_OFFICE) | ARCHIVES | {'.pdf','.pptx','.docx','.ifc','.rvt'}
SUPPORTED |= BACKUP_TYPES | {'.dxf'} | text_reader.CODE_EXTENSIONS | font_readers.EXTENSIONS
SUPPORTED |= structural_model_reader.EXTENSIONS
SUPPORTED |= technical_readers.EXTENSIONS
SUPPORTED.add(".exe")
SUPPORTED |= auxiliary_readers.LOG_EXTENSIONS | auxiliary_readers.TEMP_EXTENSIONS | auxiliary_readers.CAD_RESOURCES.keys()
# xuất các readers cho các đuôi file được hỗ trợ, bao gồm các định dạng văn bản, hình ảnh, bảng tính, cơ sở dữ liệu, PDF, DOCX, PPTX, IFC và RVT. 
#Các readers này sẽ được sử dụng để đọc và trích xuất nội dung từ các tệp tương ứng.
READERS = {
    **dict.fromkeys(DATABASES, database_reader.read),
    **dict.fromkeys(IMAGE, image_reader.read),
    **dict.fromkeys(graphics_reader.EXTENSIONS, graphics_reader.read),
    **dict.fromkeys(TEXT, text_reader.read),
    **dict.fromkeys(text_reader.CODE_EXTENSIONS, text_reader.read_code),
    **dict.fromkeys(font_readers.EXTENSIONS, font_readers.read),
    **dict.fromkeys(technical_readers.EXTENSIONS, technical_readers.read),
    **dict.fromkeys(auxiliary_readers.LOG_EXTENSIONS, auxiliary_readers.read_log),
    **dict.fromkeys(auxiliary_readers.CAD_RESOURCES, auxiliary_readers.read_cad_resource),
    '.pdf': pdf_reader.read,
    '.xps': pdf_reader.read_xps,
    '.m': matlab_reader.read,
    '.asv': matlab_reader.read,
    '.fig': matlab_reader.read,
    '.xmcd': mathcad_reader.read,
    '.dst': cad_template_reader.read_dst,
    '.msg': outlook_reader.read,
    '.mpp': project_reader.read,
    '.deep': deepex_reader.read,
    '.deepr': deepex_reader.read,
    '.edb': database_reader.read,
    **dict.fromkeys(structural_model_reader.EXTENSIONS, structural_model_reader.read),
    '.exe': exe_reader.read,
    '.dll': exe_reader.read,
    '.fmp': text_reader.read_code,
    '.sco': sconcrete_reader.read,
    '.cpt': structural_binary_reader.read,
    '.mshx': structural_binary_reader.read,
    '.lnk': shortcut_reader.read,
    '.mas': shortcut_reader.read,
    '.dvb': vba_reader.read,
    '.mp4': video_reader.read,
    '.mov': video_reader.read,
    '.docx': docx_reader.read,
    '.pptx': pptx_reader.read,
    '.ifc': ifc_reader.read,
    '.rvt': revit_reader.read,
    '.rws': backup_reader.read_rws,
    '.csv': excel_reader.read_delimited,
    '.tsv': excel_reader.read_delimited,
    '.xlsx': excel_reader.read,
    '.xlsm': excel_reader.read,
}

DWG_ALIASES = {".2pm", ".5pm"}
SUPPORTED |= READERS.keys() | {".dwt"} | DWG_ALIASES
ETABS_COMPANION_ONLY = etabs_companion_reader.EXTENSIONS - SUPPORTED
SUPPORTED |= ETABS_COMPANION_ONLY

def extract(path, ocr=None, *, oda_path=None, archive_temp_dir=None, archive_progress=None,
            detected_extension=None):
    ext = detect_extension(path) if detected_extension is None else detected_extension
    if ext == ".dwt":
        return cad_template_reader.read_dwt(path, oda_path, archive_temp_dir)
    if ext in etabs_companion_reader.EXTENSIONS:
        result = etabs_companion_reader.read(path, ext)
        if result is not None:
            return result
        if ext in ETABS_COMPANION_ONLY:
            return [], None, f"Chưa nhận diện định dạng {ext} từ các tệp cùng tên trong thư mục.", "UNSUPPORTED", False
    if ext in auxiliary_readers.TEMP_EXTENSIONS:
        return auxiliary_readers.read_temp(path, ext, ocr, extract, oda_path=oda_path,
                                           archive_temp_dir=archive_temp_dir)
    if ext == ".dxf":
        from core.converters.cad.oda_converter import read_dxf_modelspace

        return read_dxf_modelspace(path)
    if ext == ".bak":
        return backup_reader.read_bak(path, oda_path=oda_path, archive_temp_dir=archive_temp_dir)
    if ext == ".dat":
        return backup_reader.read_dat(path, ocr, extract, oda_path=oda_path, archive_temp_dir=archive_temp_dir)
    if ext == ".dwg" or ext in DWG_ALIASES:
        from core.converters.cad.oda_converter import read_dwg_modelspace
        from .file_type_detector import DWG_HEADERS

        if ext in DWG_ALIASES:
            with path.open("rb") as stream:
                if stream.read(6) not in DWG_HEADERS:
                    return [], None, f"Tệp {ext} chưa khớp chữ ký DWG.", "UNSUPPORTED", False
        return read_dwg_modelspace(path, oda_path, temp_dir=archive_temp_dir)
    if ext in ARCHIVES or ext in LEGACY_OFFICE:
        return other_readers.read_container(
            path, ext, ocr, extract, SUPPORTED,
            oda_path, archive_temp_dir=archive_temp_dir,
            archive_progress=archive_progress,
        )
    reader = READERS.get(ext)
    if ext == '.jfif' and ocr is not None:
        reader = image_reader.read
    if reader is None:
        raise ValueError('unsupported extension')
    return reader(path, ext, ocr)
