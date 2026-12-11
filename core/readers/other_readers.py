from core.converters.archives.container_extract import ARCHIVES, extract_archive, legacy_office, read_archive_member
# đọc một tệp lưu trữ (ZIP, RAR, 7Z, v.v.), trích xuất các tệp con có phần mở rộng được hỗ trợ, và đọc chúng bằng các trình đọc thích hợp.

def read_container(path, ext, ocr, extract, supported, oda_path, *, archive_temp_dir=None,
                   archive_progress=None):
    if ext not in ARCHIVES:
        return legacy_office(path, ocr, lambda source, reader: read_archive_member(source, reader, extract))
    child_types = supported | {'.ai', '.dwg', '.dxf', '.svg'}
    if ocr is not None:
        child_types |= {'.jfif'}
    return extract_archive(path, ocr, extract, child_types, oda_path=oda_path, extension=ext,
                           archive_temp_dir=archive_temp_dir, archive_progress=archive_progress)
