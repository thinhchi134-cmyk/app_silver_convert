from core.processing.metadata_extractor import source_hash

from .file_type_detector import detect_from_header


def local_file(path):
    return path.is_file() and path.resolve().parent == path.parent.resolve()


def revit_backup_detail(path):
    for directory in path.parents:
        if directory.name.casefold().endswith("_backup"):
            model = directory.with_name(directory.name[:-len("_backup")] + ".rvt")
            if local_file(model):
                return (
                    f"Tệp thuộc thư mục backup Revit {directory.name}, "
                    f"liên quan đến mô hình {model.name}."
                )
    return None


def read_bak(path, *, oda_path=None, archive_temp_dir=None):
    if detect_from_header(path) != ".dwg":
        return (
            [], None,
            "Tệp .bak chưa xác định được định dạng DWG từ header.",
            "METADATA_ONLY", False,
        )

    # Luôn đọc BAK như một bản vẽ độc lập; chỉ ghi thêm quan hệ với DWG gốc.
    drawing = path.with_suffix(".dwg")
    relation = ""
    if local_file(drawing) and detect_from_header(drawing) == ".dwg":
        if (
            path.stat().st_size == drawing.stat().st_size
            and source_hash(path) == source_hash(drawing)
        ):
            relation = f" Bản sao trùng từng byte với {drawing.name} (SHA-256 khớp)."
        else:
            relation = f" Bản sao cùng tên với {drawing.name} nhưng nội dung khác."

    from core.converters.cad.oda_converter import read_dwg_modelspace

    chunks, pages, detail, status, complete = read_dwg_modelspace(
        path, oda_path, temp_dir=archive_temp_dir,
    )
    message = f"Nguồn trích xuất là bản sao DWG {path.name}.{relation} {detail}"
    return chunks, pages, message.strip(), status, complete


def read_rws(path, ext, ocr):
    detail = revit_backup_detail(path) or "Tệp .rws. Chưa xác nhận được mô hình Revit đi kèm."
    return [], None, detail, "METADATA_ONLY", False


def read_dat(path, ocr, extract, *, oda_path=None, archive_temp_dir=None):
    detail = revit_backup_detail(path)
    if detail:
        return [], None, detail, "METADATA_ONLY", False
    extension = detect_from_header(path)
    if extension is None:
        return [], None, "Tệp .dat chưa nhận diện được định dạng từ header.", "METADATA_ONLY", False
    chunks, pages, detail, status, complete = extract(
        path, ocr, oda_path=oda_path, archive_temp_dir=archive_temp_dir,
        detected_extension=extension,
    )
    return (
        chunks, pages,
        f"Nhận diện {extension[1:].upper()} từ header của tệp .dat. {detail}",
        status, complete,
    )
