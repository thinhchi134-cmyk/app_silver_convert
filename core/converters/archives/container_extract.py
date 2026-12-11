"""Read legacy Office and archive members through temporary, private copies."""

import csv
import io
from collections import Counter
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
from tempfile import TemporaryDirectory
import zipfile

from core.source.exclusions import excluded_path



LEGACY_OFFICE = {".doc": ".docx", ".xls": ".xlsx", ".ppt": ".pptx"}
ARCHIVES = {".zip", ".rar", ".7z"}
MAX_MEMBERS = 2000
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
MAX_DEPTH = 64


def member_name(name, archive_progress):
    # Escape the separator so a literal "!/" cannot collide with a nested member.
    return name.replace("%", "%25").replace("!/", "%21/") if archive_progress is not None else name

#hàm để đọc các tệp Office cũ và các thành viên trong file sẽ được sao chép qua các bản sao tạm thời,dùng libre office để đọc và convert`, sau khi đọc xong thì TemporaryDirectory sẽ được dọn dẹp.
def legacy_office(path, ocr, extract):
    extension = LEGACY_OFFICE[path.suffix.lower()]
    configured = os.environ.get("SILVER_SOFFICE")
    executable = configured or shutil.which("soffice") or shutil.which("libreoffice")
    if not executable:
        installed = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "LibreOffice/program/soffice.exe"
        executable = str(installed) if installed.is_file() else None
    if not executable:
        return [], None, "LibreOffice not found. Install it or set SILVER_SOFFICE.", "UNSUPPORTED", False
    with TemporaryDirectory(prefix="silver_office_") as directory:
        root = Path(directory)
        source = root / ("source" + path.suffix.lower())
        shutil.copyfile(path, source)
        result = subprocess.run(
            [executable, f"-env:UserInstallation={(root / 'profile').as_uri()}", "--headless",
             "--convert-to", extension[1:], "--outdir", str(root), str(source)],
            capture_output=True, text=True, errors="replace", timeout=180,
        )
        converted = source.with_suffix(extension)
        if result.returncode or not converted.is_file() or not converted.stat().st_size:
            raise RuntimeError(f"LibreOffice conversion failed: {(result.stderr or result.stdout)[-300:]}")
        chunks, pages, detail, status, complete = extract(converted, ocr)
        for item in chunks:
            item["provenance"] = {**item.get("provenance", {}), "converted_from": path.suffix.lower()}
        return chunks, pages, f"Converted to {extension} with LibreOffice. {detail}".strip(), status, complete

# Liệt kê tên và kích thước thành viên trong ZIP, RAR hoặc 7z.
def members(archive, extension):
    if extension == ".7z":
        return [(entry.filename, entry.uncompressed, entry, entry.is_file)
                for entry in archive.list() if not entry.is_directory]
    if extension == ".rar":
        return [(entry.filename, entry.file_size, entry, entry.is_file() and not entry.is_symlink())
                for entry in archive.infolist() if not entry.is_dir()]
    return [(entry.filename, entry.file_size, entry, not stat.S_ISLNK(entry.external_attr >> 16))
            for entry in archive.infolist() if not entry.is_dir()]

#hàm để mở file nén, hỗ trợ zip, rar, 7z. Nó sẽ trả về một đối tượng archive tương ứng với định dạng file nén.
def open_archive(path, extension):
    if extension == ".rar":
        import rarfile

        if os.name == "nt" and not shutil.which(rarfile.UNRAR_TOOL):
            for directory in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"):
                base = os.environ.get(directory)
                if base:
                    unrar = Path(base) / "WinRAR" / "UnRAR.exe"
                    if unrar.is_file():
                        rarfile.UNRAR_TOOL = str(unrar)
                        break
        return rarfile.RarFile(path)
    if extension == ".7z":
        import py7zr
        return py7zr.SevenZipFile(path, "r")
    return zipfile.ZipFile(path)

#hàm để giải nén các file 7z, nó sẽ tạo ra các file tạm thời trong thư mục tạm thời và kiểm tra kích thước của các thành viên trong file nén. Nếu kích thước của thành viên vượt quá giới hạn, nó sẽ báo lỗi, 
# lí do mà phải giới hạn kích thước file là để ngăn chặn việc tiêu thụ tài nguyên quá mức và làm chậm hệ thống.
def unpack_7z(archive, selected, root):
    from py7zr.io import Py7zIO, WriterFactory
    # hàm Output để ghi dữ liệu vào file tạm thời, kiểm tra kích thước của dữ liệu ghi vào file. Nếu kích thước vượt quá giới hạn, nó sẽ được khai báo.
    class Output(Py7zIO):
        def __init__(self, target, limit):
            self.stream = target.open("w+b")
            self.limit = limit
            self.length = 0
        #hàm write để ghi dữ liệu vào file tạm thời, kiểm tra kích thước của dữ liệu ghi vào file. Nếu kích thước vượt quá giới hạn, nó sẽ báo lỗi.
        def write(self, data):
            end = self.stream.tell() + len(data)
            if end > self.limit:
                raise ValueError("7Z member exceeds declared size")
            written = self.stream.write(data)
            self.length = max(self.length, end)
            return written
        #hàm read để đọc dữ liệu từ file tạm thời, trả về dữ liệu đã đọc.
        def read(self, size=None):
            return self.stream.read(-1 if size is None else size)
        #hàm seek để di chuyển con trỏ đọc/ghi trong file tạm thời, trả về vị trí mới của con trỏ.
        def seek(self, offset, whence=0):
            return self.stream.seek(offset, whence)
        #hàm flush để ghi dữ liệu vào file tạm thời, đảm bảo rằng tất cả dữ liệu đã được ghi vào file.
        def flush(self):
            self.stream.flush()
        #hàm size để trả về kích thước của dữ liệu đã ghi vào file tạm thời.
        def size(self):
            return self.length
    #ghi file vào output, kiểm tra kích thước của dữ liệu ghi vào file. Nếu kích thước vượt quá giới hạn, nó sẽ báo lỗi và bỏ qua các file còn lại. Nếu tất cả các file đều được ghi thành công, nó sẽ trả về danh sách các file đã được ghi vào thư mục tạm thời.
    files = {name.replace("\\", "/"): (target, size) for name, size, _, target in selected}
    outputs = []
    # Factory chịu trách nhiệm tạo Output tương ứng với từng file mà py7zr yêu cầu giải nén.
    # Dựa vào tên file để tra cứu đường dẫn đích và giới hạn kích thước, sau đó tạo Output và lưu lại để đóng stream sau khi giải nén.
    class Factory(WriterFactory):
        def create(self, filename):
            key = Path(filename).resolve().relative_to(root).as_posix()
            target, size = files[key]
            writer = Output(target, size)
            outputs.append(writer)
            return writer
    # Giải nén các file được lựa chọn.
    # py7zr gọi Factory.create() để tạo Output cho từng file,sau đó sử dụng Output để ghi dữ liệu giải nén.
    # Cuối cùng, đóng tất cả stream đã được mở, kể cả khi xảy ra lỗi.
    try:
        archive.extract(path=root, targets=[name for name, _, _, _ in selected], factory=Factory())
    finally:
        for writer in outputs:
            writer.stream.close()

# Trích xuất nội dung của một tệp thành viên đã giải nén.
def _table_row_content(row):
    """Render only populated table cells, without noisy empty-column markers."""
    values = []
    for cell in row:
        if cell is None:
            continue
        value = str(cell).strip()
        if value:
            values.append(value)
    return "; ".join(values)


def read_zip_text(source, suffix):
    chunks = []
    with io.TextIOWrapper(source, encoding="utf-8-sig", errors="replace",
                          newline="" if suffix in {".csv", ".tsv"} else None) as stream:
        if suffix in {".csv", ".tsv"}:
            sample = stream.read(8192)
            stream.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel_tab if suffix == ".tsv" else csv.excel
            for row in csv.reader(stream, dialect):
                content = _table_row_content(row)
                if content:
                    chunks.append({"content": content, "section_title": "Table data",
                                   "page_number": None})
        else:
            while block := stream.read(64 * 1024):
                chunks.append({"content": block, "section_title": "Extracted text",
                               "page_number": None, "chunk_no": len(chunks) + 1})
            if not any(item["content"].strip() for item in chunks):
                chunks.clear()
    return chunks, None, "", "SUCCESS" if chunks else "METADATA_ONLY", bool(chunks)


def read_archive_member(path, ocr, extract, *, oda_path=None):
    suffix = path.suffix.lower()
    if suffix in {".csv", ".tsv", ".xlsx", ".xlsm"}:
        def table_chunks(rows, section):
            chunks = []
            for row in rows:
                content = _table_row_content(row)
                if content:
                    chunks.append({"content": content, "section_title": section,
                                   "page_number": None})
            return chunks

        if suffix in {".csv", ".tsv"}:
            with path.open(encoding="utf-8-sig", errors="replace", newline="") as source:
                sample = source.read(8192)
                source.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                except csv.Error:
                    dialect = csv.excel_tab if suffix == ".tsv" else csv.excel
                chunks = table_chunks(csv.reader(source, dialect), "Table data")
        else:
            from openpyxl import load_workbook
            workbook = load_workbook(path, read_only=True, data_only=True)
            try:
                chunks = [
                    chunk for sheet in workbook.worksheets
                    for chunk in table_chunks(sheet.values, f"Worksheet: {sheet.title}")
                ]
            finally:
                workbook.close()
        return chunks, None, "", "SUCCESS" if chunks else "METADATA_ONLY", bool(chunks)
    if suffix in {".dwg", ".dxf", ".svg"}:
        from core.converters.cad.oda_converter import dxf_extract, dwg_convert, find_oda, svg_extract
        if suffix == ".svg":
            _, text, _, status, detail = svg_extract(path, path.with_suffix(".png"), 1024)
        else:
            drawing = path
            if suffix == ".dwg":
                oda = find_oda(oda_path)
                if not oda:
                    return [], None, "ODA File Converter not found.", "UNSUPPORTED", False
                drawing = path.with_suffix(".dxf")
                dwg_convert(path, drawing, oda)
            _, text = dxf_extract(drawing)
            status, detail = "PARTIAL", "CAD text extracted from model space."
        chunks = [{"content": text, "section_title": "Drawing text", "page_number": None}] if text else []
        return chunks, None, detail, status, bool(chunks) and status == "SUCCESS"
    if suffix == ".ai":
        from silver_transfer.recover_exotic import ai_pdf
        previews = path.with_suffix(".previews")
        previews.mkdir()
        chunks, _, pages = ai_pdf(path, previews, 1024)
        return chunks, pages, "Read embedded PDF text (up to eight pages).", "PARTIAL", False
    return extract(path, ocr)

# Trích xuất nội dung từ tệp nén, có kiểm soát độ sâu, số thành viên và dung lượng giải nén.
def extract_archive(path, ocr, extract, supported, *, oda_path=None, depth=0, budget=None,
                    archive_temp_dir=None, extension=None, archive_progress=None, prefix=""):
    extension = extension or path.suffix.lower()
    if depth >= MAX_DEPTH:
        return [], None, "Archive nesting limit reached.", "PARTIAL", False
    if budget is None:
        total_limit = int(os.environ.get("SILVER_ARCHIVE_TOTAL_BYTES",
                                         32 * 1024**3 if extension == ".zip" else MAX_ARCHIVE_BYTES))
        member_limit = int(os.environ.get("SILVER_ARCHIVE_MEMBER_BYTES",
                                          8 * 1024**3 if extension == ".zip" else MAX_MEMBER_BYTES))
        if total_limit <= 0 or member_limit <= 0:
            raise ValueError("Archive byte limits must be positive")
        budget = [total_limit, MAX_MEMBERS, member_limit]
    chunks, errors = [], []
    complete = True
    processed = 0
    with TemporaryDirectory(prefix="silver_archive_", dir=archive_temp_dir) as directory, \
            open_archive(path, extension) as archive:
        root = Path(directory).resolve()
        entries = [entry for entry in members(archive, extension) if not excluded_path(entry[0])]
        known_archives = archive_progress["archives"] if archive_progress is not None else None
        known_files = archive_progress["files"] if archive_progress is not None else None
        if known_archives is not None:
            known_archives[prefix] = False
            for name, _, _, _ in entries:
                if PurePosixPath(name.replace("\\", "/")).suffix.lower() not in ARCHIVES:
                    known_files.setdefault(prefix + member_name(name, archive_progress), "PENDING")
            # Give files that have never been tried priority over failures from earlier passes.
            entries.sort(key=lambda entry: known_files.get(
                prefix + member_name(entry[0], archive_progress)) == "INCOMPLETE")
        selected = []
        names = Counter(PurePosixPath(name.replace("\\", "/")) for name, _, _, _ in entries)
        for name, size, entry, regular in entries:
            key = name.replace("\\", "/")
            member_path = PurePosixPath(key)
            suffix = member_path.suffix.lower()
            if (not regular or member_path.is_absolute() or ".." in member_path.parts
                    or ":" in key or names[member_path] > 1):
                errors.append(f"{name}: unsafe or duplicate member.")
                continue
            if suffix not in supported:
                errors.append(f"{name}: unsupported format.")
                continue
            member_key = prefix + member_name(name, archive_progress)
            archive_key = member_key + "!/"
            if known_files is not None and known_files.get(member_key) == "COMPLETE":
                processed += 1
                continue
            if known_archives is not None and known_archives.get(archive_key):
                processed += 1
                continue
            revisiting = known_archives is not None and archive_key in known_archives
            if not revisiting and budget[1] <= 0:
                errors.append("Archive member limit reached.")
                break
            size_limit = budget[2] if revisiting else min(budget[2], budget[0])
            if type(size) is not int or size < 0 or size > size_limit:
                errors.append(f"{name}: archive size limit reached.")
                continue
            if not revisiting:
                budget[0] -= size
                budget[1] -= 1
            selected.append((name, size, entry, root / f"member-{len(selected)}{suffix}"))
        if extension == ".7z" and selected:
            unpack_7z(archive, selected, root)
        for name, size, entry, target in selected:
            saved_name = member_name(name, archive_progress)
            try:
                streamed = False
                if extension == ".zip" and target.suffix in {".csv", ".tsv", ".txt", ".md", ".log", ".json", ".xml", ".html", ".htm", ".sql", ".py", ".yaml", ".yml"}:
                    with archive.open(entry) as source:
                        result = read_zip_text(source, target.suffix)
                    streamed = True
                elif extension != ".7z" and size > (free := shutil.disk_usage(root).free):
                    if extension != ".zip" or target.suffix != ".zip":
                        raise OSError(f"Temporary file requires {size} bytes; {free} bytes available in {root.parent}")
                    with archive.open(entry) as source:
                        result = extract_archive(source, ocr, extract, supported, extension=".zip",
                                                 oda_path=oda_path, depth=depth + 1, budget=budget,
                                                 archive_temp_dir=archive_temp_dir,
                                                 archive_progress=archive_progress, prefix=prefix + saved_name + "!/")
                    streamed = True
                elif extension != ".7z":
                    with archive.open(entry) as source, target.open("wb") as destination:
                        remaining = size
                        while data := source.read(min(1024 * 1024, remaining + 1)):
                            remaining -= len(data)
                            if remaining < 0:
                                raise ValueError("Member exceeds declared size")
                            destination.write(data)
                if not streamed and target.stat().st_size != size:
                    raise ValueError("Member size differs from archive inventory")
                if not streamed and target.suffix in ARCHIVES:
                    result = extract_archive(
                        target, ocr, extract, supported,
                        oda_path=oda_path, depth=depth + 1, budget=budget,
                        archive_temp_dir=archive_temp_dir,
                        archive_progress=archive_progress, prefix=prefix + saved_name + "!/",
                    )
                elif not streamed:
                    result = read_archive_member(target, ocr, extract, oda_path=oda_path)
                items, _, detail, status, member_complete = result
                if known_files is not None and target.suffix not in ARCHIVES:
                    known_files[prefix + saved_name] = "COMPLETE" if member_complete else "INCOMPLETE"
                processed += 1
                complete &= member_complete
                if not member_complete:
                    errors.append(f"{name}: {status}. {detail}")
                for item in items:
                    provenance = item.get("provenance", {})
                    member = provenance.get("archive_member")
                    chunks.append({**item, "provenance": {
                        **provenance, "archive_member": f"{saved_name}!/{member}" if member else saved_name,
                    }})
            except Exception as exc:
                if known_files is not None and target.suffix not in ARCHIVES:
                    known_files[prefix + saved_name] = "INCOMPLETE"
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
            finally:
                target.unlink(missing_ok=True)
    complete = complete and (bool(chunks) or processed > 0 and known_files is not None) and not errors
    if known_archives is not None:
        known_archives[prefix] = complete
    status = "SUCCESS" if complete else "PARTIAL" if processed else "FAILED" if errors else "METADATA_ONLY"
    detail = f"Read {processed}/{len(entries)} archive members."
    if errors:
        detail += " " + " ".join(errors[:20])[:4000]
        if len(errors) > 20:
            detail += f" ({len(errors) - 20} additional member notes.)"
    return chunks, None, detail, status, complete
