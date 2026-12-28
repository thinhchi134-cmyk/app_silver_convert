"""Read legacy Office and archive members through temporary, private copies."""

from collections import Counter
import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import stat
import subprocess
from tempfile import TemporaryDirectory
import zipfile

from core.source.exclusions import excluded_path
from .archive_summary import ArchiveChunks, REUSABLE, adaptive, finished, reusable_key, unique_entries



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
        # The Excel reader uses the workbook stem when the title is empty.
        stem = path.stem if extension == ".xlsx" else "source"
        source = root / (stem + path.suffix.lower())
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
def read_archive_member(path, ocr, extract, *, oda_path=None, archive_temp_dir=None, detected_extension=None):
    suffix = detected_extension or path.suffix.lower()
    if suffix == ".svg":
        from core.converters.cad.oda_converter import svg_extract
        _, text, _, status, detail = svg_extract(path, path.with_suffix(".png"), 1024)
        chunks = [{"content": text, "section_title": "Drawing text", "page_number": None}] if text else []
        return chunks, None, detail, status, bool(chunks) and status == "SUCCESS"
    if suffix == ".ai":
        from silver_transfer.recover_exotic import ai_pdf
        previews = path.with_suffix(".previews")
        previews.mkdir()
        chunks, _, pages = ai_pdf(path, previews, 1024)
        return chunks, pages, "Read embedded PDF text (up to eight pages).", "PARTIAL", False
    return extract(path, ocr, oda_path=oda_path, archive_temp_dir=archive_temp_dir,
                   detected_extension=detected_extension)

# Trích xuất nội dung từ tệp nén, có kiểm soát độ sâu, số thành viên và dung lượng giải nén.
def extract_archive(path, ocr, extract, supported, *, oda_path=None, depth=0, budget=None,
                    archive_temp_dir=None, extension=None, archive_progress=None, prefix="", cache=None):
    from core.readers.file_type_detector import detect_extension, detect_from_header, NUMERIC_SUFFIX
    from core.readers.auxiliary_readers import TEMP_EXTENSIONS
    from core.processing.filename_normalizer import clean_filename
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
    output, errors = ArchiveChunks(), []
    if cache is None:
        cache = {}
    duplicates = summarized = 0
    complete = True
    processed = 0
    with TemporaryDirectory(prefix="silver_archive_", dir=archive_temp_dir) as directory, \
            open_archive(path, extension) as archive:
        root = Path(directory).resolve()
        entries = [entry for entry in members(archive, extension) if not excluded_path(entry[0])]
        entries = unique_entries(entries, extension)
        types = Counter(PurePosixPath(n).suffix.lower() for n, *_ in entries)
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
        names = Counter(str(PurePosixPath(name.replace("\\", "/"))).casefold() for name, _, _, _ in entries)
        groups = {}
        context_only = set()
        companions = {".log", ".edb", ".$et", ".dwg", ".pdf"}
        pending_groups = set()
        if extension == ".zip" and known_files is not None:
            for name, _, _, _ in entries:
                if known_files.get(prefix + member_name(name, archive_progress)) not in ("COMPLETE", "SUMMARIZED"):
                    path_in_zip = PurePosixPath(name.replace("\\", "/"))
                    pending_groups.add((path_in_zip.parent, path_in_zip.stem.casefold()))
        for name, size, entry, regular in entries:
            key = name.replace("\\", "/")
            member_path = PurePosixPath(key)
            suffix = Path(clean_filename(member_path.name)).suffix.lower()
            if (not regular or member_path.is_absolute() or ".." in member_path.parts
                    or ":" in key or names[str(member_path).casefold()] > 1
                    or not member_path.name or member_path.name.endswith((" ", "."))
                    or PureWindowsPath(member_path.name).is_reserved()):
                errors.append(f"{name}: unsafe or duplicate member.")
                continue
            if suffix and suffix not in supported and suffix != ".docm" and not NUMERIC_SUFFIX.fullmatch(suffix):
                errors.append(f"{name}: unsupported format.")
                continue
            member_key = prefix + member_name(name, archive_progress)
            archive_key = member_key + "!/"
            group = (member_path.parent, member_path.stem.casefold())
            if known_files is not None and known_files.get(member_key) in ("COMPLETE", "SUMMARIZED"):
                if known_files[member_key] == "SUMMARIZED":
                    complete = False
                    summarized += 1
                processed += 1
                if group not in pending_groups or suffix not in companions:
                    continue
                context_only.add(name)
            if known_archives is not None and known_archives.get(archive_key):
                if known_archives[archive_key] == "SUMMARIZED":
                    complete = False
                    summarized += 1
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
            target = root / f"member-{len(selected)}" / member_path.name
            if extension == ".zip":
                # Use generated directories, never paths supplied by the archive.
                if suffix in {".ai", ".svg"}:
                    group = (member_path, suffix)
                folder = groups.setdefault(group, root / f"group-{len(groups)}")
                target = folder / member_path.name
            else:
                target.parent.mkdir()
            selected.append((name, size, entry, target))
        if extension == ".zip":
            selected.sort(key=lambda item: (str(item[3].parent), item[3].suffix.lower() not in companions))
        if extension == ".7z" and selected:
            unpack_7z(archive, selected, root)
        for index, (name, size, entry, target) in enumerate(selected):
            saved_name = member_name(name, archive_progress)
            detected = target.suffix.lower()
            try:
                key = None
                digest = None
                streamed = False
                if extension == ".zip":
                    target.parent.mkdir(exist_ok=True)
                if extension != ".7z" and size > (free := shutil.disk_usage(root).free):
                    if extension != ".zip" or detected != ".zip":
                        raise OSError(f"Temporary file requires {size} bytes; {free} bytes available in {root.parent}")
                    with archive.open(entry) as source:
                        result = extract_archive(source, ocr, extract, supported, extension=".zip",
                                                 oda_path=oda_path, depth=depth + 1, budget=budget,
                                                 archive_temp_dir=archive_temp_dir,
                                                 archive_progress=archive_progress, prefix=prefix + saved_name + "!/", cache=cache)
                    streamed = True
                elif extension != ".7z":
                    if detected in REUSABLE:
                        digest = hashlib.sha256()
                    with archive.open(entry) as source, target.open("wb") as destination:
                        remaining = size
                        while data := source.read(min(1024 * 1024, remaining + 1)):
                            remaining -= len(data)
                            if remaining < 0:
                                raise ValueError("Member exceeds declared size")
                            destination.write(data)
                            if digest is not None:
                                digest.update(data)
                if not streamed and target.stat().st_size != size:
                    raise ValueError("Member size differs from archive inventory")
                if name in context_only:
                    continue
                if not streamed:
                    detected = detect_extension(target)
                    if detected in TEMP_EXTENSIONS or detected == ".dat":
                        signature = detect_from_header(target)
                        if signature in ARCHIVES:
                            detected = signature
                    if detected not in supported and detected != ".docm":
                        raise ValueError("Unsupported member format")
                if not streamed and detected in ARCHIVES:
                    result = extract_archive(
                        target, ocr, extract, supported, extension=detected,
                        oda_path=oda_path, depth=depth + 1, budget=budget,
                        archive_temp_dir=archive_temp_dir,
                        archive_progress=archive_progress, prefix=prefix + saved_name + "!/", cache=cache,
                    )
                elif not streamed:
                    key = reusable_key(target, detected, digest)
                    if key in cache:
                        original = cache[key]
                        duplicates += 1
                        result = ([{"content": f"{saved_name} · Trùng nội dung với {original}",
                                    "section_title": "Bản trùng", "page_number": None}],
                                  None, "", "SUCCESS", False)
                    else:
                        result = adaptive(target, detected, ocr)
                        if result is None:
                            result = read_archive_member(target, ocr, extract, oda_path=oda_path,
                                                         archive_temp_dir=archive_temp_dir, detected_extension=detected)
                items, _, detail, status, member_complete = result
                done = finished(detected, items, status, member_complete, detail)
                if detected in ARCHIVES and known_archives is not None:
                    done = bool(known_archives.get(prefix + saved_name + "!/"))
                if done and items and key is not None:
                    cache.setdefault(key, prefix + saved_name)
                if known_files is not None and target.suffix.lower() not in ARCHIVES:
                    known_files[prefix + saved_name] = ("COMPLETE" if member_complete else
                                                       "SUMMARIZED" if done else "INCOMPLETE")
                processed += 1
                complete &= member_complete
                if not done:
                    errors.append(f"{name}: {status}. {detail[:350]}")
                elif not member_complete:
                    summarized += 1
                for item in items:
                    provenance = item.get("provenance", {})
                    member = provenance.get("archive_member")
                    output.add({**item, "provenance": {
                        "member_extension": detected,
                        **provenance, "archive_member": f"{saved_name}!/{member}" if member else saved_name,
                    }})
            except Exception as exc:
                if known_files is not None and target.suffix.lower() not in ARCHIVES and name not in context_only:
                    known_files[prefix + saved_name] = "INCOMPLETE"
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
            finally:
                if extension != ".zip":
                    target.unlink(missing_ok=True)
                elif index+1 == len(selected) or selected[index+1][3].parent != target.parent:
                    if target.parent.exists():
                        shutil.rmtree(target.parent)
    chunks = output.render()
    if known_files is not None:
        for member in output.truncated:
            if known_files.get(prefix + member) == "COMPLETE":
                known_files[prefix + member] = "SUMMARIZED"
    complete = complete and not output.truncated and (bool(chunks) or processed > 0 and known_files is not None) and not errors
    if known_archives is not None:
        known_archives[prefix] = complete or ("SUMMARIZED" if processed and not errors else False)
    status = "SUCCESS" if complete else "PARTIAL" if processed else "FAILED" if errors else "METADATA_ONLY"
    detail = f"Đã xử lý {processed}/{len(entries)} mục trong {extension}."
    if types:
        detail += " " + ", ".join(f"{ext or 'Không đuôi'}: {n}" for ext, n in types.most_common(20)) + "."
    if summarized:
        detail += f" Đã tóm tắt: {summarized}."
    if duplicates:
        detail += f" Trùng nội dung: {duplicates}."
    if output.truncated:
        detail += f" Giới hạn {output.limit} byte cho chunks, lược nội dung của {len(output.truncated)} file."
    if entries:
        detail += " Tệp mẫu: " + ", ".join(n for n, *_ in entries[:6])[:450] + "."
    if errors:
        detail += " " + " ".join(errors[:20])[:4000]
        if len(errors) > 20:
            detail += f" ({len(errors) - 20} additional member notes.)"
    return chunks, None, detail, status, complete
