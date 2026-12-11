"""Đọc bảng công việc và mốc của Microsoft Project qua MPXJ."""

from .base_reader import chunk


def read(path, ext, ocr):
    try:
        import jpype
        import mpxj  # Đăng ký thư viện Java trước khi khởi động JVM.
    except ImportError:
        return [], None, "Cần gói mpxj và Java để đọc Microsoft Project.", "UNSUPPORTED", False
    if not jpype.isJVMStarted():
        try:
            jpype.startJVM()
        except (OSError, RuntimeError) as error:
            return [], None, f"Không khởi động được Java cho MPXJ: {error}", "UNSUPPORTED", False
    from org.mpxj.reader import UniversalProjectReader

    project = UniversalProjectReader().read(str(path))
    chunks = []
    for task in project.getTasks():
        if task is None or not task.getName():
            continue
        name = str(task.getName())
        lines = [f"Công việc: {name}", f"Mã: {task.getID()}",
                 f"Mốc: {'Có' if task.getMilestone() else 'Không'}"]
        for title, date in (("Bắt đầu", task.getStart()), ("Kết thúc", task.getFinish())):
            if date is not None:
                lines.append(f"{title}: {date}")
        chunks.append(chunk(len(chunks) + 1, "\n".join(lines), name[:200]))
    return chunks, None, "Trích công việc, mốc và ngày theo lịch lưu trong MPP.", "PARTIAL" if chunks else "METADATA_ONLY", False
