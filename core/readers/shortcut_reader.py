"""Read Windows Shell Link metadata without opening or following its target."""

from pathlib import Path

from .base_reader import chunk


SHELL_LINK_HEADER = bytes.fromhex("4c0000000114020000000000c000000000000046")


def _metadata(path, ext, header, detail, format_name="Unidentified"):
    size = path.stat().st_size
    content = (
        f"{format_name}; tệp {path.name}; đuôi {ext or '(không có)'}; kích thước {size} byte; "
        f"16 byte đầu: {header.hex(' ') or '(rỗng)'}."
    )
    return [chunk(1, content, "Metadata shortcut")], None, detail, "METADATA_ONLY", False


def read(path, ext, ocr):
    with path.open("rb") as stream:
        header = stream.read(64)
    if not header.startswith(SHELL_LINK_HEADER):
        return _metadata(
            path, ext, header[:16],
            "Không khớp cấu trúc Windows Shell Link. Giữ lại metadata để tìm theo tên; "
            "đuôi MAS chưa đủ để kết luận loại định dạng.",
        )

    try:
        import pylnk3
    except ImportError:
        return _metadata(
            path, ext, header[:16],
            "Đã nhận diện header Windows Shell Link nhưng máy chưa có pylnk3 để đọc đường dẫn đích.",
            "Windows Shell Link",
        )

    try:
        link = pylnk3.parse(str(path))
        target = str(getattr(link, "path", "") or "").strip()
    except Exception as error:
        return _metadata(
            path, ext, header[:16],
            f"Header giống Windows Shell Link nhưng không phân tích được: {type(error).__name__}: {error}",
            "Windows Shell Link",
        )

    if not target:
        return _metadata(
            path, ext, header[:16], "Shortcut hợp lệ nhưng không đọc được đường dẫn đích.",
            "Windows Shell Link",
        )

    target_path = Path(target)
    if not target_path.is_absolute():
        working_dir = str(getattr(link, "working_dir", "") or "").strip()
        target_path = (Path(working_dir) if working_dir else path.parent) / target_path
    try:
        if target_path.exists():
            target_state = "đích hiện truy cập được"
        else:
            target_state = "không tìm thấy đích tại thời điểm kiểm tra"
    except OSError as error:
        target_state = f"không kiểm tra được quyền truy cập đích ({type(error).__name__})"

    content = (
        f"Windows Shell Link; shortcut {path.name}; đường dẫn đích được khai báo: {target}; "
        f"trạng thái: {target_state}."
    )
    detail = f"Đã đọc đường dẫn đích từ shortcut: {target}; {target_state}."
    return [chunk(1, content, "Đường dẫn shortcut")], None, detail, "METADATA_ONLY", False
