"""Lấy metadata shortcut từ chính tệp."""

SHELL_LINK_HEADER = bytes.fromhex("4c0000000114020000000000c000000000000046")


def read(path, ext, ocr):
    with path.open("rb") as stream:
        shell_link = stream.read(len(SHELL_LINK_HEADER)) == SHELL_LINK_HEADER
    if not shell_link:
        if ext == ".mas":
            return [], None, "Đuôi MAS có thể là shortcut Access. Chưa xác nhận được cấu trúc hoặc đích.", "METADATA_ONLY", False
        return [], None, "Không khớp header Windows Shell Link.", "UNSUPPORTED", False
    try:
        import pylnk3
    except ImportError:
        return [], None, "Đã nhận diện Windows Shell Link. Cần pylnk3 để đọc đích.", "METADATA_ONLY", False
    target = pylnk3.parse(str(path)).path
    detail = f"Đích khai báo trong shortcut: {target}" if target else "Shortcut chưa xác định được đích."
    return [], None, detail, "METADATA_ONLY", False
