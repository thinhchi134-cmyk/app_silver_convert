from pathlib import Path, PureWindowsPath

from core.processing.filename_normalizer import clean_filename

# tạo một chỉ mục các tệp trong thư mục gốc, ánh xạ tên tệp và đường dẫn tương đối sang các đối tượng Path.
def file_index(root):
    by_name = {}
    by_relative = {}
    for p in root.rglob('*'):
        if not p.is_file():
            continue
        if not p.resolve().is_relative_to(root):
            continue
        by_name.setdefault(p.name.casefold(), []).append(p)
        by_relative[p.relative_to(root).as_posix().casefold()] = p
    return by_name, by_relative

# xác định vị trí tệp gốc dựa trên thông tin trong bản ghi, tìm kiếm trong chỉ mục các tệp đã tạo. Nếu tìm thấy một tệp duy nhất phù hợp, trả về đối tượng Path của nó; nếu không tìm thấy hoặc có nhiều tệp phù hợp, trả về thông báo lỗi thích hợp.
def resolve_file(record, root, by_name, by_relative):
    original = Path(record.get('file_path') or '')
    if original.is_absolute():
        candidate = original.resolve()
        if candidate.is_relative_to(root):
            exact = by_relative.get(candidate.relative_to(root).as_posix().casefold())
            if exact is not None:
                return exact, None
    raw_path = str(record.get('file_path') or '').replace('/', '\\')
    pieces = list(PureWindowsPath(raw_path).parts)
    # Đường dẫn thực tế có thể chứa nhiều thư mục tên 03_PROJECTS.
    suffixes = []
    for i, part in enumerate(pieces):
        if part.casefold() == '03_projects':
            suffixes.append(pieces[i + 1:])
    if not suffixes:
        suffixes = [pieces[-2:]]
    prefixes = [""]
    seen_wrappers = {root}
    wrapper = root
    while (wrapper / "03_PROJECTS").is_dir() and not (wrapper / "03_PROJECTS").is_symlink():
        wrapper = wrapper / "03_PROJECTS"
        resolved = wrapper.resolve()
        if not resolved.is_relative_to(root) or resolved in seen_wrappers:
            break
        seen_wrappers.add(resolved)
        prefixes.append(wrapper.relative_to(root).as_posix().casefold() + "/")
    for suffix in suffixes:
        if not suffix: continue
        suffix = list(suffix)
        original_relative = '/'.join(suffix).casefold()
        suffix[-1] = clean_filename(suffix[-1])
        cleaned_relative = '/'.join(suffix).casefold()
        for prefix in prefixes:
            match = by_relative.get(prefix + original_relative) or by_relative.get(prefix + cleaned_relative)
            if match is not None:
                return match, None
        candidate = root.joinpath(*suffix)
        if candidate.resolve().is_relative_to(root) and candidate.is_file():
            return candidate, None
    name = clean_filename(record.get('file_name') or (pieces[-1] if pieces else ''))
    matches = by_name.get(name.casefold(), [])
    if len(matches) == 1:
        return matches[0], None
    if not matches:
        return None, 'raw file not found (check --raw-root or source path)'
    return None, f'ambiguous filename: {len(matches)} matching raw files; cannot safely choose'
