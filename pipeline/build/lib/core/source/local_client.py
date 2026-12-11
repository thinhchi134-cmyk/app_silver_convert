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
        by_relative.setdefault(p.relative_to(root).as_posix().casefold(), []).append(p)
    return by_name, by_relative

# xác định vị trí tệp gốc dựa trên thông tin trong bản ghi, tìm kiếm trong chỉ mục các tệp đã tạo. Nếu tìm thấy một tệp duy nhất phù hợp, trả về đối tượng Path của nó; nếu không tìm thấy hoặc có nhiều tệp phù hợp, trả về thông báo lỗi thích hợp.
def resolve_file(record, root, by_name, by_relative):
    """Match the original path within the selected source, including moved roots."""
    raw_paths = [value for key in ("source_path", "file_path")
                 if isinstance(value := record.get(key), str) and value.strip()]
    if not raw_paths and record.get("file_name"):
        raw_paths.append(record["file_name"])
    root_parts = tuple(part.casefold() for part in PureWindowsPath(root).parts)
    relocated = []
    for value in dict.fromkeys(raw_paths):
        original = PureWindowsPath(value)
        absolute = original.is_absolute() or Path(value).is_absolute()
        parts = original.parts[1:] if original.anchor else original.parts
        if not parts or ".." in parts or any(":" in part or "\0" in part for part in parts):
            return None, "invalid source path"
        if original.anchor and not absolute:
            return None, "invalid source path"
        names = dict.fromkeys((parts[-1].casefold(), clean_filename(parts[-1]).casefold()))
        if absolute:
            original_parts = tuple(part.casefold() for part in original.parts)
            if original_parts[:len(root_parts)] != root_parts:
                if len(parts) > 1:
                    relocated.append((parts, names))
                continue
            parts = parts[len(root_parts) - 1:]
            if not parts:
                continue
        for name in names:
            matches = by_relative.get("/".join((*parts[:-1], name)).casefold(), [])
            if matches:
                return select_source(matches, root)
        if len(parts) == 1 and not original.anchor:
            relocated.append((parts, names))

    # A moved absolute path must share at least its parent folder with the candidate.
    # Score only files with the same basename, so the lookup does not rescan the tree.
    scores = {}
    for parts, names in relocated:
        minimum = 2 if len(parts) > 1 else 1
        parents = tuple(part.casefold() for part in parts[:-1])
        for name in names:
            for candidate in by_name.get(name, []):
                candidate_parents = candidate.relative_to(root).parts[:-1]
                # Include the selected root name when the historical path ended in it.
                candidate_parents = (root.name, *candidate_parents)
                score = 1
                for left, right in zip(reversed(parents), reversed(candidate_parents)):
                    if left != right.casefold():
                        break
                    score += 1
                if score >= minimum:
                    scores[candidate] = max(score, scores.get(candidate, 0))
    if scores:
        best = max(scores.values())
        return select_source([path for path, score in scores.items() if score == best], root)
    return None, "raw file not found (check --raw-root or source path)"


def select_source(matches, root):
    if len(matches) > 1:
        return None, f"ambiguous source path: {len(matches)} matching raw files; cannot safely choose"
    path = matches[0]
    if path.is_file() and path.resolve().is_relative_to(root):
        return path, None
    return None, "raw file not found within the selected source"
