"""Derive filing context from source paths without using it as visual evidence."""
import re
import unicodedata
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit, parse_qs

PROJECT = re.compile(r"^(P\d{3,8})(?:[\s_.-]+(.+))?$", re.I)
GENERIC = {"raw", "input", "images", "photos", "03 projects", "project", "projects",
           "hinh anh cong truong", "hinh anh", "anh", "documents", "shared documents"}
ITEMS = {
    "ho boi": "hồ bơi", "be boi": "bể bơi", "san": "sàn", "san mai": "sàn mái",
    "tang ham": "tầng hầm", "phan mong": "phần móng", "mong": "móng",
    "cot thep": "cốt thép", "thi cong cot thep": "thi công cốt thép",
    "hoan thien": "hoàn thiện", "mat dung": "mặt đứng", "chong tham": "chống thấm",
    "bao cao tuan": "báo cáo tuần",
}


def path_text(value):
    value = str(value).replace("\\", "/")
    if value.lower().startswith(("https://", "http://", "file://")):
        url = urlsplit(value)
        params = parse_qs(url.query)
        return (params.get("id") or params.get("RootFolder") or [unquote(url.path)])[0]
    return value


def normalized(value):
    plain = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.sub(r"[\s_.-]+", " ", plain).strip()


def folder_context(row, path, record):
    sources = row["provenance"]
    origins = [(record.get(k), k) for k in ("folder_url", "folder_link", "folder_path",
                                            "file_path", "source_path")]
    origins += [(row.pop("folder_hint", None), "folder_link"), (path, "local_path")]
    derived = {}
    for origin, source in origins:
        if not origin:
            continue
        parent = PurePosixPath(path_text(origin))
        if not source.startswith("folder"):
            parent = parent.parent
        parts = parent.parts
        for i in reversed(range(len(parts))):
            part = parts[i]
            match = PROJECT.fullmatch(part)
            if match:
                code, name = match.groups()
                if name and re.fullmatch(r"P\d+(?:\s.*)?", name, re.I):
                    continue  # archive bucket, e.g. P100-P051
                derived.setdefault("project_code", (code.upper(), source))
                if name and not name.isdigit():
                    derived.setdefault("project_name", (name.replace("_", " "), source))
                break
            if i and normalized(parts[i-1]) in {"projects", "03 projects", "project", "du an"}:
                if normalized(part) not in GENERIC and not part.isdigit():
                    derived.setdefault("project_name", (part.replace("_", " "), source))
                break
            if normalized(part) == "raw" and i and normalized(parts[i-1]) not in GENERIC:
                parent_name = parts[i-1]
                if not PROJECT.fullmatch(parent_name) and len(parent_name.split()) > 1:
                    derived.setdefault("project_name", (parent_name.replace("_", " "), source))
            label = re.sub(r"^(?:\d{6,8} |hinh anh )+", "", normalized(part))
            if label in GENERIC:
                continue
            for field, pattern in (("floor", r"\btang (\d{1,3}|b\d{1,2})\b"),
                                   ("zone", r"\b(?:khu|block) ([a-z]\d{0,2}|\d{1,3})\b")):
                found = re.search(pattern, label)
                if found:
                    derived.setdefault(field, (found[1].upper(), source))
                    label = label.replace(found[0], "").strip()
            if label in ITEMS:
                derived.setdefault("work_item", (ITEMS[label], source))
    for field, (value, source) in derived.items():
        if field.startswith("project_") and any(
                row.get(k) and normalized(row[k]) != normalized(derived[k][0])
                for k in ("project_code", "project_name") if k in derived):
            row["requires_review"] = True
            continue
        if row.get(field):
            if normalized(row[field]) != normalized(value):
                row["requires_review"] = True
            continue
        row[field] = value
        sources[field] = source


def filing_sentence(row):
    project = row.get("project_name")
    code = row.get("project_code")
    if code and PROJECT.fullmatch(code):
        project = f"{project} ({code})" if project else code
    items = [row.get("work_item")]
    for name, label in (("floor", "tầng"), ("zone", "khu")):
        value = row.get(name)
        if value:
            items.append(value if normalized(value).startswith(("tang ", "khu ", "block "))
                         else f"{label} {value}")
    location = " ".join(v for v in items if v)
    if project and location:
        return f"Ảnh thuộc hồ sơ {location} của dự án {project}."
    if project:
        return f"Ảnh thuộc hồ sơ dự án {project}."
    if location:
        return f"Ảnh được lưu trong hồ sơ {location}."
    return ""

