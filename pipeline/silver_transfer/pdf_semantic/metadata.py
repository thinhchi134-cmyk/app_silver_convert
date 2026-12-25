"""Metadata enrichment for PDFs (spec section 18).

Reuses the image pipeline's path/folder-context algorithm. Filesystem and PDF
metadata are context only: they never override values read from the document,
never become evidence, and technical dates are kept apart from the caption.
"""
from __future__ import annotations

from pathlib import Path

from ..image_paths import folder_context, normalized, PROJECT, GENERIC


def pdf_metadata(doc) -> dict:
    """Technical PDF metadata, kept separate from semantic description."""
    meta = doc.metadata or {}
    result = {}
    for key, name in (("title", "title"), ("author", "author"), ("subject", "subject"),
                      ("keywords", "keywords"), ("creator", "creator"),
                      ("producer", "producer"), ("creationDate", "pdf_creation_date"),
                      ("modDate", "pdf_modification_date")):
        value = meta.get(key)
        if value and str(value).strip() and not str(value).strip().lower().startswith("untitled"):
            result[name] = str(value).strip()[:200]
    return result


def build_context(path: Path, root: Path | None = None, folder_hint: str = "",
                  manifest: dict | None = None) -> dict:
    """Filesystem + optional manifest context using the image-pipeline rules."""
    row = {"provenance": {}, "folder_hint": folder_hint or None}
    root = root or path.parent
    folder_context(row, path, manifest or {})
    context = {name: row[name] for name in
               ("project_name", "project_code", "work_item", "zone", "floor")
               if row.get(name)}
    context["folder_path"] = row.get("folder_path")
    context["parent_folder"] = row.get("parent_folder")
    context["filing_sentence"] = filing_sentence(context, path)
    context["sources"] = dict(row["provenance"])
    return context


def filing_sentence(context: dict, path: Path) -> str:
    project = context.get("project_name")
    code = context.get("project_code")
    if code and PROJECT.fullmatch(str(code)):
        project = f"{project} ({code})" if project else code
    items = [context.get("work_item")]
    for name, label in (("floor", "tầng"), ("zone", "khu")):
        value = context.get(name)
        if value:
            items.append(str(value) if normalized(str(value)).startswith((f"{label} ", "tang ", "block "))
                         else f"{label} {value}")
    location = " ".join(v for v in items if v)
    name = path.name
    if project and location:
        return f"Tệp {name} thuộc hồ sơ {location} của dự án {project}."
    if project:
        return f"Tệp {name} thuộc hồ sơ dự án {project}."
    if location:
        return f"Tệp {name} được lưu trong hồ sơ {location}."
    return f"Tệp {name}."