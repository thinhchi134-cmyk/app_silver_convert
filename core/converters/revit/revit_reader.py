"""Đọc trực tiếp metadata và phần tử BIM từ RVT bằng binding rvt-rs."""

import csv
import io
import json
import os
import re
import warnings

from core.readers.base_reader import chunk
from core.readers.database_values import positive_env


def _clip(value, limit):
    text = str(value).replace("\x00", " ").strip()
    if len(text) > limit:
        return text[:limit].rstrip() + " … [đã rút gọn]"
    return text


# Tên vật liệu Revit auto-sinh (màu RGB, phase, grade thép) không mang thông
# tin dự án — quyết định user 25/12/2026: record RVT chỉ giữ metadata và tên
# vật liệu dedup; phần tử chỉ có ID số (Wall/Floor/Framing…) thì bỏ vì không
# phục vụ tìm kiếm.
AUTO_MATERIAL_PATTERNS = (
    re.compile(r"^Render Material \d+-\d+-\d+$"),
    re.compile(r"^Phase-"),
    re.compile(r"^Grade \d+$"),
)


def _material_names(elements):
    """Tên vật liệu dedup (không phân biệt hoa thường) từ các phần tử Material."""
    names = []
    seen = set()
    auto = 0
    for element in elements:
        if element.get("class_name") != "Material":
            continue
        typed = element.get("typed") or {}
        name = str(typed.get("name") or "").strip()
        if not name:
            continue
        if any(pattern.match(name) for pattern in AUTO_MATERIAL_PATTERNS):
            auto += 1
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        names.append(name)
    names.sort(key=str.casefold)
    return names, auto


def _material_chunk(names, auto_filtered, max_chunk_chars):
    """Một chunk duy nhất gom toàn bộ tên vật liệu, cắt theo giới hạn ký tự."""
    if not names:
        return None
    header = (f"Vật liệu trong mô hình: {len(names)} tên"
              + (f", đã lọc {auto_filtered} tên auto-sinh của Revit" if auto_filtered else "")
              + ":")
    lines = [header]
    size = len(header) + 1
    kept = 0
    for name in names:
        if size + len(name) + 1 > max_chunk_chars:
            break
        lines.append(name)
        size += len(name) + 1
        kept += 1
    if kept < len(names):
        lines.append(f"… còn {len(names) - kept} tên vật liệu khác vượt giới hạn "
                     f"{max_chunk_chars} ký tự.")
    return chunk(1, "\n".join(lines), "Revit material names")


def _schedule_chunks(schedule_csv, max_records, max_chunk_chars):
    """Dự phòng: trích lịch phần tử mà rvt-rs xuất được thành CSV."""
    rows = csv.reader(io.StringIO(schedule_csv))
    try:
        headers = next(rows)
    except StopIteration:
        return [], 0
    headers = [header.strip() or f"column_{i + 1}" for i, header in enumerate(headers)]
    records = []
    for row in rows:
        if len(records) >= max_records:
            break
        values = [f"{headers[i]}: {_clip(value, 1000)}" for i, value in enumerate(row) if value.strip()]
        if values:
            records.append("Revit schedule row: " + "; ".join(values))
    chunks = []
    current = []
    current_size = 0
    for index, text in enumerate(records, start=1):
        if current and current_size + len(text) + 1 > max_chunk_chars:
            chunks.append(chunk(len(chunks) + 1, "\n".join(current), f"Revit schedule rows {index - len(current)}-{index - 1}"))
            current = []
            current_size = 0
        current.append(text)
        current_size += len(text) + 1
    if current:
        chunks.append(chunk(len(chunks) + 1, "\n".join(current), f"Revit schedule rows {len(records) - len(current) + 1}-{len(records)}"))
    return chunks, len(records)


def read(path, ext=".rvt", ocr=None):
    size = path.stat().st_size
    if size == 0:
        return [], None, "Tệp RVT rỗng (0 byte), không có nội dung để trích xuất.", "EMPTY", False

    try:
        import rvt
    except ImportError:
        return [], None, (
            "Chưa cài bộ đọc rvt-rs cho Python này. Cài bằng: "
            "python -m pip install --user 'rvt>=0.29,<0.30'."
        ), "UNSUPPORTED", False

    max_file_bytes = positive_env("SILVER_RVT_MAX_FILE_BYTES", 2 * 1024 * 1024 * 1024)
    max_elements = positive_env("SILVER_RVT_MAX_ELEMENTS", 20000)
    max_chunk_chars = positive_env("SILVER_RVT_MAX_CHUNK_CHARS", 8000)
    if size > max_file_bytes:
        detail = (
            f"RVT lớn {size} byte, vượt giới hạn SILVER_RVT_MAX_FILE_BYTES="
            f"{max_file_bytes}. Tăng giới hạn sau khi cân nhắc RAM còn trống."
        )
        return [chunk(1, f"Tệp Revit: {path.name}. Kích thước: {size} byte.", "Revit file")], None, detail, "METADATA_ONLY", False

    parse_warnings = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = rvt.RevitFile(str(path), max_file_bytes=max_file_bytes)
            metadata = model.metadata(redact=True)
            counts = model.element_counts()
            elements = model.decoded_elements()
            unread_streams = model.unread_streams()
            parse_warnings = [str(item.message) for item in caught]
    except Exception as error:
        return [], None, f"Không đọc được RVT: {type(error).__name__}: {_clip(error, 1500)}", "FAILED", False

    metadata_lines = [f"Mô hình Revit: {metadata.get('title') or path.stem}."]
    for key, label in (
        ("revit_version", "Phiên bản Revit"),
        ("build", "Bản dựng"),
        ("last_saved", "Lưu lần cuối"),
        ("workshared", "Worksharing"),
        ("document_guid", "Document GUID"),
        ("document_increments", "Số lần lưu"),
        ("locale", "Ngôn ngữ mô hình"),
    ):
        value = metadata.get(key)
        if value not in (None, ""):
            metadata_lines.append(f"{label}: {_clip(value, 500)}.")
    total_count = counts.get("total") if isinstance(counts, dict) else None
    by_class = counts.get("by_class", {}) if isinstance(counts, dict) else {}
    if total_count is not None:
        metadata_lines.append(f"Tổng phần tử giải mã được: {total_count}.")
    if by_class:
        summary = ", ".join(f"{name}: {count}" for name, count in sorted(by_class.items()))
        metadata_lines.append(f"Số lượng theo lớp: {_clip(summary, 3000)}.")
    try:
        schema = model.schema_summary()
        metadata_lines.append(
            "Schema RVT: " + ", ".join(f"{key}={value}" for key, value in schema.items()) + "."
        )
    except Exception:
        pass
    output = [chunk(1, "\n".join(metadata_lines), "Revit model metadata")]

    names, auto_filtered = [], 0
    if elements:
        names, auto_filtered = _material_names(elements[:max_elements])
        names_chunk = _material_chunk(names, auto_filtered, max_chunk_chars)
        if names_chunk:
            names_chunk["chunk_no"] = len(output) + 1
            output.append(names_chunk)
        included = len(names)
        extraction_method = "metadata + material names"
    else:
        included = 0
        extraction_method = "metadata only"
        try:
            schedule, schedule_count = _schedule_chunks(
                model.schedule_csv(kind="elements"), max_elements, max_chunk_chars,
            )
        except Exception as error:
            schedule, schedule_count = [], 0
            parse_warnings.append(f"schedule_csv: {type(error).__name__}: {_clip(error, 500)}")
        for item in schedule:
            item["chunk_no"] = len(output) + 1
        if schedule:
            output.extend(schedule)
            included = schedule_count
            extraction_method = "Revit element schedule CSV"

    partial_reasons = []
    if elements:
        if total_count is not None and total_count > len(elements):
            partial_reasons.append(f"giải mã {len(elements)}/{total_count} phần tử")
        if len(elements) >= max_elements:
            partial_reasons.append(f"đã chạm giới hạn SILVER_RVT_MAX_ELEMENTS={max_elements}")
    if unread_streams:
        partial_reasons.append(f"rvt-rs còn {len(unread_streams)} stream vượt giới hạn giải mã")
    if parse_warnings:
        partial_reasons.append("có cảnh báo giải mã: " + " | ".join(parse_warnings[:5]))

    if not elements and included == 0:
        status = "METADATA_ONLY"
        complete = False
        summary = "rvt-rs đọc được metadata nhưng không trích xuất được phần tử."
    else:
        complete = not partial_reasons
        status = "SUCCESS" if complete else "PARTIAL"
        if elements and names:
            summary = (f"Đã trích xuất metadata Revit và {len(names)} tên vật liệu dedup"
                       + (f" (lọc {auto_filtered} tên auto-sinh của Revit)" if auto_filtered else "")
                       + ". Phần tử chỉ có ID số không đưa vào record vì không phục vụ tìm kiếm.")
        elif elements:
            summary = (f"Đã trích xuất metadata Revit; {len(elements)} phần tử giải mã được"
                       + (f" không còn tên vật liệu nào sau khi lọc {auto_filtered} tên auto-sinh."
                          if auto_filtered else " không chứa tên vật liệu nào."))
        else:
            summary = f"Đã trích xuất {included} phần tử bằng {extraction_method}."
    if partial_reasons:
        summary += " Giới hạn/cảnh báo: " + "; ".join(partial_reasons) + "."
    summary = _clip(summary, 1900)
    return output, None, summary, status, complete
