"""Offline Silver label proposals and resumable per-batch reporting."""

from collections import Counter
from contextlib import closing
from core.processing.image_outputs import batch_lines
from core.processing.unicode_normalizer import normalize_record
import csv
import json
from pathlib import Path, PureWindowsPath
import re
import unicodedata


RULES = {
    "DISC_STRUCTURE": "ket cau|structural design|cot thep|thep ?san(?! xuat)",
    "DISC_ARCHITECTURE": "kien truc|architectural plan",
    "DISC_INTERIOR": "noi that|interior design",
    "DOC_QUOTATION": "bao gia|quotation",
    "DOC_ESTIMATE": "du toan|cost estimate",
    "DOC_DESIGN_REPORT": "thuyet minh|design report",
    "DOC_DESIGN_REVIEW": "tham tra|design review",
    "DOC_CALCULATION": "bang tinh|tinh toan|calculation sheet",
    "DRAW_PLAN": "mat bang|floor plan",
    "DRAW_SECTION": "mat cat|cross section",
    "DRAW_DETAIL": "chi tiet|drawing detail",
    "ELEM_SLAB": "thep ?san(?! xuat)|san be tong|slab|san du ung luc",
    "ELEM_BEAM": "thep dam|dam san|beam|tiet dien dam",
    "ELEM_COLUMN": "thep cot|tiet dien cot|column reinforcement",
    "ELEM_FOUNDATION": "mong coc|mong bang|mong don|foundation",
    "ELEM_PILE": "mong coc|dai coc|pile|coc khoan nhoi",
    "TECH_REINFORCEMENT": "thep ?san(?! xuat)|thep dam|thep cot|cot thep|rebar|reinforcement",
    "TECH_WIND_LOAD": "tai trong gio|wind load",
}


IMAGE_EXTENSIONS = frozenset(
    ".jpg .jpeg .png .webp .bmp .tif .tiff .gif .jfif .ico .psd .emf .eps .svg .heic .avif".split()
)

# Folder evidence describes the filing context, not necessarily the visible subject.
IMAGE_CONTEXT = {
    "PHOTO_EXISTING_CONDITION": ("hien trang|existing conditions?", "ảnh hiện trạng"),
    "PHOTO_SITE": ("hinh anh cong trinh|anh cong trinh|site photos?", "ảnh công trình"),
    "PHOTO_CONSTRUCTION": ("hinh thi cong|anh thi cong|construction photos?", "ảnh thi công"),
    "DOC_RENDER": ("phoi canh|renderings?", "phối cảnh"),
    "DISC_ARCHITECTURE": ("kien truc|architectural drawings?", "kiến trúc"),
    "DISC_INTERIOR": ("noi that|interior design", "nội thất"),
    "REF_QUOTATION": ("bao gia|quotations?", "tài liệu báo giá"),
    "REF_COLUMN_CALCULATION": ("tinh thep cot|column calculations?", "tính thép cột"),
    "ELEM_STAIR": ("cau thang|staircase", "cầu thang"),
}
IMAGE_SUBJECT = {
    "SPACE_LIVING_ROOM": ("phong khach|living room", "phòng khách"),
    "SPACE_BEDROOM": ("phong ngu|bedroom", "phòng ngủ"),
    "ELEM_ROLLER_DOOR": ("cua cuon(?:jpg)?|roller shutter", "cửa cuốn"),
    "ELEM_SLIDING_DOOR": ("cua lua|sliding door", "cửa lùa"),
    "ELEM_SCREEN_DOOR": ("cua luoi|cua chong muoi", "cửa lưới chống muỗi"),
    "ELEM_WINDOW_GRILLE": ("song sat bao ve", "song sắt bảo vệ"),
    "ELEM_BATHTUB": ("bon tam|bathtub", "bồn tắm"),
}
IMAGE_SEARCH_TERMS = {code: title for code, (_, title) in {**IMAGE_CONTEXT, **IMAGE_SUBJECT}.items()}


def _normalize(value):
    text = unicodedata.normalize("NFD", value.lower().replace("đ", "d"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", " ", text)


def _image_evidence(row, name, evidence):
    path = PureWindowsPath(row.get("file_path") or name.name)
    for depth, folder in enumerate(path.parents[:3]):
        if not folder.name or re.match(r"^P\d{3,}\b", folder.name, re.I):
            break
        text = _normalize(folder.name)
        for code, (pattern, _) in IMAGE_CONTEXT.items():
            if re.search(r"\b(?:" + pattern + r")\b", text):
                evidence.setdefault(code, f"folder[{depth}]: {folder.name}")
    text = _normalize(name.stem)
    for code, (pattern, _) in {**IMAGE_CONTEXT, **IMAGE_SUBJECT}.items():
        if code != "REF_QUOTATION" and re.search(r"\b(?:" + pattern + r")\b", text):
            evidence[code] = f"file_name: {name.stem}"


def propose(row):
    status = row.get("status")
    if status in {"FAILED", "MISSING", "AMBIGUOUS", "HASH_MISMATCH", "ERROR"}:
        return {}, "SKIPPED", str(row.get("detail") or status)
    name = PureWindowsPath(row.get("file_name") or row["file_path"])
    ext = name.suffix.lower()
    chunks = row.get("chunks") or []
    evidence = {}
    if ext in IMAGE_EXTENSIONS:
        _image_evidence(row, name, evidence)
    if ext in {".dwg", ".dxf", ".dwf"}:
        evidence["DOC_DRAWING"] = ext
    if ext in {".zip", ".rar", ".7z"}:
        evidence["DATA_ARCHIVE"] = ext
    if ext in {".bak", ".ebk", ".$et"}:
        evidence["DATA_BACKUP"] = ext
    if ext in {".xlsx", ".xls", ".csv"} and chunks:
        evidence["DATA_TABLE"] = ext
    if ext == ".rvt" and "revit" in str(row.get("detail")).lower():
        evidence.update(APP_REVIT="Revit", DOC_BIM_MODEL=ext)
    detail = str(row.get("detail") or "").lower()
    if "etabs" in detail and "nghi vấn" not in detail and "ese database" not in detail:
        if ext in {".edb", ".e2k", ".$et", ".ebk"} and re.search(r"etabs\s+(?:version\s+)?\d", detail):
            evidence.update(APP_ETABS="ETABS version", DISC_STRUCTURE="ETABS")
            if ext == ".edb":
                evidence.update(DOC_ANALYSIS_MODEL=ext, DATA_PRIMARY=ext)
            elif ext == ".e2k":
                evidence["DATA_MODEL_EXPORT"] = ext
        elif "tệp phụ phân tích etabs" in detail and re.search(r"etabs\s+\d", detail):
            evidence.update(APP_ETABS="ETABS log", DATA_COMPANION=ext, DISC_STRUCTURE="ETABS")
    for item in row.get("derived_extraction") or []:
        meta = item.get("metadata") or {}
        if meta.get("proxy_classes") or meta.get("proxy_entity_count"):
            evidence["DATA_CAD_PROXY"] = "CAD metadata"
    for chunk in chunks:
        stage = (chunk.get("provenance") or {}).get("stage")
        if ext not in IMAGE_EXTENSIONS and stage == "ocr" and chunk.get("content"):
            evidence["DATA_OCR"] = "ocr"
        if stage == "cad_proxy_inventory":
            evidence["DATA_CAD_PROXY"] = stage
    if status == "UNSUPPORTED" and not evidence:
        return {}, "NEEDS_REVIEW", "Unsupported format"
    for field, value in (("file_name", name.stem), ("chunks", " ".join(
            c.get("content") or "" for c in chunks if (c.get("provenance") or {}).get("stage") != "cad_proxy_inventory"))):
        text = _normalize(value)
        for code, pattern in RULES.items():
            match = re.search(r"\b(?:" + pattern + r")\b", text)
            if match:
                evidence.setdefault(code, f"{field}: {match.group()}")
    if "DOC_QUOTATION" in evidence:
        evidence.pop("REF_QUOTATION", None)
    if not evidence:
        return {}, "NEEDS_REVIEW", "No matching rule"
    return evidence, "LABELED", ""


def label_record(row):
    try:
        evidence, status, reason = propose(row)
        existing = row.get("proposed_label_codes") or []
        if not isinstance(existing, list) or not all(isinstance(x, str) for x in existing):
            raise ValueError("Invalid proposed_label_codes")
        approved = set(row.get("label_codes") or [])
        new = sorted(set(evidence) - approved - set(existing))
        row["proposed_label_codes"] = list(dict.fromkeys(existing + new))
        if not new and (existing or approved) and status != "SKIPPED":
            status, reason = "EXISTING", "Existing labels retained"
    except Exception as error:
        status, reason, new, evidence = "ERROR", str(error), [], {}
    row["labeling"] = {"status": status, "reason": reason,
                       "evidence": {code: evidence[code] for code in new}}


def label_batch(directory, pause_file, process=label_record, *, on_saved=None, on_resume=None):
    filled = directory / "silver_filled.jsonl"
    partial = directory / "labels.partial.jsonl"
    original = directory / "labels.input.jsonl"
    if not original.exists():
        filled.rename(original)
    with original.open(encoding="utf-8-sig") as source, partial.open("a+b") as dest:
        dest.seek(0)
        completed = 0
        for saved in dest:
            if not saved.endswith(b"\n"):
                dest.truncate(dest.tell() - len(saved))
                break
            record = json.loads(saved)
            incoming = json.loads(next(source))
            if any(record.get(k) != incoming.get(k) for k in ("document_id", "version_id")):
                raise ValueError("Label checkpoint does not match batch")
            completed += 1
        if on_resume:
            on_resume(completed)
        for line in source:
            if pause_file.exists():
                return False
            row = json.loads(line)
            if process(row) is False:
                return False
            dest.write((json.dumps(normalize_record(row), ensure_ascii=False) + "\n").encode("utf-8"))
            dest.flush()
            if on_saved:
                on_saved()
    partial.replace(filled)
    return True


def write_report(output, jobs, completed, pending=None):
    counts, statuses = Counter(), Counter()
    report = output / "proposed_labels.csv"
    temporary = report.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["batch", "document_id", "version_id", "file_name", "file_path",
                         "extraction_status", "label_status", "proposed_label_codes", "reason", "evidence"])
        for batch, template, folder in jobs:
            key = batch["batch_id"]
            path = template
            if key in completed:
                path = folder / "silver_filled.jsonl"
            elif key == pending:
                path = folder / "labels.partial.jsonl"
            saved = 0
            with closing(batch_lines(path)) as rows:
                for line in rows:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if key not in completed and key != pending:
                        writer.writerow([key, row.get("document_id"), row.get("version_id"),
                                         row.get("file_name"), row.get("file_path"), "", "PENDING", "", "", ""])
                        continue
                    saved += 1
                    info = row["labeling"]
                    codes = row.get("proposed_label_codes") or []
                    if not isinstance(codes, list) or not all(isinstance(x, str) for x in codes):
                        codes = []
                    counts.update(codes)
                    statuses[info["status"]] += 1
                    fields = [key, row.get("document_id"), row.get("version_id"), row.get("file_name"),
                              row.get("file_path"), row.get("status"), info["status"], " | ".join(codes),
                              info["reason"], json.dumps(info["evidence"], ensure_ascii=False)]
                    writer.writerow("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
                                    for v in fields)
            if key == pending:
                with (folder / "labels.input.jsonl").open(encoding="utf-8-sig") as rows:
                    for index, line in enumerate(rows):
                        if index >= saved:
                            row = json.loads(line)
                            writer.writerow([key, row.get("document_id"), row.get("version_id"),
                                             row.get("file_name"), row.get("file_path"), row.get("status"),
                                             "PENDING", "", "", ""])
    temporary.replace(report)
    summary = {"files": statuses.total(), "pending": sum(b["record_count"] for b, _, _ in jobs) - statuses.total(),
               "unique_codes": len(counts), "assignments": counts.total(), "by_status": statuses, "by_code": counts}
    temporary = output / "proposed_labels_summary.tmp"
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temporary.replace(output / "proposed_labels_summary.json")
