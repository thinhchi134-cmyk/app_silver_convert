"""Canonical Unicode for Silver text fields. Keep identifiers and file paths exact."""
from unicodedata import normalize
from unicodedata import combining


def nfc(value):
    return normalize("NFC", value) if isinstance(value, str) else value


def without_accents(value):
    decomposed = normalize("NFD", value).replace("đ", "d").replace("Đ", "D")
    return "".join(char for char in decomposed if not combining(char))


def normalize_record(row):
    for chunk in row.get("chunks") or ():
        for field in ("content", "section_title"):
            if field in chunk:
                chunk[field] = nfc(chunk[field])
        if "content_no_marks" in chunk and isinstance(chunk.get("content"), str):
            chunk["content_no_marks"] = without_accents(chunk["content"])
    if "summary" in row:
        row["summary"] = nfc(row["summary"])
    if isinstance(row.get("keywords"), list):
        row["keywords"] = [nfc(word) for word in row["keywords"]]
    if isinstance(row.get("member_summaries"), dict):
        row["member_summaries"] = {key: nfc(value) for key, value in row["member_summaries"].items()}
    return row
