"""Phát hiện ngôn ngữ của MỘT chuỗi text — thuần text, không model.

Port trung thực của `core/ocr/hybrid_review.py:_language` (legacy) sang core/aero
để language routing của Phase 10+ không import legacy (isolation C29). Thứ tự
quyết định giống hệt legacy:

1. có combining mark sau NFD, hoặc 'đ' ⇒ "vie";
2. có phrase tiếng Việt không dấu trong `_VIETNAMESE` ⇒ "vie";
3. ≥ 2 từ tiếng Anh trong `_ENGLISH` ⇒ "eng";
4. còn lại ⇒ None (không đoán bừa).

Hàm ý đã biết (ghi là limitation): text tiếng Việt KHÔNG dấu (vd engine rec trả
'Ca s lui chng mui') chỉ khớp nếu trùng phrase trong `_VIETNAMESE` — vì vậy
language routing của rec_stage probe bằng text CÓ dấu (VietOCR) trước khi quyết.
"""
from __future__ import annotations

import re
import unicodedata

_ENGLISH = set("ground floor plan elevation section detail general notes "
               "ceiling roof schedule drawing".split())
_VIETNAMESE = {"mat bang", "mat dung", "mat cat", "ket cau", "chi tiet",
               "tang", "chieu cao"}


def plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(c for c in text if not unicodedata.combining(c))


def detect_language(text: str) -> str | None:
    """\"vie\" | \"eng\" | None — None = không đủ bằng chứng, KHÔNG gán mặc định."""
    if not text:
        return None
    if any(unicodedata.combining(c)
           for c in unicodedata.normalize("NFD", text)) or "đ" in text.casefold():
        return "vie"
    words = set(re.findall(r"[a-z]+", plain(text)))
    joined = " ".join(re.findall(r"[a-z]+", plain(text)))
    if any(re.search(r"\b" + phrase + r"\b", joined) for phrase in _VIETNAMESE):
        return "vie"
    if len(words & _ENGLISH) >= 2:
        return "eng"
    return None