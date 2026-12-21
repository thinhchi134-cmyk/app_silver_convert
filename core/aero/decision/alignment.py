"""Alignment ký tự/từ cho phân xử xung đột (AERO V3 — master prompt §8.1/§8.2).

NGUYÊN TẮC:
- Alignment CHỈ định vị khác biệt giữa các ứng viên (ký tự/từ/dấu nào lệch ở
  vị trí nào) — không sinh text mới, không thay thế ký tự theo bảng cố định.
- Lớp ký tự dễ nhầm (0↔O, 1↔I/l, 2↔Z, 5↔S, 6↔8, 8↔B, 9↔8 — đúng danh sách
  master prompt §8.1) là TÍN HIỆU BẰNG CHỨNG cho arbitration: khác biệt tại
  các vị trí này nghĩa là engine CÓ THỂ đọc nhầm — không phải giấy phép tự
  sửa (vd "B100" có thể là mã cấu kiện hợp lệ).
- Deterministic: DP unit-cost với tie-break cố định, không RNG/thời gian.
"""
from __future__ import annotations

import unicodedata

from core.aero.recognizers.textutil import fold

ALIGNMENT_VERSION = "aero-alignment-v3"

# Lớp ký tự dễ nhầm OCR — CHỈ dùng làm tín hiệu bằng chứng (master prompt §8.1).
CONFUSABLE_CLASSES = (
    frozenset("0OD"),
    frozenset("1Il"),
    frozenset("2Z"),
    frozenset("5S"),
    frozenset("68"),
    frozenset("89"),
    frozenset("8B"),
)

DIFF_IDENTICAL = "identical"
DIFF_DIACRITICS = "diacritics_only"
DIFF_CONFUSABLE = "confusable_chars"
DIFF_STRUCTURAL = "structural"

# Dấu tiếng Việt (NFC, kể cả đ) — nhận diện có dấu, KHÔNG validate âm tiết
# bằng từ điển (master prompt §8.2: không bắt buộc từ có trong từ điển).
_VI_CHARS = frozenset(
    "àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ")


def confusable(a: str, b: str) -> bool:
    """Hai ký tự có cùng lớp dễ nhầm OCR không (bằng chứng, không thay thế)."""
    if a == b or len(a) != 1 or len(b) != 1:
        return False
    return any(a in cls and b in cls for cls in CONFUSABLE_CLASSES)


def has_vietnamese_marks(text: str) -> bool:
    """Có dấu tiếng Việt (NFC Việt hoặc combining mark trong NFD)."""
    if any(c in _VI_CHARS for c in text.casefold()):
        return True
    return any(unicodedata.combining(c)
               for c in unicodedata.normalize("NFD", text))


def align_sequences(a: list, b: list) -> list:
    """DP unit-cost + backtrace. Trả list op ("eq"/"sub", i, j),
    ("del", i, None), ("ins", None, j); ưu tiên eq rồi sub rồi del rồi ins."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                row[j] = prev[j - 1]
            else:
                row[j] = 1 + min(prev[j - 1], prev[j], row[j - 1])
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] \
                and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("eq", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def align_chars(a: str, b: str) -> list:
    return align_sequences(list(a), list(b))


def align_words(a: str, b: str) -> list:
    return align_sequences(a.split(), b.split())


def char_diff(a: str, b: str) -> dict:
    """Khác biệt cấp ký tự: {"kind", "positions": [(i, ca, cb)], "lengths"}.

    kind: identical | diacritics_only (cùng skeleton fold) |
    confusable_chars (mọi vị trí lệch đều cùng lớp dễ nhầm) |
    structural (khác độ dài có chèn/xóa, hoặc lệch ngoài lớp dễ nhầm).
    """
    if a == b:
        return {"kind": DIFF_IDENTICAL, "positions": [],
                "lengths": (len(a), len(b))}
    ops = align_chars(a, b)
    positions = [(i, a[i], b[j]) for kind, i, j in ops if kind == "sub"]
    if any(kind in ("del", "ins") for kind, _, _ in ops):
        kind = DIFF_STRUCTURAL
    elif fold(a) == fold(b):
        kind = DIFF_DIACRITICS
    elif positions and all(confusable(x, y) for _, x, y in positions):
        kind = DIFF_CONFUSABLE
    else:
        kind = DIFF_STRUCTURAL
    return {"kind": kind, "positions": positions, "lengths": (len(a), len(b))}


def word_diff(a: str, b: str) -> dict:
    """Khác biệt cấp từ: từng cặp từ bị thay phân loại bằng char_diff;
    chèn/xóa từ ⇒ structural. Trả {"kind", "words", "structural"}."""
    if a == b:
        return {"kind": DIFF_IDENTICAL, "words": [], "structural": False}
    wa, wb = a.split(), b.split()
    words = []
    structural = False
    for kind, i, j in align_words(a, b):
        if kind == "eq":
            continue
        if kind == "sub":
            d = char_diff(wa[i], wb[j])
            words.append({"before": wa[i], "after": wb[j], "kind": d["kind"],
                          "positions": d["positions"]})
            if d["kind"] == DIFF_STRUCTURAL:
                structural = True
        else:
            structural = True
    if structural:
        kind = DIFF_STRUCTURAL
    elif any(w["kind"] == DIFF_CONFUSABLE for w in words):
        kind = DIFF_CONFUSABLE
    elif words:
        kind = DIFF_DIACRITICS
    else:
        kind = DIFF_IDENTICAL
    return {"kind": kind, "words": words, "structural": structural}