"""Text utilities V2 — Phase 07 (spec MASTER_SPEC Phase 07 §5, AUDIT §5/D1).

NGUYÊN TẮC:
- V2 dùng MỘT fold duy nhất (`fold`), port từ `correction_rules._base`
  (NFD + Đ→D, giữ ký tự đầu của phân rã) có test đối chiếu nhất quán với
  `correction_rules.distance` trên mẫu ngẫu nhiên — KHÔNG import lan man sang
  legacy (isolation: core/aero không import core.processing).
- `folded_distance` replays đúng ngữ nghĩa cost của legacy: 0 nếu ký tự giống
  nhau, 0.25 nếu cùng skeleton (fold bằng), 1 nếu khác — dùng CHO AGREEMENT /
  RANKING, không dùng để sửa text (Phase 08).
- CER/WER chỉ tính khi ground truth ĐÃ VERIFIED (caller truyền verified=True
  sau khi người gán nhãn theo ANNOTATION_FORMAT); reference rỗng ⇒ không xác
  định được ⇒ None + reason, không bịa số.
- Text thô do engine trả về được giữ NGUYÊN VĂN ở mọi nơi khác (stage);
  fold/chỉ dùng so sánh, không ghi đè.
"""
from __future__ import annotations

import unicodedata

TEXTUTIL_VERSION = "aero-textutil-07"


def _fold_char(c: str) -> str:
    # Gương correction_rules._base (core/processing/correction_rules.py:35-37):
    # NFD sau thay Đ→D, giữ ký tự đầu (base letter). 'đ' không có phân rã
    # chuẩn nên giữ nguyên — hành vi legacy, port trung thực.
    return unicodedata.normalize("NFD", c.replace("Đ", "D"))[0]


def fold(text: str) -> str:
    """Skeleton bỏ dấu của một chuỗi (deterministic, không phụ thuộc locale)."""
    return "".join(_fold_char(c) for c in text)


def folded_distance(a: str, b: str) -> float:
    """Edit distance ngữ nghĩa LEGACY (correction_rules.distance): cost 0 nếu
    ký tự giống nhau, 0.25 nếu cùng skeleton (fold bằng), 1 nếu khác.

    Lưu ý: hai chuỗi cùng skeleton KHÁC dấu thanh sẽ có distance ≠ 0 (0.25/ký
    tự khác dấu) — hàm này giữ đúng semantics legacy để đối chiếu port (D1).
    Agreement Phase 07 dùng `skeleton_distance` (về 0 khi cùng skeleton).
    """
    if a == b:
        return 0.0
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        fx = _fold_char(x)
        row = [i]
        for j, y in enumerate(b, 1):
            if x == y:
                cost = 0.0
            elif fx == _fold_char(y):
                cost = 0.25
            else:
                cost = 1.0
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + cost))
        previous = row
    return previous[-1]


def skeleton_distance(a: str, b: str) -> int:
    """Edit distance unit-cost TRÊN chuỗi đã fold — metric agreement Phase 07.

    Cùng skeleton (khác dấu thanh/case-fold KHÔNG áp dụng — fold giữ case) ⇒
    distance 0, đúng nghĩa "alignment gần 0" của spec Phase 07 §5.
    """
    return edit_distance(fold(a), fold(b))


def edit_distance(a, b) -> float | int:
    """Levenshtein unit-cost (số nguyên khi input str) — nền cho CER/WER."""
    if a == b:
        return 0
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def cer(hypothesis: str, reference: str) -> dict:
    """Character error rate = Levenshtein(hyp, ref) / len(ref).

    Không chuẩn hóa thêm (raw text so raw text) — ghi trong limitations;
    reference rỗng ⇒ CER không xác định ⇒ None + reason.
    """
    if not reference:
        return {"value": None, "reason": "empty_reference", "n_ref_chars": 0}
    return {"value": edit_distance(hypothesis, reference) / len(reference),
            "reason": None, "n_ref_chars": len(reference)}


def wer(hypothesis: str, reference: str) -> dict:
    """Word error rate = Levenshtein(tokens) / số từ reference. Tách theo whitespace."""
    ref_words = reference.split()
    if not ref_words:
        return {"value": None, "reason": "empty_reference", "n_ref_words": 0}
    hyp_words = hypothesis.split()
    return {"value": edit_distance(hyp_words, ref_words) / len(ref_words),
            "reason": None, "n_ref_words": len(ref_words)}


def gt_metrics(hypothesis: str, reference: str | None, verified: bool) -> dict:
    """CER/WER CHỈ khi ground truth đã verified; ngược lại None + reason tường minh.

    `verified` là tuyên bố của caller (nhãn người, ANNOTATION_FORMAT §5) — hàm
    này không tự kiểm chứng được; không có verified ⇒ không tính, không bịa.
    """
    if reference is None:
        return {"cer": None, "wer": None, "reason": "missing_ground_truth",
                "version": TEXTUTIL_VERSION}
    if not verified:
        return {"cer": None, "wer": None, "reason": "unverified_ground_truth",
                "version": TEXTUTIL_VERSION}
    c, w = cer(hypothesis, reference), wer(hypothesis, reference)
    return {"cer": c["value"], "wer": w["value"], "reason": c["reason"] or w["reason"],
            "n_ref_chars": c["n_ref_chars"], "n_ref_words": w["n_ref_words"],
            "version": TEXTUTIL_VERSION}