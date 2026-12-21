"""Phân xử vùng TEXT tiếng Việt/tiếng Anh (AERO V3 — master prompt §8.2).

Áp cho: MẶT BẰNG TẦNG 14, MẶT CẮT A-A, PHÒNG NGỦ, nhãn tiếng Anh.

Bất biến:
- Word alignment + diacritic alignment: khác biệt CHỈ ở dấu của cùng từ gốc
  (vd TĂNG ↔ TẦNG) là xung đột dấu — giải được bằng ≥ min_distinct_engines
  engine độc lập cùng đọc một phía, hoặc verified re-read.
- Khác từ / thiếu từ / thừa từ ⇒ structural: chỉ verified re-read giải được,
  nếu không → conflict (không suy diễn từ đúng).
- KHÔNG validate âm tiết bằng từ điển; KHÔNG loại tên riêng, tiếng nước
  ngoài, chữ viết tắt chỉ vì "không hợp cấu trúc âm tiết tiếng Việt".
- Unicode NFC: text giữ NGUYÊN VĂN của engine; so sánh dùng fold (alignment).
"""
from __future__ import annotations

from core.aero.decision.alignment import (
    DIFF_IDENTICAL,
    DIFF_STRUCTURAL,
    word_diff,
)

TEXT_VERSION = "aero-text-v3"


def _supported(g, min_distinct_engines: int) -> bool:
    return g.verified or len(g.engines) >= min_distinct_engines


def eligible_groups(groups, rep, *, min_distinct_engines: int = 2):
    """Phân xử xung đột text trong MỘT region. Trả
    (eligible: list[int], outcome: resolve|conflict|unresolved, reason, notes).

    Khác từ/co từ (structural) ⇒ chỉ verified re-read giải được; khác dấu trên
    cùng từ gốc ⇒ cần engine agreement độc lập hoặc verified.
    """
    notes = []
    structural = False
    diacritic_diff = False
    eligible = []
    for g in groups:
        if g.index == rep.index:
            continue
        d = word_diff(rep.text, g.text)
        if d["structural"]:
            structural = True
            words = [(w["before"], w["after"]) for w in d["words"]]
            notes.append(f"group {g.index} khac tu voi dai dien '{rep.text}' <-> "
                         f"'{g.text}' (words={words[:6]})")
            continue
        if d["kind"] != DIFF_IDENTICAL:
            diacritic_diff = True
            words = [(w["before"], w["after"]) for w in d["words"]]
            notes.append(f"group {g.index} khac dau o cung tu goc: {words[:6]}")
        if _supported(g, min_distinct_engines):
            eligible.append(g.index)
    if structural:
        verified_idx = [g.index for g in groups if g.verified]
        if not verified_idx:
            return [], "conflict", "text_word_conflict", notes
        notes.append("khac tu/co tu lech — chi giai quyet duoc bang evidence "
                     "anh (verified re-read)")
        return sorted(set(verified_idx)), "resolve", \
            "text_structure_resolved_by_reread", notes
    if _supported(rep, min_distinct_engines):
        eligible.append(rep.index)
    eligible = sorted(set(eligible))
    if not eligible:
        return [], "unresolved", "text_insufficient_engine_agreement", notes
    if diacritic_diff:
        return eligible, "resolve", "text_diacritic_engine_agreement", notes
    return eligible, "resolve", "text_agreement", notes

def independent_consensus(groups, minimum):
    """Only select an existing reading. Exclude engines voting on both sides.
    Allow a stray leading border mark on multiword labels, never on codes.
    """
    votes = {}
    for group in groups:
        label = group.text
        if len(label.split()) >= 2 and label.startswith(("'", "|", "-")):
            label = label[1:]
        if not label or not all(ch.isalpha() or ch.isspace() for ch in label):
            return None
        votes.setdefault(label, set()).update(group.engines)
    winners = []
    for group in groups:
        if group.text not in votes:
            continue
        rivals = {engine for label, engines in votes.items() if label != group.text
                  for engine in engines}
        if len(votes[group.text] - rivals) >= max(2, minimum):
            winners.append(group)
    return winners[0] if len(winners) == 1 else None


def search_label_consensus(groups, minimum):
    """Match whole words by position, selecting only a complete OCR candidate."""
    readings = []
    for group in groups:
        label = group.text.strip("'|-. ")
        words = label.split()
        if len(words) < 2 or not all(word.isalpha() for word in words):
            return None
        if readings and len(words) != len(readings[0][1]):
            return None
        readings.append((group, words))

    # An engine has one vote per position. Abstain on inconsistent crops.
    winners = []
    for group, words in readings:
        if not group.engines or group.text != " ".join(words):
            continue
        for i, word in enumerate(words):
            agree, dissent = set(), set()
            for candidate, tokens in readings:
                (agree if tokens[i] == word else dissent).update(candidate.engines)
            if len(agree - dissent) < max(2, minimum):
                break
        else:
            winners.append(group)
    return winners[0] if len(winners) == 1 else None
