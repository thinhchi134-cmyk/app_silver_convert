"""Phân xử vùng SỐ (AERO V3 — master prompt §8.1: Numeric Decision).

Áp cho: 8100, 6300, 5400, +48.700, 1/100.

Bất biến:
- KHÔNG tự động thay thế cặp ký tự dễ nhầm (0↔O, 1↔I, 2↔Z, 5↔S, 6↔8, 8↔B,
  9↔8) bằng bảng mapping cố định — "B100" có thể là mã cấu kiện hợp lệ.
  Khác biệt confusable chỉ được giải khi CÓ bằng chứng: ≥ min_distinct_engines
  engine độc lập cùng đọc một phía, hoặc verified re-read (ảnh gốc).
- Khác biệt cấu trúc (độ chữ số, dấu âm/dương, dấu thập phân, fraction, độ
  dài) ⇒ không đoán; chỉ verified re-read giải được, nếu không → conflict.
- Chỉ LỰA chọn ứng viên có sẵn; không sinh ký tự/số mới.
"""
from __future__ import annotations

import re

from core.aero.decision.alignment import (
    DIFF_CONFUSABLE,
    DIFF_STRUCTURAL,
    char_diff,
)

NUMERIC_VERSION = "aero-numeric-v3"

_NUMERIC_RE = re.compile(
    r"[+-]?\d{1,7}(?:[.,]\d{1,4})?(?:/\d{1,7}(?:[.,]\d{1,4})?)?[a-z%°]{0,3}",
    re.IGNORECASE)


def numeric_like(text: str) -> bool:
    """Số ± dấu/phân số/dấu thập phân/ký tự đơn vị ngắn: '8100', '+48.700',
    '1/100', '3.5', '5400mm'."""
    stripped = text.strip().replace(" ", "")
    if not stripped:
        return False
    return bool(_NUMERIC_RE.fullmatch(stripped))


def _supported(g, min_distinct_engines: int) -> bool:
    return g.verified or len(g.engines) >= min_distinct_engines


def eligible_groups(groups, rep, *, min_distinct_engines: int = 2):
    """Phân xử xung đột số trong MỘT region.

    groups: sequence GroupInfo (index, text, engines, verified, ...);
    rep: nhóm đại diện (support nhiều nhất). Trả
    (eligible: list[int], outcome: resolve|conflict|unresolved, reason, notes).

    Quy tắc (master prompt §8.1):
    - Khác biệt CẤU TRÚC với nhóm đại diện (độ dài, dấu, fraction) ⇒ engine
      agreement KHÔNG giải được — chỉ verified re-read; không có ⇒ conflict.
    - Khác biệt confusable/dấu ⇒ cần ≥ min_distinct_engines engine độc lập
      cùng đọc một phía (hoặc verified).
    """
    notes = []
    structural = False
    confusable_diff = False
    eligible = []
    for g in groups:
        if g.index == rep.index:
            continue
        d = char_diff(rep.text, g.text)
        if d["kind"] == DIFF_STRUCTURAL:
            structural = True
            notes.append(
                f"group {g.index} khac cau truc voi dai dien '{rep.text}' <-> "
                f"'{g.text}' (positions={d['positions'][:6]})")
            continue
        if d["kind"] == DIFF_CONFUSABLE:
            confusable_diff = True
        if _supported(g, min_distinct_engines):
            eligible.append(g.index)
    if structural:
        verified_idx = [g.index for g in groups if g.verified]
        if not verified_idx:
            return [], "conflict", "numeric_structure_conflict", notes
        notes.append("khac biet cau truc (do dai/dau/fraction) — chi giai quyet "
                     "duoc bang evidence anh (verified re-read)")
        return sorted(set(verified_idx)), "resolve", \
            "numeric_structure_resolved_by_reread", notes
    if _supported(rep, min_distinct_engines):
        eligible.append(rep.index)
    eligible = sorted(set(eligible))
    if not eligible:
        return [], "unresolved", "numeric_insufficient_engine_agreement", notes
    if confusable_diff:
        return eligible, "resolve", "numeric_confusable_engine_agreement", notes
    return eligible, "resolve", "numeric_agreement", notes