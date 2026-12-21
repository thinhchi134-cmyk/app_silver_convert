"""Phân xử vùng MÃ KỸ THUẬT (AERO V3 — master prompt §8.3).

Áp cho: D12.01-300x600, D12.N3-300×700, S5-01, TL 1/25, +48.700 SSL,
Ø16a200.

Bất biến:
- Giá trị protected (dimension/unit/formula/identifier/symbol/digits — dùng
  lại `verify_gates.protected_spans`, KHÔNG dùng từ điển ngoài repository)
  được so sánh giữa các nhóm: MỌI khác biệt giá trị protected ⇒ structural
  conflict, chỉ verified re-read giải được. Không tự đổi `0` thành `D` (hoặc
  ngược lại) nếu hình ảnh không hỗ trợ.
- Protected giống nhau, khác biệt chỉ ở ký tự mơ hồ ⇒ bằng chứng mạnh hơn
  numeric/text: ≥ min_distinct_engines engine độc lập VÀ ổn định qua ≥2
  variant preprocessing (technical_require_stability) hoặc verified.
- Mã cùng cấu trúc trong tài liệu (D12.01/D12.02/D12.03) chỉ là bằng chứng
  phụ tại cross-region — không bao giờ là căn cứ tự đồng nhất nội dung.
"""
from __future__ import annotations

from core.aero.decision.alignment import (
    DIFF_CONFUSABLE,
    DIFF_STRUCTURAL,
    char_diff,
)
from core.aero.quality.verify_gates import protected_spans

TECHNICAL_VERSION = "aero-technical-v3"


def protected_signature(text: str) -> tuple:
    """Chữ ký giá trị protected (kind, value) đã sắp xếp — so sánh giữa nhóm."""
    return tuple(sorted((s["kind"], s["value"])
                        for s in protected_spans(text)))


def _supported(g, min_distinct_engines: int, require_stability: bool) -> bool:
    if g.verified:
        return True
    if len(g.engines) < min_distinct_engines:
        return False
    return (len(g.variant_refs) >= 2) or not require_stability


def eligible_groups(groups, rep, *, min_distinct_engines: int = 2,
                    technical_require_stability: bool = True):
    """Phân xử xung đột mã kỹ thuật trong MỘT region. Trả
    (eligible: list[int], outcome: resolve|conflict|unresolved, reason, notes).
    """
    notes = []
    structural = False
    confusable_diff = False
    eligible = []
    for g in groups:
        if g.index == rep.index:
            continue
        sig_g = protected_signature(g.text)
        sig_rep = protected_signature(rep.text)
        if sig_g != sig_rep:
            structural = True
            missing = sorted(set(sig_rep) - set(sig_g))
            extra = sorted(set(sig_g) - set(sig_rep))
            notes.append(f"group {g.index} khac gia tri protected voi dai dien "
                         f"'{rep.text}' <-> '{g.text}' (mat={missing}, them={extra})")
            continue
        d = char_diff(rep.text, g.text)
        if d["kind"] == DIFF_STRUCTURAL:
            structural = True
            notes.append(f"group {g.index} khac cau truc ngoai protected: "
                         f"'{rep.text}' <-> '{g.text}'")
            continue
        if d["kind"] == DIFF_CONFUSABLE:
            confusable_diff = True
        if _supported(g, min_distinct_engines, technical_require_stability):
            eligible.append(g.index)
    if structural:
        verified_idx = [g.index for g in groups if g.verified]
        if not verified_idx:
            return [], "conflict", "protected_token_conflict", notes
        notes.append("khac protected value — chi giai quyet duoc bang evidence "
                     "anh (verified re-read); khong tu sua ma")
        return sorted(set(verified_idx)), "resolve", \
            "technical_structure_resolved_by_reread", notes
    if _supported(rep, min_distinct_engines, technical_require_stability):
        eligible.append(rep.index)
    eligible = sorted(set(eligible))
    if not eligible:
        return [], "unresolved", "technical_insufficient_engine_agreement", notes
    if confusable_diff:
        return eligible, "resolve", "technical_ambiguous_code_agreement", notes
    return eligible, "resolve", "technical_agreement", notes