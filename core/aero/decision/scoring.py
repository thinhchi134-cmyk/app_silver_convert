"""Chấm điểm bằng chứng tổng hợp cho phân xử (AERO V3 — master prompt §10).

final_score = trung bình có trọng số các TERM BẰNG CHỨNG có thật. Term không
xác định (None) bị LOẠI và trọng số được CHUẨN HÓA lại — không bịa giá trị,
không coi confidence thiếu là 1.0, không cộng phiếu độc lập cho nhiều biến
thể cùng engine (engine.py chịu trách nhiệm tính term đúng semantics).

Trọng số mặc định = công thức khởi tạo của master prompt §10. Đây KHÔNG phải
xác suất đã hiệu chuẩn: calibration bị chặn bởi A3 (chưa có GT), nên term
`calibrated_confidence` luôn None ở V3 và bị loại khỏi mẫu số.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SCORING_VERSION = "aero-scoring-v3"

# Tên term đúng thứ tự master prompt §10.
TERM_NAMES = (
    "visual_evidence",
    "independent_engine_agreement",
    "preprocessing_stability",
    "character_alignment",
    "geometry_quality",
    "calibrated_confidence",
    "contextual_consistency",
)


@dataclass(frozen=True)
class DecisionWeights:
    """Trọng số khởi tạo (master prompt §10) — thử nghiệm, chưa calibration."""

    visual_evidence: float = 0.25
    independent_engine_agreement: float = 0.25
    preprocessing_stability: float = 0.15
    character_alignment: float = 0.10
    geometry_quality: float = 0.10
    calibrated_confidence: float = 0.10
    contextual_consistency: float = 0.05

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in TERM_NAMES}


def final_score(terms: dict, weights: DecisionWeights | None = None):
    """Trả (score|None, used: dict, missing: list).

    - Term None/NaN/không phải số trong [0,1] ⇒ missing (loại, không bịa).
    - score = Σ wᵢ·tᵢ / Σ wᵢ chỉ trên term available.
    - Không có term nào ⇒ (None, {}, mọi term).
    """
    weights = weights or DecisionWeights()
    weight_map = weights.as_dict()
    used: dict = {}
    missing = []
    for name in TERM_NAMES:
        value = terms.get(name)
        if value is None:
            missing.append(name)
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            missing.append(name)
            continue
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            missing.append(name)
            continue
        used[name] = value
    total = sum(weight_map[name] for name in used)
    if not used or total <= 0:
        return None, {}, missing
    score = sum(weight_map[name] * used[name] for name in used) / total
    return score, used, missing