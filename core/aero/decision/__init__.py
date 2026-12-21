"""AERO V3 — Final Decision Engine (master prompt §8).

Phân xử các ứng viên OCR của cùng một vùng chữ thành MỘT kết quả duy nhất
có bằng chứng, hoặc ghi nhận tường minh là conflict/unresolved để review.

Bất biến của package (master prompt §10/§16):
- KHÔNG chọn "confidence lớn nhất"; KHÔNG majority voting thuần; KHÔNG tự
  sửa/bịa text — chỉ LỰA chọn trong các ứng viên đã có từ Phase 07/09.
- Cặp ký tự dễ nhầm (0↔O, 1↔I, ...) chỉ là TÍN HIỆU bằng chứng, không phải
  bảng mapping tự thay thế.
- KHÔNG phụ thuộc từ điển cố định; protection token chỉ để CHẶN tự động sửa.
- confidence_calibrated luôn None (A3) — term calibration bị loại khỏi scoring,
  trọng số là khởi tạo thử nghiệm, không phải xác suất đã hiệu chuẩn.
- Mọi kết quả chưa đủ bằng chứng → `unresolved` (không xóa, không suy diễn).
"""
from core.aero.decision.engine import (
    DECISION_VERSION,
    DecisionOptions,
    DecisionResult,
    RegionDecision,
    decide_regions,
)

__all__ = [
    "DECISION_VERSION",
    "DecisionOptions",
    "DecisionResult",
    "RegionDecision",
    "decide_regions",
]