"""Cross-region verification (AERO V3 — master prompt §9) — bằng chứng BỔ TRỢ.

Các vùng chữ lặp lại trong cùng tài liệu (nhãn lặp, tiêu đề cột, chú giải)
có thể xác nhận lẫn nhau ở cấp bằng chứng NGỮ CẢNH: vùng có text cùng skeleton
fold và kích thước tương đương nhận "support" cao hơn khi scoring.

BẤT BIẾN (master prompt §9 "Quy tắc an toàn"):
- KHÔNG sao chép kết quả từ vùng này sang vùng khác vì ảnh/text tương tự
  (D12.01, D12.02, D12.03 gần giống nhau nhưng nội dung KHÁC nhau).
- KHÔNG hợp nhất tọa độ các vùng độc lập.
- Text giống nhưng vị trí khác ⇒ giữ cả hai (không dedup toàn cục).
- Vùng có hình học tương đương nhưng text khác nhau chỉ tạo NOTE để review —
  không tự sửa vùng nào.
- Không pixel/SSIM ở V3: buffers không phải điều kiện vào của stage này;
  so sánh hình học dựa trên bbox + tỷ lệ chiều cao (tài liệu hóa limitation).
"""
from __future__ import annotations

from core.aero.recognizers.textutil import fold

CROSSREGION_VERSION = "aero-crossregion-v3"

HEIGHT_RATIO_MIN = 0.7    # cùng nhóm support khi tỷ lệ chiều cao ≥ ngưỡng
HEIGHT_RATIO_SIMILAR = 0.85  # "hình học tương đương" cho note mismatch


def _height(bbox):
    if not bbox or len(bbox) != 4:
        return None
    try:
        h = float(bbox[3]) - float(bbox[1])
    except (TypeError, ValueError):
        return None
    return h if h > 0 else None


def cross_region_support(region_texts: dict, region_bboxes: dict | None) -> dict:
    """region_texts: {key: text}; region_bboxes: {key: bbox|None}.

    Trả {key: {"support": float|None, "supporting": tuple, "notes": tuple}}.
    - support: tỷ lệ vùng khác CÙNG fold text và chiều cao tương đương trên
      số vùng cùng fold còn lại; None khi không có vùng nào cùng fold
      (không có bằng chứng ngữ cảnh — không bịa 1.0).
    - notes: "similar_geometry_different_text" khi có vùng cao tương đương
      (≥ HEIGHT_RATIO_SIMILAR) nhưng fold khác — tín hiệu review, không sửa.
    """
    region_bboxes = region_bboxes or {}
    infos = {}
    for key, text in region_texts.items():
        infos[key] = {"fold": fold(text or ""), "height": _height(region_bboxes.get(key))}
    by_fold = {}
    for key, info in infos.items():
        if info["fold"]:
            by_fold.setdefault(info["fold"], []).append(key)
    result = {}
    for key, info in infos.items():
        same_fold = [k for k in by_fold.get(info["fold"], ()) if k != key]
        supporting = []
        for other in same_fold:
            h1, h2 = info["height"], infos[other]["height"]
            if h1 and h2 and min(h1, h2) / max(h1, h2) >= HEIGHT_RATIO_MIN:
                supporting.append(other)
        support = None
        if same_fold:
            support = min(1.0, len(supporting) / len(same_fold))
        notes = []
        for other_key, other in infos.items():
            if other_key == key or not other["fold"] or other["fold"] == info["fold"]:
                continue
            h1, h2 = info["height"], other["height"]
            if h1 and h2 and min(h1, h2) / max(h1, h2) >= HEIGHT_RATIO_SIMILAR:
                notes.append("similar_geometry_different_text")
                break
        result[key] = {"support": support, "supporting": tuple(sorted(supporting)),
                       "notes": tuple(notes)}
    return result