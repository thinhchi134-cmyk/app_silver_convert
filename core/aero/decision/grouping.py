"""Gom region thành vùng chữ thực tế TRƯỚC khi phân xử (R1, master prompt V3.1).

Detection trên cùng một vùng chữ có thể sinh ra NHIỀU region_id chồng lấn
detection tile-overlap. Nếu phân xử từng region độc lập, một vùng chữ vật lý
có thể cho nhiều row trùng/không nhất quán (kể cả đọc mâu thuẫn 6300/8300).

Quy tắc gộp (chỉ gộp khi CẢ HAI điều kiện):
1. bbox chồng lấn đáng kể: intersection / min(area) >= OVERLAP_MIN;
2. text cùng vùng: fold-equal (bỏ dấu/khoảng trắng) HOẶC skeleton_distance
   <= SKELETON_MAX.

Bất biến:
- Chữ giống nhau ở vị trí KHÁC nhau (không chồng lấn) ⇒ KHÔNG gộp — giữ cả
  hai (yêu cầu "không gộp text giống nhau ở các vị trí khác").
- Chồng lấn nhưng text không liên quan (khác skeleton, khác fold) ⇒ KHÔNG
  gộp + ghi note review (có thể là hai vùng chữ thật sát nhau).
- Union-Find theo cặp trực tiếp; primary = region key nhỏ nhất (deterministic).
- Không sửa text, không bịa dữ liệu — chỉ ánh xạ region → cluster.
"""
from __future__ import annotations

from core.aero.recognizers.textutil import fold, skeleton_distance

GROUPING_VERSION = "aero-grouping-v3.1"

# Ngưỡng gộp — khởi tạo thử nghiệm, KHÔNG phải xác suất đã hiệu chuẩn (A3).
OVERLAP_MIN = 0.6          # intersection / min(area) tối thiểu
SKELETON_MAX = 2           # skeleton_distance tối đa vẫn coi là cùng text


def _area(b) -> float:
    try:
        w = float(b[2]) - float(b[0])
        h = float(b[3]) - float(b[1])
    except (TypeError, ValueError, IndexError):
        return 0.0
    return w * h if w > 0 and h > 0 else 0.0


def _overlap(a, b) -> float:
    """intersection(a, b) / min(area(a), area(b)) — 0.0 nếu bbox không hợp lệ
    hoặc không chồng lấn."""
    try:
        ax0, ay0, ax1, ay1 = (float(v) for v in a)
        bx0, by0, bx1, by1 = (float(v) for v in b)
    except (TypeError, ValueError):
        return 0.0
    dx = min(ax1, bx1) - max(ax0, bx0)
    dy = min(ay1, by1) - max(ay0, by0)
    if dx <= 0 or dy <= 0:
        return 0.0
    m = min(_area(a), _area(b))
    if m <= 0:
        return 0.0
    return (dx * dy) / m


def same_text_region(a: str, b: str) -> bool:
    """Hai text coi là cùng một vùng chữ: fold-equal hoặc skeleton gần nhau.
    Text rỗng không bao giờ tự gộp (tránh gộp hộ region chưa đọc được)."""
    if not a.strip() or not b.strip():
        return False
    if fold(a) and fold(a) == fold(b):
        return True
    return skeleton_distance(a, b) <= SKELETON_MAX


def cluster_regions(bboxes: dict, rep_texts: dict) -> tuple:
    """Gom region theo bbox + text đại diện.

    bboxes:    {region: bbox (x0, y0, x1, y1) | None}
    rep_texts: {region: text đại diện của region (most-common literal)}
    Trả (member_to_primary, notes):
      member_to_primary: {region: primary} — region không gộp ⇒ self;
      notes: list[dict] — cặp đã gộp / cặp chồng lấn nhưng giữ nguyên (review).
    """
    regions = sorted(bboxes)
    parent = {r: r for r in regions}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    notes = []
    for i, a in enumerate(regions):
        ba = bboxes.get(a)
        if not ba:
            continue
        for b in regions[i + 1:]:
            bb = bboxes.get(b)
            if not bb:
                continue
            ov = _overlap(ba, bb)
            if ov < OVERLAP_MIN:
                continue
            if same_text_region(rep_texts.get(a) or "", rep_texts.get(b) or ""):
                ra, rb = find(a), find(b)
                if ra != rb:
                    # primary = region key nhỏ nhất (deterministic, ổn định
                    # theo thứ tự alphabet — không phụ thuộc phát hiện).
                    parent[max(ra, rb)] = min(ra, rb)
                    notes.append({"kind": "merged", "regions": [a, b],
                                  "overlap": round(ov, 3)})
            else:
                notes.append({"kind": "overlapping_different_text",
                              "regions": [a, b], "overlap": round(ov, 3),
                              "note": "bbox chồng lấn nhưng text không liên "
                                      "quan — giữ hai region, cần review"})
    member_to_primary = {r: find(r) for r in regions}
    return member_to_primary, notes