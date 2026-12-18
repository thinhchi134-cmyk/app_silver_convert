"""Layout stage — Phase 10: grouping hình học + reading order (tối thiểu,
UNCALIBRATED).

Module THUẦN geometry (không engine, không LLM, deterministic: cùng input ⇒
cùng output). Layout KHÔNG phải quyền quyết định cuối — controller (Phase 10,
ARCHITECTURE §3) là module duy nhất ghi final rows; module này chỉ trả thứ tự
+ cờ bất định (uncertainty).

Reading order (spec Phase 10 §5):
- Fallback = semantics legacy: sort toàn cục (y, x) với gộp dòng cùng
  baseline (giữ hành vi `pdf_reader.py:84-87`; adjacent same-baseline reorder
  chi tiết của `word_review.py:117-120` KHÔNG port — phạm vi tối thiểu).
- V2: tách cột bằng clustering khoảng cách trọng tâm + projection profile —
  CANDIDATE, tham số CHƯA calibration (P12). Chỉ ép cột khi gap rõ ràng
  vượt ngưỡng; gap mỏng ⇒ KHÔNG ép cột, giữ uncertainty.
- Table structure (ô/hàng/cột tường minh): experimental — NGOÀI phạm vi
  Phase 10 (spec §5/§15).

Bất định được bảo toàn: layout uncalibrated, cột mơ hồ, vùng không geometry,
nghi vấn drawing — không bao giờ tuyên bố "chắc chắn đúng". Occlusion
classification từ Phase 09 được coi là GIẢ THUYẾT chưa calibration ở mọi
nơi tiêu thụ (controller ghi chú provenance).
"""
from __future__ import annotations

from dataclasses import dataclass

LAYOUT_VERSION = "aero-layout-10"


@dataclass(frozen=True)
class LayoutOptions:
    """Tham số CỨNG nhưng uncalibrated (P12) — ghi trong uncertainty output."""

    line_overlap_ratio: float = 0.5   # overlap/min_height ≥ giá trị này ⇒ cùng dòng
    min_col_gap_px: float = 24.0      # gap tối thiểu giữa centroid 2 cột (pixel)
    col_gap_width_factor: float = 2.0 # gap ≥ factor × median width vùng ⇒ ứng viên cột
    max_columns: int = 3              # trần số cột (tối đa max_columns-1 lần tách)
    min_regions_for_columns: int = 4  # ít hơn ⇒ không tách cột (thiếu bằng chứng)
    min_col_regions: int = 2          # cột có <2 vùng ⇒ tách yếu ⇒ ambiguous
    ambiguous_gap_ratio: float = 1.2  # gap chọn mà < ratio×threshold ⇒ mỏng ⇒
                                      # ambiguous (1.2: gap rõ khi ≥ 2.4×median
                                      # width — 1.5 trước đây siết quá, misjudge
                                      # cột 2 khoảng trắng ~2×width)
    drawing_no_text_ratio: float = 0.5  # tỷ lệ region không text ≥ mức này VÀ
    drawing_min_regions: int = 6        # số region ≥ mức này ⇒ nghi drawing
    calibrated: bool = False            # True chỉ khi P12 calibration xong

    def to_dict(self) -> dict:
        return {"line_overlap_ratio": self.line_overlap_ratio,
                "min_col_gap_px": self.min_col_gap_px,
                "col_gap_width_factor": self.col_gap_width_factor,
                "max_columns": self.max_columns,
                "min_regions_for_columns": self.min_regions_for_columns,
                "min_col_regions": self.min_col_regions,
                "ambiguous_gap_ratio": self.ambiguous_gap_ratio,
                "drawing_no_text_ratio": self.drawing_no_text_ratio,
                "drawing_min_regions": self.drawing_min_regions,
                "calibrated": self.calibrated,
                "layout_version": LAYOUT_VERSION}


@dataclass(frozen=True)
class LayoutItem:
    """Một phần tử hình học đưa vào layout — bbox trong hệ tọa độ ảnh NGUỒN
    (pixel, trước EXIF — theo provenance Phase 06); `has_text=False` cho vùng
    unreadable/no-text (tín hiệu nghi drawing)."""

    item_id: str
    bbox: tuple | None        # (x0, y0, x1, y1) hoặc None nếu không geometry
    has_text: bool

    def to_dict(self) -> dict:
        return {"item_id": self.item_id,
                "bbox": list(self.bbox) if self.bbox else None,
                "has_text": self.has_text}


@dataclass(frozen=True)
class LayoutResult:
    order: tuple              # tuple[item_id] — reading order; không-geometry cuối
    order_basis: str          # "columns_ltr" | "global_lines_yx" | "fallback_semantic"
    columns: int              # số cột phát hiện được (1 = không tách)
    uncertainty: tuple        # tuple[str] — cờ bất định (KHÔNG bao giờ rỗng khi
                              # layout uncalibrated)

    def to_dict(self) -> dict:
        return {"order": list(self.order), "order_basis": self.order_basis,
                "columns": self.columns, "uncertainty": list(self.uncertainty),
                "layout_version": LAYOUT_VERSION}


def _median(values) -> float:
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    return float(s[mid]) if n % 2 else (float(s[mid - 1]) + float(s[mid])) / 2.0


def _center(bbox) -> tuple:
    x0, y0, x1, y1 = (float(v) for v in bbox)
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def detect_columns(items, opts: LayoutOptions):
    """(columns: list[list[LayoutItem]] theo thứ tự TRÁI→PHẢI, ambiguous: bool).
    Clustering 1-D trên trọng tâm x: tách tại các gap ≥ threshold; gap chọn
    mà mỏng (< ambiguous_gap_ratio × threshold) hoặc cột yếu (< min_col_regions)
    ⇒ ambiguous (KHÔNG ép cột — giữ uncertainty)."""
    geo = [it for it in items if it.bbox is not None]
    if len(geo) < opts.min_regions_for_columns or opts.max_columns < 2:
        return [geo], False
    order = sorted(range(len(geo)), key=lambda i: (_center(geo[i].bbox)[0], i))
    xs = [_center(geo[i].bbox)[0] for i in order]
    widths = [float(b[2] - b[0]) for b in (geo[i].bbox for i in order)]
    gaps = [(xs[i + 1] - xs[i], i) for i in range(len(xs) - 1)]
    threshold = max(opts.min_col_gap_px, opts.col_gap_width_factor * _median(widths))
    candidates = sorted((g for g in gaps if g[0] >= threshold), reverse=True)
    splits = candidates[: opts.max_columns - 1]
    if not splits:
        return [geo], False
    # gap mỏng ⇒ bằng chứng yếu ⇒ không ép cột
    if min(g for g, _ in splits) < opts.ambiguous_gap_ratio * threshold:
        return [geo], True
    # dựng các nhóm theo vị trí split (trên thứ tự đã sort theo x)
    cut_positions = sorted(i for _, i in splits)
    groups, start = [], 0
    for pos in cut_positions + [len(geo) - 1]:
        groups.append([geo[k] for k in order[start:pos + 1]])
        start = pos + 1
    if any(len(g) < opts.min_col_regions for g in groups):
        return [geo], True  # cột yếu ⇒ ambiguous
    return groups, False


def group_lines(ordered_items, opts: LayoutOptions):
    """Gộp thành dòng: cùng dòng nếu vertical overlap ≥ ratio × min height.
    `ordered_items` đã sort theo (y0, x0) — greedy gộp liên tiếp."""
    lines: list[list] = []
    for it in ordered_items:
        placed = False
        for line in lines[-3:]:  # chỉ so với các dòng gần nhất (bounded)
            ly0 = min(b[1] for b in (x.bbox for x in line))
            ly1 = max(b[3] for b in (x.bbox for x in line))
            iy0, iy1 = float(it.bbox[1]), float(it.bbox[3])
            overlap = min(ly1, iy1) - max(ly0, iy0)
            min_h = min(ly1 - ly0, iy1 - iy0)
            if min_h > 0 and overlap >= opts.line_overlap_ratio * min_h:
                line.append(it)
                placed = True
                break
        if not placed:
            lines.append([it])
    return lines


def semantic_fallback_order(items) -> tuple:
    """Fallback semantics legacy: sort (y0, x0) toàn cục, tie-break item_id;
    không-geometry xếp cuối theo item_id (stable). Dùng khi timeout degrade,
    layout lỗi, hoặc không đủ bằng chứng cột."""
    geo = [it for it in items if it.bbox is not None]
    nogeo = [it for it in items if it.bbox is None]
    geo.sort(key=lambda it: (float(it.bbox[1]), float(it.bbox[0]), it.item_id))
    nogeo.sort(key=lambda it: it.item_id)
    return tuple(it.item_id for it in geo + nogeo)


def reading_order(items, opts: LayoutOptions | None = None) -> LayoutResult:
    """Reading order + uncertainty. KHÔNG raise với input hợp lệ — gọi từ
    controller trong try/except và fallback `semantic_fallback_order`."""
    opts = opts or LayoutOptions()
    uncertainty: list[str] = []
    if not opts.calibrated:
        uncertainty.append("layout_uncalibrated(P12)")
    geo = [it for it in items if it.bbox is not None]
    nogeo = [it for it in items if it.bbox is None]
    if nogeo:
        uncertainty.append("items_without_geometry_ordered_at_end")

    # nghi vấn drawing: nhiều vùng, phần lớn không text
    if items:
        no_text = sum(1 for it in items if not it.has_text)
        if (len(items) >= opts.drawing_min_regions
                and no_text / len(items) >= opts.drawing_no_text_ratio):
            uncertainty.append("possible_drawing_layout_unverified")

    columns, ambiguous = detect_columns(geo, opts)
    if ambiguous:
        uncertainty.append("columns_ambiguous_thin_or_weak_gap")
    if len(columns) > 1:
        ordered: list = []
        for col in columns:  # TRÁI → PHẢI
            col_sorted = sorted(col, key=lambda it: (float(it.bbox[1]),
                                                     float(it.bbox[0]),
                                                     it.item_id))
            for line in group_lines(col_sorted, opts):
                line.sort(key=lambda it: (float(it.bbox[0]), it.item_id))
                ordered.extend(line)
        order = tuple(it.item_id for it in ordered)
        order += tuple(it.item_id for it in sorted(nogeo, key=lambda it: it.item_id))
        return LayoutResult(order, "columns_ltr", len(columns),
                            tuple(uncertainty))

    # một cột (hoặc ambiguous): dòng toàn cục theo y, trong dòng theo x
    geo_sorted = sorted(geo, key=lambda it: (float(it.bbox[1]), float(it.bbox[0]),
                                             it.item_id))
    ordered = []
    for line in group_lines(geo_sorted, opts):
        line.sort(key=lambda it: (float(it.bbox[0]), it.item_id))
        ordered.extend(line)
    order = tuple(it.item_id for it in ordered)
    order += tuple(it.item_id for it in sorted(nogeo, key=lambda it: it.item_id))
    return LayoutResult(order, "global_lines_yx", 1, tuple(uncertainty))