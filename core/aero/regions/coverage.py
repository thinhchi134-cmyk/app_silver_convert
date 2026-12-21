"""Coverage validation theo phương pháp slab-interval (Phase 02, Task 8).

Validate hình học phủ của một tập TileSpec lên toàn ảnh normalized mà KHÔNG
dựng mask độ phân giải đầy đủ (62MP mask = lãng phí; slab chỉ cần 2N toạ độ
x + merge đoạn y → O(N²) xấu nhất, N bị chặn bởi max_tiles_per_scale).

Quy ước: toạ độ half-open float (pixel-edge) cùng không gian với
TileSpec.source_box. Box tile được clamp vào ảnh khi tính diện tích phủ;
tile sai bounds / diện tích 0 được ĐẾM và báo, không âm thầm bỏ qua.

Phân biệt hai loại coverage (không được hoán đổi khái niệm):
- Geometric coverage: ảnh được phủ bởi ít nhất một tile (bài toán ở đây).
- Effective-resolution coverage: độ phân giải thực của pixel khi materialize
  (tile context thu nhỏ có thể phủ hình học nhưng làm mờ chữ nhỏ) — chỉ ghi
  thành `effective_resolution_note`, không kết luận từ hình học.
"""
from __future__ import annotations

_EPS = 1e-9


def _clamp_box(box, w: float, h: float):
    x0, y0, x1, y1 = (float(v) for v in box)
    return max(0.0, min(x0, w)), max(0.0, min(y0, h)), \
        max(0.0, min(x1, w)), max(0.0, min(y1, h))


def _merge_rects(rects):
    """Gộp các rect cùng dải y (trong ±eps) và chồng/chạm nhau theo x.

    O(N²) mỗi vòng lặp; N nhỏ (số khe thô ≤ 2·số slab ≤ 4N tile).
    """
    out = [list(r) for r in rects]
    changed = True
    while changed and len(out) > 1:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                same_band = abs(a[1] - b[1]) <= _EPS and abs(a[3] - b[3]) <= _EPS
                touching = not (a[2] < b[0] - _EPS or b[2] < a[0] - _EPS)
                if same_band and touching:
                    a[0] = min(a[0], b[0])
                    a[2] = max(a[2], b[2])
                    out.pop(j)
                    changed = True
                    break
            if changed:
                break
    return [tuple(r) for r in out]


def validate_coverage(image_size, tiles, effective_resolution=None, role: str = "detail"):
    """Kiểm tra coverage của `tiles` (TileSpec-like: có .source_box, .padding)
    lên ảnh `image_size` (w, h) không gian normalized. Trả CoverageReport.

    Steps:
    1. Validate từng tile (bounds hợp lệ, diện tích > 0, clamp vào ảnh).
    2. Slab decomposition: toạ độ x duy nhất của các tile đã clamp → các slab
       đứng; mỗi slab merge các đoạn y của tile phủ slab đó → khe hở y.
    3. Gộp slab liền kề có khe hở giống nhau thành rect uncovered gọn.
    4. coverage_fraction = diện tích phủ / (w·h); overlap_stats từ union.
    """
    from core.aero.imaging.resolution import CoverageReport

    w, h = int(image_size[0]), int(image_size[1])
    scale_id = ""
    if tiles:
        scale_id = tiles[0].scale_id
        if any(t.scale_id != scale_id for t in tiles):
            raise ValueError("validate_coverage: tập tile trộn nhiều scale_id")
    if w <= 0 or h <= 0:
        raise ValueError(f"image_size không hợp lệ: {(w, h)}")

    zero_area = 0
    invalid_bounds = 0
    boxes = []           # (x0, y0, x1, y1) đã clamp, hợp lệ
    sum_tile_area = 0.0
    for t in tiles:
        if getattr(t, "scale_id", scale_id) != scale_id:
            raise ValueError("tile không cùng scale với report")
        x0, y0, x1, y1 = (float(v) for v in t.source_box)
        if x1 <= x0 + _EPS or y1 <= y0 + _EPS:
            zero_area += 1
            invalid_bounds += 1
            continue
        if x0 < -_EPS or y0 < -_EPS or x1 > w + _EPS or y1 > h + _EPS:
            invalid_bounds += 1
        cx0, cy0, cx1, cy1 = _clamp_box(t.source_box, w, h)
        if cx1 <= cx0 + _EPS or cy1 <= cy0 + _EPS:
            zero_area += 1
            continue
        sum_tile_area += (cx1 - cx0) * (cy1 - cy0)
        boxes.append((cx0, cy0, cx1, cy1))

    edge_tiles = sum(
        1 for t in tiles
        if float(t.source_box[0]) <= _EPS or float(t.source_box[1]) <= _EPS
        or float(t.source_box[2]) >= w - _EPS or float(t.source_box[3]) >= h - _EPS
    )
    padded_tiles = sum(1 for t in tiles if (getattr(t, "padding", None) or {}).get("applied"))

    # --- slab decomposition -------------------------------------------------
    # slab boundaries = toạ độ x của tile: b = (x0, y0, x1, y1) → dùng b[0], b[2]
    xs = sorted({x for b in boxes for x in (b[0], b[2])})
    raw_gaps: list = []           # (x0, y0, x1, y1) chưa gộp
    covered_area = 0.0
    for i in range(len(xs) - 1):
        sx0, sx1 = xs[i], xs[i + 1]
        if sx1 - sx0 <= _EPS:
            continue
        # các đoạn y của tile phủ slab [sx0, sx1)
        spans = sorted((b[1], b[3]) for b in boxes if b[0] <= sx0 + _EPS and b[2] >= sx1 - _EPS)
        merged_spans = []
        for y0, y1 in spans:
            if merged_spans and y0 <= merged_spans[-1][1] + _EPS:
                merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], y1))
            else:
                merged_spans.append((y0, y1))
        covered_area += (sx1 - sx0) * sum(y1 - y0 for y0, y1 in merged_spans)
        cursor = 0.0
        for y0, y1 in merged_spans:
            if y0 > cursor + _EPS:
                raw_gaps.append((sx0, cursor, sx1, y0))
            cursor = max(cursor, y1)
        if cursor < h - _EPS:
            raw_gaps.append((sx0, cursor, sx1, float(h)))
    uncovered = _merge_rects(raw_gaps)

    total_area = float(w) * float(h)
    coverage_fraction = min(1.0, covered_area / total_area) if total_area > 0 else 0.0
    # invariant an toàn: fully_covered đòi hỏi CẢ hai điều kiện (khe hở rỗng và
    # diện tích phủ ≈ toàn ảnh) — một bug tính toán không thể báo phủ đủ sai.
    fully_covered = (bool(tiles) and not uncovered and invalid_bounds == 0
                     and coverage_fraction >= 1.0 - 1e-6)

    overlap_area = max(0.0, sum_tile_area - covered_area)
    overlap_stats = {
        "sum_tile_area": round(sum_tile_area, 3),
        "union_area": round(covered_area, 3),
        "overlap_area": round(overlap_area, 3),
        "overlap_fraction_of_sum": (round(overlap_area / sum_tile_area, 6)
                                    if sum_tile_area > 0 else 0.0),
    }

    if role == "context":
        eff_txt = tuple(effective_resolution) if effective_resolution else "không rõ"
        eff_note = (
            f"Coverage hình học tại độ phân giải hiệu dụng {eff_txt} "
            f"(ảnh {w}×{h} thu nhỏ) — phủ hình học KHÔNG chứng minh chữ nhỏ còn phân biệt được."
        )
    elif effective_resolution and tuple(effective_resolution) != (w, h):
        eff_note = (
            f"Coverage tính trên lưới tile normalized; pixel thực khi materialize là "
            f"{tuple(effective_resolution)} (effective scale "
            f"{effective_resolution[0] / w:.6g}×{effective_resolution[1] / h:.6g})."
        )
    else:
        eff_note = (
            f"Coverage hình học ở độ phân giải native {w}×{h} "
            f"(effective scale 1.0×1.0)."
        )

    incomplete_reason = None
    if not fully_covered:
        if not tiles:
            incomplete_reason = "không có tile nào"
        elif uncovered:
            incomplete_reason = (
                f"{len(uncovered)} khe chưa phủ; coverage_fraction="
                f"{coverage_fraction:.6f}"
            )
        else:
            incomplete_reason = f"{invalid_bounds} tile sai bounds/zero-area"

    return CoverageReport(
        scale_id=scale_id,
        image_size=(w, h),
        tiles=len(tiles),
        fully_covered=fully_covered,
        coverage_fraction=coverage_fraction,
        uncovered=tuple(uncovered),
        overlap_stats=overlap_stats,
        edge_tiles=edge_tiles,
        padded_tiles=padded_tiles,
        zero_area_tiles=zero_area,
        invalid_bounds_tiles=invalid_bounds,
        method="slab_interval_v1",
        effective_resolution_note=eff_note,
        incomplete_reason=incomplete_reason,
    )