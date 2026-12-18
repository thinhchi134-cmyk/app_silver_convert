"""CoordinateMapper — ánh xạ exact-nguyên giữa hệ tọa độ source ↔ normalized.

Bảng phép biến đổi theo EXIF orientation tag (274), cùng semantics với
`PIL.ImageOps.exif_transpose` (được test đối chiếu pixel-by-pixel trong
tests/test_aero_geometry.py). Orientation 5–8 hoán đổi width/height.

Mọi polygon/bbox V2 sau này phải đi qua mapper này để quy về một trong hai
không gian đã khai báo (COORDINATE_CONVENTION trong types.py) — không có hệ
tọa độ thứ ba (khắc phục AUDIT D9).
"""
from __future__ import annotations


# (source_w, source_h) -> (normalized_w, normalized_h) và hàm point theo orientation.
# Point hàm: (x_src, y_src) -> (x_norm, y_norm), toạ độ pixel nguyên.
_SWAP = {5, 6, 7, 8}


def normalized_size(source_w: int, source_h: int, orientation: int) -> tuple[int, int]:
    if orientation in _SWAP:
        return source_h, source_w
    return source_w, source_h


def _point_source_to_normalized(x: int, y: int, w: int, h: int, o: int) -> tuple[int, int]:
    if o == 1:
        return x, y
    if o == 2:                       # horizontal flip
        return w - 1 - x, y
    if o == 3:                       # rotate 180
        return w - 1 - x, h - 1 - y
    if o == 4:                       # vertical flip
        return x, h - 1 - y
    if o == 5:                       # transpose (mirror along main diagonal)
        return y, x
    if o == 6:                       # rotate 90 CW
        return h - 1 - y, x
    if o == 7:                       # transverse
        return h - 1 - y, w - 1 - x
    if o == 8:                       # rotate 90 CCW
        return y, w - 1 - x
    raise ValueError(f"EXIF orientation không hỗ trợ: {o}")


def _point_normalized_to_source(x: int, y: int, w: int, h: int, o: int) -> tuple[int, int]:
    # (w, h) là kích thước KHÔNG gian (normalized): với o 5..8, w = source_h, h = source_w.
    if o == 1:
        return x, y
    if o == 2:
        return w - 1 - x, y
    if o == 3:
        return w - 1 - x, h - 1 - y
    if o == 4:
        return x, h - 1 - y
    if o == 5:
        return y, x
    if o == 6:
        return y, w - 1 - x
    if o == 7:
        return h - 1 - y, w - 1 - x
    if o == 8:
        return h - 1 - y, x
    raise ValueError(f"EXIF orientation không hỗ trợ: {o}")


class CoordinateMapper:
    """Mapper một-chiều-hướng duy nhất cho một ảnh; exact, round-trip = 0.

    w/h là kích thước KHÔNG gian (source). normalized_size suy ra theo bảng.
    """

    def __init__(self, source_width: int, source_height: int, orientation: int = 1):
        if orientation not in (0, 1, 2, 3, 4, 5, 6, 7, 8):
            raise ValueError(f"EXIF orientation không hỗ trợ: {orientation}")
        self.orientation = 1 if orientation in (0,) else orientation
        self.source_size = (int(source_width), int(source_height))
        self.normalized_size = normalized_size(*self.source_size, self.orientation)

    # --- point mappings -------------------------------------------------
    def to_normalized(self, x: int, y: int) -> tuple[int, int]:
        w, h = self.source_size
        return _point_source_to_normalized(int(x), int(y), w, h, self.orientation)

    def to_source(self, x: int, y: int) -> tuple[int, int]:
        w, h = self.normalized_size
        return _point_normalized_to_source(int(x), int(y), w, h, self.orientation)

    def roundtrip(self, x: int, y: int) -> tuple[int, int]:
        return self.to_source(*self.to_normalized(int(x), int(y)))

    # --- box mappings (exact với affine trục; min/max sau biến đổi) -------
    def box_to_normalized(self, box) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = (int(v) for v in box)
        corners = [self.to_normalized(x, y) for x in (x1, x2) for y in (y1, y2)]
        return _bounds(corners)

    def box_to_source(self, box) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = (int(v) for v in box)
        corners = [self.to_source(x, y) for x in (x1, x2) for y in (y1, y2)]
        return _bounds(corners)

    def polygon_to_normalized(self, polygon) -> list[tuple[int, int]]:
        return [self.to_normalized(x, y) for x, y in polygon]

    def polygon_to_source(self, polygon) -> list[tuple[int, int]]:
        return [self.to_source(x, y) for x, y in polygon]

    def to_dict(self) -> dict:
        return {"orientation": self.orientation,
                "source_size": list(self.source_size),
                "normalized_size": list(self.normalized_size)}


def _bounds(points) -> tuple[int, int, int, int]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def aspect_preserving_resize(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Kích thước sau khi thu bảo toàn aspect, long-side <= max_side (Task 2/4)."""
    if width <= 0 or height <= 0:
        raise ValueError("kích thước ảnh phải > 0")
    if max_side <= 0:
        return width, height
    longest = max(width, height)
    if longest <= max_side:
        return width, height
    scale = max_side / longest
    return max(1, round(width * scale)), max(1, round(height * scale))