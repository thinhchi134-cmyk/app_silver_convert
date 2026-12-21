"""TransformChain — chuỗi phép biến đổi hình học compose được cho Phase 02.

QUY ƯỚC TỌA ĐỘ (bắt buộc đọc trước khi dùng):
- Toạ độ **pixel-edge (liên tục)**: pixel nguyên (i, j) chiếm miền [i, i+1) ×
  [j, j+1); toạ độ hình học là số thực. Bbox **half-open** [x0, y0, x1, y1)
  (x1/y1 là cạnh PHẢI/DƯỚI, không thuộc bbox).
- Toạ độ **pixel-center**: tâm pixel (i, j) là (i + 0.5, j + 0.5). Với affine
  cùng hệ số trên mọi trục, tâm biến đổi nhất quán với cạnh:
  center_out = center_in × scale (resize), và flip ánh xạ
  x_edge → W − x (tương đương chỉ số i → W − 1 − x, nhất quán với
  CoordinateMapper integer của Phase 01).
- **Làm tròn DUY NHẤT một lần**: mọi stage giữ float64; chỉ khi rasterize/xuất
  mới làm tròn — `export_box_raster` dùng floor cho x0/y0 và ceil cho x1/y1
  (bbox half-open phủ superset pixel, sai số ≤ 1px mỗi cạnh, đo kiểm riêng).
- Effective scale LUÔN tính từ kích thước THỰC sau resize (out/in), không phải
  từ max_side yêu cầu.

Chuỗi chuẩn của một detail tile (không gian normalized):
    resize(normalized→resized) ∘ translate(−tile_origin) ∘ translate(+padding)
Inverse ngược toàn chuỗi trả toạ độ normalized; để về toạ độ source (tệp gốc)
dùng TransformChain.exif_normalize(...).point_inverse (EXIF inverse liên tục).
CoordinateMapper Phase 01 dành cho pixel nguyên; hai cách khớp tại tâm pixel.
Polygon detection không làm tròn khi ánh xạ.

Transform biểu diễn là affine trục:  x' = a·x + b·y + e ;  y' = c·x + d·y + f
(ma trận 2x2 + translation, float64). EXIF orientation = phần tử ma trận
{0, ±1} + translation nguyên → forward/inverse exact.
"""
from __future__ import annotations

import math

Transform = tuple  # (a, b, c, d, e, f) — affine 2D

IDENTITY: Transform = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_SINGULAR_EPS = 1e-12


def compose(m1: Transform, m2: Transform) -> Transform:
    """Áp dụng m1 TRƯỚC rồi m2: result = m2 ∘ m1."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a2 * a1 + b2 * c1,
        a2 * b1 + b2 * d1,
        c2 * a1 + d2 * c1,
        c2 * b1 + d2 * d1,
        a2 * e1 + b2 * f1 + e2,
        c2 * e1 + d2 * f1 + f2,
    )


def determinant(m: Transform) -> float:
    return m[0] * m[3] - m[1] * m[2]


def invert(m: Transform) -> Transform:
    """Inverse affine; ValueError nếu singular/không hữu hạn."""
    if not all(math.isfinite(v) for v in m):
        raise ValueError("transform không hữu hạn")
    det = determinant(m)
    if abs(det) < _SINGULAR_EPS:
        raise ValueError(f"transform singular (det={det})")
    a, b, c, d, e, f = m
    inv_det = 1.0 / det
    return (
        d * inv_det, -b * inv_det,
        -c * inv_det, a * inv_det,
        (b * f - d * e) * inv_det,
        (c * e - a * f) * inv_det,
    )


def scale_transform(sx: float, sy: float) -> Transform:
    if not (math.isfinite(sx) and math.isfinite(sy)) or sx <= 0 or sy <= 0:
        raise ValueError(f"scale không hợp lệ: ({sx}, {sy})")
    return (sx, 0.0, 0.0, sy, 0.0, 0.0)


def translate_transform(tx: float, ty: float) -> Transform:
    if not (math.isfinite(tx) and math.isfinite(ty)):
        raise ValueError("translation không hữu hạn")
    return (1.0, 0.0, 0.0, 1.0, float(tx), float(ty))


def resize_transform(w_in: int, h_in: int, w_out: int, h_out: int) -> Transform:
    """Scale từ kích thước THỰC vào/ra (effective scale = out/in)."""
    if w_in <= 0 or h_in <= 0 or w_out <= 0 or h_out <= 0:
        raise ValueError("kích thước resize phải > 0")
    return scale_transform(w_out / w_in, h_out / h_in)


def _exif_matrices(w: int, h: int) -> dict[int, Transform]:
    """Bảng EXIF orientation 1..8 trong toạ độ pixel-edge liên tục (source→normalized).

    Flip dùng x → W − x (edge convention) — tương đương chỉ số i → W−1−x và
    tâm i+0.5 → W−(i+0.5) = tâm pixel W−1−i: nhất quán với CoordinateMapper
    integer Phase 01 nhưng giữ toạ độ liên tục exact.
    """
    return {
        1: IDENTITY,
        2: (-1.0, 0.0, 0.0, 1.0, float(w), 0.0),          # horizontal flip
        3: (-1.0, 0.0, 0.0, -1.0, float(w), float(h)),    # 180
        4: (1.0, 0.0, 0.0, -1.0, 0.0, float(h)),          # vertical flip
        5: (0.0, 1.0, 1.0, 0.0, 0.0, 0.0),                # transpose
        6: (0.0, -1.0, 1.0, 0.0, float(h), 0.0),          # 90 CW
        7: (0.0, -1.0, -1.0, 0.0, float(h), float(w)),    # transverse
        8: (0.0, 1.0, -1.0, 0.0, 0.0, float(w)),          # 90 CCW
    }


class TransformChain:
    """Chuỗi affine compose được; giữ float64, inverse exact trong phép toán."""

    VERSION = "aero-transform-02"

    def __init__(self, steps: tuple[tuple[str, Transform], ...] = ()):
        for name, m in steps:
            if not all(math.isfinite(v) for v in m):
                raise ValueError(f"step '{name}' có ma trận không hữu hạn")
            if abs(determinant(m)) < _SINGULAR_EPS:
                raise ValueError(f"step '{name}' singular")
        self.steps = tuple(steps)
        fwd = IDENTITY
        inv = IDENTITY
        for name, m in self.steps:
            fwd = compose(fwd, m)
            inv = compose(invert(m), inv)
        self._forward = fwd
        self._inverse = inv

    # --- constructors ---------------------------------------------------
    @classmethod
    def identity(cls) -> "TransformChain":
        return cls()

    @classmethod
    def exif_normalize(cls, source_w: int, source_h: int, orientation: int) -> "TransformChain":
        if orientation not in range(1, 9):
            raise ValueError(f"EXIF orientation không hỗ trợ: {orientation}")
        m = _exif_matrices(int(source_w), int(source_h))[orientation]
        return cls((("exif_orientation", m),))

    @classmethod
    def resize(cls, w_in, h_in, w_out, h_out) -> "TransformChain":
        return cls((("resize", resize_transform(w_in, h_in, w_out, h_out)),))

    # --- mappings ---------------------------------------------------------
    def _apply(self, m: Transform, x: float, y: float) -> tuple[float, float]:
        a, b, c, d, e, f = m
        return a * x + b * y + e, c * x + d * y + f

    def point(self, x: float, y: float) -> tuple[float, float]:
        return self._apply(self._forward, float(x), float(y))

    def point_inverse(self, x: float, y: float) -> tuple[float, float]:
        return self._apply(self._inverse, float(x), float(y))

    def polygon(self, points) -> list[tuple[float, float]]:
        return [self.point(x, y) for x, y in points]

    def polygon_inverse(self, points) -> list[tuple[float, float]]:
        return [self.point_inverse(x, y) for x, y in points]

    def box(self, box) -> tuple[float, float, float, float]:
        """Bbox half-open: biến đổi 4 góc rồi lấy min/max (exact với affine trục)."""
        x0, y0, x1, y1 = (float(v) for v in box)
        corners = [self.point(x, y) for x in (x0, x1) for y in (y0, y1)]
        return _bounds(corners)

    def box_inverse(self, box) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = (float(v) for v in box)
        corners = [self.point_inverse(x, y) for x in (x0, x1) for y in (y0, y1)]
        return _bounds(corners)

    # --- conventions --------------------------------------------------------
    @staticmethod
    def pixel_center(x_index: int, y_index: int) -> tuple[float, float]:
        return x_index + 0.5, y_index + 0.5

    @staticmethod
    def export_box_raster(box) -> tuple[int, int, int, int]:
        """LẦN làm tròn duy nhất: floor(x0,y0), ceil(x1,y1) — box rasterized
        half-open phủ superset của box liên tục (sai số ≤ 1px mỗi cạnh)."""
        x0, y0, x1, y1 = (float(v) for v in box)
        return math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)

    @property
    def determinant(self) -> float:
        return determinant(self._forward)

    @property
    def area_scale(self) -> float:
        """Hệ số diện tích |det| (1.0 = bảo toàn diện tích)."""
        return abs(determinant(self._forward))

    def effective_scale(self) -> tuple[float, float]:
        """Hệ số trục thực tế của phần linear (đã gộp mọi step, kể cả EXIF hoán
        trục — trả |a|,|d| của composite; với permutation, hoán đổi trục)."""
        a, b, c, d, _, _ = self._forward
        return abs(a), abs(d)

    def to_dict(self) -> dict:
        return {
            "version": self.VERSION,
            "steps": [{"name": name, "matrix": list(m)} for name, m in self.steps],
            "forward_matrix": list(self._forward),
            "inverse_matrix": list(self._inverse),
            "convention": "pixel-edge liên tục; bbox half-open [x0,y0,x1,y1); "
                          "làm tròn duy nhất tại export_box_raster",
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TransformChain":
        if data.get("version") != cls.VERSION:
            raise ValueError(f"TransformChain version không hỗ trợ: {data.get('version')}")
        steps = tuple((s["name"], tuple(float(v) for v in s["matrix"])) for s in data["steps"])
        chain = cls(steps)
        if not all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
                   for x, y in zip(chain._forward, data["forward_matrix"])):
            raise ValueError("forward_matrix không khớp steps (thiêt bị giả mạo/hỏng)")
        return chain

    def __repr__(self) -> str:  # pragma: no cover
        return f"TransformChain({[s[0] for s in self.steps]})"


def _bounds(points) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)
