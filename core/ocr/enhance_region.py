"""Tăng họa vùng chữ trước khi đọc: phóng to về chiều cao chữ tối ưu và làm nét.

Chiều cao chữ ~48px là điểm ngọt của cả mobile lẫn server recognition; chữ quá
nhỏ (<20px) thường chỉ cho kết quả skeleton hoặc bị bỏ qua, nên phóng to trước.
"""

from __future__ import annotations

from PIL import Image

TARGET_TEXT_HEIGHT = 48
MAX_SCALE = 4.0
MIN_SCALE = 1.0


def text_scale(boxes, target=TARGET_TEXT_HEIGHT):
    """Hệ số phóng to theo chiều cao trung vị của các dòng chữ trong vùng (tọa độ vùng)."""
    heights = sorted(box[3] - box[1] for box in boxes if box[3] > box[1])
    if not heights:
        return MIN_SCALE
    median = heights[len(heights) // 2]
    return max(MIN_SCALE, min(MAX_SCALE, target / max(median, 1)))


def sharpen(image):
    """Tăng tương phản và làm nét; ảnh đầu vào bất kỳ chế độ màu cũng ra RGB.

    Thử nghiệm 17/12: autocontrast+unsharp làm PaddleOCR đọc worse trên ảnh hiện
    trường (nét chữ bị halo, dòng gần nhau bị gộp), nên tạm chỉ chuyển đổi màu.
    """
    return image.convert("RGB")


def enhance(crop, boxes=(), target=TARGET_TEXT_HEIGHT):
    """Phóng to + tăng họa một vùng chữ. Trả về (ảnh đã xử lý, hệ số phóng to)."""
    scale = text_scale(boxes, target)
    if scale > MIN_SCALE:
        crop = crop.resize((max(1, round(crop.width * scale)),
                            max(1, round(crop.height * scale))), Image.LANCZOS)
    return sharpen(crop), scale