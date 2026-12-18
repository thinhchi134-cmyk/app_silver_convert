"""Tự động tìm vùng chữ lớn trên ảnh: quét box trên bản thu nhỏ rồi gộp thành khối.

Khối là đơn vị đọc của pipeline vùng: mỗi khối được tăng họa rồi đọc trọn vẹn,
tránh các dòng chữ bị cắt đôi giữa những ô chia sẵn theo kích thước cố định.
"""

from __future__ import annotations

from PIL import Image

SCAN_WIDTH = 1600     # cạnh dài nhất khi quét tìm box chữ
MIN_LINE_HEIGHT = 6   # px trên bản quét; thấp hơn coi là nhiễu
GAP_FACTOR = 1.2      # khoảng dọc tối đa khi gộp, theo lần chiều cao dòng
OVERLAP_FACTOR = 0.3  # chồng lấn ngang tối thiểu, theo chiều rộng nhỏ hơn của hai box
PAD_FACTOR = 0.15    # padding khối theo kích thước khối
# Padding tối thiểu 40px: đo trên biển hiệu IMG_3602, crop quá chật khiến detection
# gộp dòng nhãn với dòng nội dung sát cạnh; thêm context thì các dòng tách lại đúng.
PAD_MIN = 40


def _scan_boxes(image, reader, scan_width):
    """Chạy detection trên bản thu nhỏ, trả box về hệ tọa độ ảnh gốc."""
    scale = min(1.0, scan_width / max(image.size))
    if scale < 1.0:
        small = image.resize((max(1, round(image.width * scale)),
                              max(1, round(image.height * scale))), Image.LANCZOS)
    else:
        small = image
    boxes = []
    for reading in reader.read(small):
        x1, y1, x2, y2 = reading.box
        if x2 <= x1 or (y2 - y1) * scale < MIN_LINE_HEIGHT:
            continue
        boxes.append((x1 / scale, y1 / scale, x2 / scale, y2 / scale))
    return boxes


def group_boxes(boxes):
    """Gộp box thành cụm: gần nhau theo dọc và chồng lấn ngang thì cùng một khối."""
    count = len(boxes)
    parent = list(range(count))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a in range(count):
        ax1, ay1, ax2, ay2 = boxes[a]
        for b in range(a + 1, count):
            bx1, by1, bx2, by2 = boxes[b]
            gap = max(0, max(ay1, by1) - min(ay2, by2))
            ref_height = min(ay2 - ay1, by2 - by1)
            overlap = max(0, min(ax2, bx2) - max(ax1, bx1))
            min_width = min(ax2 - ax1, bx2 - bx1)
            if gap <= GAP_FACTOR * ref_height and overlap >= OVERLAP_FACTOR * min_width:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    clusters = {}
    for index, box in enumerate(boxes):
        clusters.setdefault(find(index), []).append(box)
    return list(clusters.values())


def _intersects(a, b):
    return (max(0, min(a[2], b[2]) - max(a[0], b[0])) > 0
            and max(0, min(a[3], b[3]) - max(a[1], b[1])) > 0)


def _resolve_overlaps(groups):
    """Gộp các khối có bbox chồng lấn (kể cả do padding, hoặc box chữ lọt qua khối khác)
    cho đến khi mọi khối tách rời — đảm bảo crop của khối này không cắt chữ của khối kia."""
    blocks = [[list(box), list(lines)] for box, lines in groups]
    merged = True
    while merged:
        merged = False
        for i in range(len(blocks)):
            for j in range(i + 1, len(blocks)):
                box_i, lines_i = blocks[i]
                box_j, lines_j = blocks[j]
                touch = (_intersects(box_i, box_j)
                         or any(_intersects(box, box_j) for box in lines_i)
                         or any(_intersects(box, box_i) for box in lines_j))
                if not touch:
                    continue
                blocks[i] = [[min(box_i[0], box_j[0]), min(box_i[1], box_j[1]),
                              max(box_i[2], box_j[2]), max(box_i[3], box_j[3])],
                             lines_i + lines_j]
                blocks.pop(j)
                merged = True
                break
            if merged:
                break
    return [(tuple(box), lines) for box, lines in blocks]


def detect_blocks(image, reader, scan_width=SCAN_WIDTH):
    """Trả danh sách (khối đã padding, các box dòng chữ trong khối) theo tọa độ ảnh gốc."""
    boxes = _scan_boxes(image, reader, scan_width)
    if not boxes:
        return []
    width, height = image.size
    groups = []
    for cluster in group_boxes(boxes):
        x1 = min(box[0] for box in cluster)
        y1 = min(box[1] for box in cluster)
        x2 = max(box[2] for box in cluster)
        y2 = max(box[3] for box in cluster)
        pad_x = max(PAD_MIN, PAD_FACTOR * (x2 - x1))
        pad_y = max(PAD_MIN, PAD_FACTOR * (y2 - y1))
        block = (max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
                 min(width, int(x2 + pad_x)), min(height, int(y2 + pad_y)))
        groups.append((block, cluster))
    blocks = _resolve_overlaps(groups)
    blocks.sort(key=lambda item: (item[0][1], item[0][0]))
    return blocks