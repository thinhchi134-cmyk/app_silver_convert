"""Rectify a skewed horizontal text line from its detector quadrilateral."""
import math

from PIL import Image


def rectify_line(image, polygon):
    if not polygon or len(polygon) != 4:
        return None
    points = sorted(polygon)
    if any(not (0 <= x <= image.width and 0 <= y <= image.height) for x, y in points):
        return None
    tl, bl = sorted(points[:2], key=lambda p: p[1])
    tr, br = sorted(points[2:], key=lambda p: p[1])
    angle = math.degrees(math.atan2(tr[1]-tl[1], tr[0]-tl[0]))
    width = round(max(math.dist(tl, tr), math.dist(bl, br)))
    height = round(max(math.dist(tl, bl), math.dist(tr, br)))
    if not (2 <= abs(angle) <= 30 and 6 <= height <= 160 and 3 * height <= width <= 2400):
        return None
    # Transform only the line crop. The public bbox continues to reference the source image.
    x, y = min(p[0] for p in points), min(p[1] for p in points)
    quad = tuple(value for a, b in (tl, bl, br, tr) for value in (a-x, b-y))
    with image.crop((x, y, max(p[0] for p in points), max(p[1] for p in points))) as crop:
        result = crop.transform((width, height), Image.Transform.QUAD, quad, Image.Resampling.BICUBIC)
    return result, height, round(angle, 2)
