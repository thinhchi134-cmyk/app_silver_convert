"""Stroke-aware alternatives for small text. All distances are in enlarged pixels."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class StrokeProfile:
    dark_ink: bool
    width: float
    density: float
    blur: float


def measure(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    threshold, light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark_ink = bool(np.median(border) > threshold)
    mask = cv2.bitwise_not(light) if dark_ink else light
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peaks = (distance > 0) & (distance == cv2.dilate(distance, np.ones((3, 3), np.uint8)))
    width = float(2 * np.median(distance[peaks])) if peaks.any() and not mask.all() else 0.
    edges = cv2.Laplacian(gray, cv2.CV_32F)
    blur = float(np.clip(1 - edges.std() / max(1., gray.std()) * 4, 0., 1.))
    return StrokeProfile(dark_ink, width, float(np.mean(mask > 0)), blur)


def restore(rgb, profile, *, strong=False):
    """Thin broad strokes only. Keep disconnected small marks and fine strokes."""
    ink = cv2.bitwise_not(rgb) if profile.dark_ink else rgb
    gray = cv2.cvtColor(ink, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    # Suppress only near-full-width rules on the stronger pass.
    if strong and mask.shape[1] > 3 * mask.shape[0]:
        line = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                np.ones((1, int(mask.shape[1] * .8)), np.uint8))
        if 0 < np.count_nonzero(line) < .18 * mask.size:
            ink = cv2.inpaint(ink, line, 2, cv2.INPAINT_TELEA)
    strength = (.22 if strong else .12) * min(1., profile.density / .15)
    radius = min(3, int(profile.width * strength + .35))
    if radius and profile.width >= 5:
        size = 2 * radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        thin = cv2.erode(ink, kernel)
        # Preserve components too small to survive erosion (dots, accents).
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        small = stats[:, cv2.CC_STAT_AREA] <= profile.width ** 2 * 1.5
        small[0] = False
        thin[small[labels]] = ink[small[labels]]
        if np.count_nonzero(thin[:, :, 0] > 127) >= .35 * np.count_nonzero(mask):
            ink = thin
    gain = (.75 if strong else .35) * profile.blur
    if gain > .05:
        smooth = cv2.GaussianBlur(ink, (0, 0), 1.2)
        ink = cv2.addWeighted(ink, 1 + gain, smooth, -gain, 0)
    return cv2.bitwise_not(ink) if profile.dark_ink else ink
