"""Algorithmic PDF page classification with PyMuPDF, before any AI call.

Combines text statistics, Unicode quality, text density, image coverage and
vector-drawing density into one of eight page types (spec section 4). The
classifier never renders bitmaps at high DPI and never calls the network, so
it is safe to run over thousands of pages.
"""
from __future__ import annotations

import unicodedata

from .config import (Thresholds, NATIVE_TEXT, SCANNED, SCANNED_WITH_TEXT_LAYER,
                     VECTOR_DRAWING, HYBRID, IMAGE_BASED, BLANK, UNREADABLE)

# Characters that make a text layer visibly damaged (legacy VNI/TCVN fonts
# without ToUnicode, OCR of bad scans, private-use glyphs).
def _char_stats(text: str) -> dict:
    total = len(text)
    if not total:
        return {"chars": 0, "alpha_ratio": 0.0, "replacement_ratio": 0.0,
                "control_ratio": 0.0, "meaningless_ratio": 0.0}
    alpha = replacement = control = meaningless = 0
    for char in text:
        if char.isspace():
            continue
        category = unicodedata.category(char)
        if category == "Cc":
            control += 1
        elif char == "\ufffd":
            replacement += 1
        elif category in ("Co", "Cn", "Cf"):
            meaningless += 1
        if char.isalnum():
            alpha += 1
    counted = total - sum(1 for c in text if c.isspace()) or 1
    return {
        "chars": total,
        "alpha_ratio": alpha / counted,
        "replacement_ratio": replacement / counted,
        "control_ratio": control / counted,
        "meaningless_ratio": meaningless / counted,
    }


def _font_flags(doc, page) -> dict:
    """Legacy encoding without ToUnicode, and invisible (type 3) text traces."""
    legacy = 0
    try:
        fonts = page.get_fonts(full=True)
    except Exception:
        fonts = []
    for item in fonts:
        xref = int(item[0]) if item[0] else 0
        name = str(item[3] or "").split("+")[-1].casefold().replace("_", "-")
        if not any(tag in name for tag in ("vni", "tcvn", "vntime")):
            continue
        try:
            kind, _ = doc.xref_get_key(xref, "ToUnicode")
        except (ValueError, RuntimeError):
            kind = "null"
        if kind == "null":
            legacy += 1
    invisible = False
    try:
        trace = page.get_texttrace()
        invisible = bool(trace) and all(t["type"] == 3 for t in trace)
    except Exception:
        invisible = False
    return {"legacy_fonts": legacy, "invisible_text_layer": invisible}


def analyze_page(doc, page, thresholds: Thresholds) -> dict:
    """Compute every metric used by classify_page for one page."""
    rect = page.rect
    width = max(float(rect.width), 1.0)
    height = max(float(rect.height), 1.0)
    area_pt2 = width * height
    try:
        text = page.get_text("text")
    except Exception:
        text = ""
    stats = _char_stats(text)
    fonts = _font_flags(doc, page)

    coverage = 0.0
    images = 0
    try:
        for info in page.get_image_info():
            box = info.get("bbox")
            if not box:
                continue
            images += 1
            import pymupdf
            r = pymupdf.Rect(box) & rect
            if not r.is_empty and not r.is_infinite:
                coverage += r.get_area()
    except Exception:
        pass
    coverage = min(coverage / area_pt2, 1.0)

    drawings = 0
    drawing_items = 0
    try:
        paths = page.get_drawings()
        drawings = len(paths)
        # A single committed shape can hold hundreds of line items; counting
        # paths alone under-reports CAD-like vector pages.
        drawing_items = sum(len(p.get("items", ())) for p in paths)
    except Exception:
        pass

    usable_chars = stats["chars"] - sum(1 for c in text if c.isspace())
    density = usable_chars / (area_pt2 / 1000.0)
    return {
        "page_number": page.number + 1,
        "width_pt": width, "height_pt": height,
        "rotation": int(page.rotation),
        "text": text,
        **stats,
        "density_per_1000pt2": round(density, 2),
        "image_coverage": round(coverage, 4),
        "image_count": images,
        "drawing_count": drawings,
        "drawing_items": drawing_items,
        **fonts,
    }


def classify_page(metrics: dict, thresholds: Thresholds) -> dict:
    """Turn metrics into a page type with a confidence and reason.

    Confidence is "low" when the evidence is mixed; the router may then ask
    the VLM (via layout_analyzer) to confirm the reading.
    """
    t = thresholds
    reasons = []
    damaged = (metrics["replacement_ratio"] > t.replacement_ratio
               or metrics["control_ratio"] > t.control_ratio
               or metrics["meaningless_ratio"] > 0.05)
    legacy = metrics["legacy_fonts"] > 0 and metrics["chars"] >= t.legacy_font_min_chars
    invisible = metrics["invisible_text_layer"]
    text_usable = (metrics["chars"] >= t.min_text_chars and not damaged
                   and metrics["alpha_ratio"] >= t.alpha_ratio
                   and metrics["density_per_1000pt2"] >= t.text_density_min)
    if legacy:
        reasons.append("legacy_font_without_tounicode")
    if invisible:
        reasons.append("invisible_text_layer")
    if damaged:
        reasons.append("damaged_text_layer")

    coverage = metrics["image_coverage"]
    no_text = metrics["chars"] < t.min_text_chars or damaged
    blank = (no_text and coverage < t.blank_coverage
             and metrics["drawing_items"] < t.blank_drawings)
    if blank:
        return {"page_type": BLANK, "confidence": "high",
                "reasons": reasons or ["no_text_no_images_no_drawings"], "metrics": metrics}

    if coverage >= t.image_coverage_scanned:
        # A raster-dominant page keeps its original text layer whenever one
        # exists, even a short or damaged one: scanned vs scanned_with_text_layer
        # is about whether a text layer is present at all.
        layer_chars = sum(1 for c in metrics.get("text", "") if not c.isspace())
        if layer_chars == 0:
            page_type = SCANNED
        elif invisible or damaged or not text_usable:
            page_type = SCANNED_WITH_TEXT_LAYER
        else:
            page_type = HYBRID  # usable text layer plus heavy raster content
        reasons.append(f"image_coverage={coverage:.2f}")
        confidence = "high" if page_type in (SCANNED, SCANNED_WITH_TEXT_LAYER) else "medium"
        return {"page_type": page_type, "confidence": confidence,
                "reasons": reasons, "metrics": metrics}

    if no_text:
        if metrics["drawing_items"] >= t.vector_drawings_dense:
            page_type = VECTOR_DRAWING
            reasons.append(f"drawings={metrics['drawing_items']}")
        elif metrics["image_count"] > 0:
            page_type = IMAGE_BASED
        else:
            page_type = VECTOR_DRAWING if metrics["drawing_items"] >= t.blank_drawings else BLANK
        return {"page_type": page_type,
                "confidence": "high" if page_type != BLANK else "medium",
                "reasons": reasons, "metrics": metrics}

    # Text present.
    if coverage >= t.image_coverage_hybrid:
        return {"page_type": HYBRID, "confidence": "medium",
                "reasons": reasons + [f"image_coverage={coverage:.2f}"], "metrics": metrics}
    if legacy or invisible or damaged:
        # Text exists but the layer is suspicious: keep original text (never
        # discard useful content) while flagging for review downstream.
        return {"page_type": SCANNED_WITH_TEXT_LAYER, "confidence": "medium",
                "reasons": reasons, "metrics": metrics}
    return {"page_type": NATIVE_TEXT, "confidence": "high",
            "reasons": reasons or ["clean_text_layer"], "metrics": metrics}


def classify_unreadable(metrics: dict, error: str) -> dict:
    return {"page_type": UNREADABLE, "confidence": "high",
            "reasons": [f"analysis_error: {error}"[:200]], "metrics": metrics}