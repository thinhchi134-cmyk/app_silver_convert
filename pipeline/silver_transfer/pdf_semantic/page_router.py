"""Per-page routing between the legacy text pipeline and VLM extraction.

Scanned pages go to PDF Semantic Extraction; native text pages keep the
existing reader; text layers of scanned pages are preserved as context and
searchable chunks instead of being discarded (spec sections 3, 4).
"""
from __future__ import annotations

from .config import (NATIVE_TEXT, SCANNED, SCANNED_WITH_TEXT_LAYER, VECTOR_DRAWING,
                     HYBRID, IMAGE_BASED, BLANK, UNREADABLE)

# Layout types (VLM) that mean "this page is really a text page".
TEXT_LAYOUTS = {"text", "table_of_contents", "separator"}
# Layout types that need semantic (VLM) reading.
SEMANTIC_LAYOUTS = {"cover", "table", "drawing", "photo", "chart", "diagram",
                    "signature", "appendix", "mixed", "blank", "unreadable"}


def route(page_type: str, confidence: str, vlm_layout_type: str | None = None) -> dict:
    """Decide how one page is processed.

    Returns {"semantic": bool, "native_text": bool, "state": str|None,
             "needs_review": bool}.
    """
    if page_type == BLANK:
        return {"semantic": False, "native_text": False, "state": "SKIPPED_BLANK",
                "needs_review": False}
    if page_type == UNREADABLE:
        return {"semantic": False, "native_text": False, "state": "FAILED",
                "needs_review": True}
    if vlm_layout_type:
        if vlm_layout_type in TEXT_LAYOUTS:
            # Algorithm said scan-like but the VLM sees a real text page.
            return {"semantic": False, "native_text": True, "state": None,
                    "needs_review": False}
        if vlm_layout_type in SEMANTIC_LAYOUTS and vlm_layout_type != "blank":
            return {"semantic": True, "native_text": page_type != SCANNED,
                    "state": None, "needs_review": False}
    if page_type == NATIVE_TEXT:
        return {"semantic": False, "native_text": True, "state": None,
                "needs_review": confidence != "high"}
    if page_type in (SCANNED, IMAGE_BASED):
        return {"semantic": True, "native_text": False, "state": None,
                "needs_review": False}
    if page_type in (SCANNED_WITH_TEXT_LAYER, HYBRID):
        # Keep the original text layer: it is useful context and searchable,
        # but flagged because it may be OCR garbage.
        return {"semantic": True, "native_text": True, "state": None,
                "needs_review": page_type == SCANNED_WITH_TEXT_LAYER}
    if page_type == VECTOR_DRAWING:
        # Vector drawings are not scans: the existing reader keeps their text;
        # no VLM call by default.
        return {"semantic": False, "native_text": True, "state": None,
                "needs_review": False}
    return {"semantic": True, "native_text": True, "state": None, "needs_review": True}