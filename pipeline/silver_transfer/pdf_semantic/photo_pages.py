"""Photo-region captions reusing the v11 image pipeline (prompt #8).

Scanned pages whose layout analysis finds construction-photo regions get the
SAME treatment as standalone site photos: the shared observation pipeline
(`image_observations.describe` + `construction_phase.render_caption`) writes
visual observations, a construction-phase inference and a Vietnamese caption.
The PDF pipeline never re-implements any of that — it only crops the region,
calls the shared code and stores the result as page-scope facts.

Degraded mode: any failure (missing encoders, VLM error, bad bbox) skips the
region; photo captions are an enhancement and never fail page extraction.
Phase inference comes only from visual evidence — dates, equipment counts and
photographers are never guessed from PDF metadata.
"""
from __future__ import annotations

PHOTO_REGION_TYPES = {"construction_photo", "illustration", "photo", "image",
                      "site_photo", "progress_photo"}


def caption_photo_regions(doc, page_number: int, regions: list | None, *,
                          model: str, reviewer: str = "", dpi: int = 144,
                          context_hints: str = "") -> list[dict]:
    """Describe construction-photo regions of one page via the image pipeline.

    Returns [{"region", "bbox", "caption", "phase", "category"}]; entries are
    skipped (never raised) when the shared pipeline cannot read the crop.
    """
    if not regions:
        return []
    try:
        from ..image_observations import describe
        from ..construction_phase import render_caption
        from .renderer import render_clip
    except Exception:
        return []  # image pipeline not importable in this deployment
    results = []
    for region in regions:
        region_type = str(region.get("region_type") or "")
        if region_type not in PHOTO_REGION_TYPES:
            continue
        bbox = region.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        try:
            page = doc.load_page(page_number - 1)
            rect = page.rect
            points = [float(bbox[0]) * rect.width, float(bbox[1]) * rect.height,
                      float(bbox[2]) * rect.width, float(bbox[3]) * rect.height]
            if points[2] <= points[0] or points[3] <= points[1]:
                continue
            image = render_clip(doc, page_number, points, dpi)
            row = describe(image, model, reviewer or model,
                           context_hints=context_hints or None)
            work = row.get("work_inference")
            work = work if isinstance(work, dict) else None
            caption = render_caption(row.get("visual_sentences") or [], work)
            results.append({"region": region_type, "bbox": points,
                            "caption": caption,
                            "phase": (work or {}).get("phase") or "",
                            "category": row.get("category", "")})
        except Exception:
            continue  # degraded mode: one unreadable crop never kills the page
    return results