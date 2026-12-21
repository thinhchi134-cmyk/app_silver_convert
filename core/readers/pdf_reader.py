"""PDF/XPS text extraction with legacy-font detection and OCR fallback."""

from __future__ import annotations

import unicodedata
import re

from .base_reader import chunk


def read_xps(path, ext, ocr):
    return read(path, ext, ocr, filetype="xps")


def _font_inventory(doc, page) -> list[dict]:
    fonts: list[dict] = []
    for item in page.get_fonts(full=True):
        xref, _extension, subtype, basefont, resource_name, encoding = item[:6]
        name = str(basefont or "").split("+")[-1]
        try:
            to_unicode_type, _value = doc.xref_get_key(int(xref), "ToUnicode")
            has_to_unicode = to_unicode_type != "null"
        except (ValueError, RuntimeError):
            has_to_unicode = False
        normalized = name.casefold().replace("_", "-")
        legacy_encoding = None
        if "vni" in normalized:
            legacy_encoding = "vni"
        elif "tcvn" in normalized or "vntime" in normalized:
            legacy_encoding = "tcvn3"
        fonts.append({
            "name": name,
            "resource": str(resource_name or ""),
            "subtype": str(subtype or ""),
            "pdf_encoding": str(encoding or ""),
            "has_to_unicode": has_to_unicode,
            "legacy_encoding": legacy_encoding,
            "xref": int(xref),
        })
    return fonts


def _text_issues(text: str, fonts: list[dict]) -> list[str]:
    issues: list[str] = []
    if text:
        bad_controls = sum(
            unicodedata.category(char) == "Cc" and char not in "\t\n\r\f"
            for char in text
        )
        if bad_controls:
            issues.append("control_characters")
        if "\ufffd" in text:
            issues.append("replacement_character")
    if any(font["legacy_encoding"] and not font["has_to_unicode"] for font in fonts):
        issues.append("legacy_font_without_to_unicode")
    return issues


def _ocr_candidate(ocr, page, page_number: int, embedded_text: str, fonts: list[dict]):
    if ocr is None:
        return None, None
    results = []
    failure = "OCR returned no text."
    method = "ocr_fallback_legacy_font" if embedded_text else "ocr_scan"
    retry = getattr(ocr, "pdf_image_retry", None)
    large_scan = retry and not embedded_text and max(page.rect.width,page.rect.height)>2600
    for read in ((retry, ocr.pdf_page) if large_scan else (ocr.pdf_page, retry)):
        if read is None:
            continue
        try:
            found = [item for item in read(page) if isinstance(item.get("content"), str) and item["content"].strip()]
        except Exception as error:
            if not results:
                failure = f"{type(error).__name__}: {error}"
            continue
        if sum(len(z["content"]) for z in found) > sum(len(z["content"]) for z in results):
            results = found
            if read != ocr.pdf_page:
                method = "ocr_image_retry"
        if sum(c.isalpha() for z in results for c in z["content"]) >= 24:
            break
    if not results:
        return None, failure
    results.sort(key=lambda item: (
        (item.get("provenance") or {}).get("bbox", (0, 0, 0, 0))[1],
        (item.get("provenance") or {}).get("bbox", (0, 0, 0, 0))[0],
    ))
    candidate = "\n".join(item["content"].strip() for item in results)
    if embedded_text and len(results) >= 8 and sum(
            len(item["content"].strip()) <= 4 for item in results) > .55 * len(results) and not any(
            len(word) >= 5 and word.isalpha() for word in candidate.split()):
        return None, "Fragmented OCR, numeric content cannot be verified."
    alpha_count = sum(char.isalpha() for char in candidate)
    bad_controls = sum(
        unicodedata.category(char) == "Cc" and char not in "\t\n\r\f"
        for char in candidate
    )
    minimum_chars = min(80, max(24, int(len(embedded_text.strip()) * 0.08)))
    if len(candidate.strip()) < minimum_chars or alpha_count < 10 or bad_controls:
        return None, "OCR text did not pass the minimum quality checks."

    for index, item in enumerate(results):
        item["chunk_no"] = 0  # assigned by read() after page routing
        provenance = item.setdefault("provenance", {})
        if re.search(r"(?<!\d)(?:\d{1,2}\s*[/.-]\s*){1,2}(?:19|20)\d{2}\b", item["content"]):
            provenance.update(needs_review=True, pdf_review_reason="verify_date_against_page")
        provenance.update({
            "pdf_text_method": method,
            "pdf_font_info": fonts,
            "pdf_embedded_text_raw": embedded_text if index == 0 else None,
            "pdf_page_ocr_chunks": len(results),
        })
        item["page_number"] = page_number
    return results, None


def _merge_native(page, recovered, candidates):
    import pymupdf
    from core.ocr.ocr_router import PDF_SCALE, overlaps
    lines, fixed, missing = recovered
    native = []
    for box, value in lines:
        rect = pymupdf.Rect(box) * page.rotation_matrix
        bounds = tuple(round(x*PDF_SCALE) for x in rect)
        native.append({"page_number": page.number+1, "section_title":"PDF text",
                       "content":value, "provenance":{"stage":"pdf_text", "pdf_text_method":"font_recovery",
                       "bbox":bounds, "coordinate_space":"pdf_pixels_216dpi",
                       "needs_review":True, "unresolved_glyphs":value.count("�")}})
    supplement = []
    for item in candidates:
        meta = item["provenance"]
        box = meta.get("bbox")
        if not box or meta.get("coordinate_space") != "pdf_pixels_216dpi":
            continue
        if not any(overlaps(box,z["provenance"]["bbox"]) for z in native):
            supplement.append(item)
    return native + supplement


def _hybrid_images(page, read_region, errors):
    """Supplement native text with OCR from visible raster placements only."""
    import pymupdf
    from core.ocr.ocr_router import PDF_SCALE, overlaps

    rotation = page.rotation_matrix
    clips = {}
    for info in page.get_image_info():
        rect = (pymupdf.Rect(info["bbox"]) * rotation) & page.rect
        if not rect.is_empty and not rect.is_infinite:
            clips[tuple(rect)] = rect
    if not clips:
        return []
    native = [(pymupdf.Rect(w[:4]) * rotation) * PDF_SCALE
              for w in page.get_text("words") if w[4].strip()]
    candidates = []
    for clip in clips.values():
        try:
            rows = read_region(page, clip)
        except Exception as exc:
            errors.append(f"page {page.number+1} image {tuple(clip)}: {type(exc).__name__}: {exc}")
            continue
        for row in rows:
            meta = row["provenance"]
            box = pymupdf.Rect(meta["bbox"])
            if box.is_empty or not row["content"].strip():
                continue
            # A word touching one end of a long new label must not hide the label.
            covered = sum((word & box).get_area() for word in native if word.intersects(box))
            if covered >= 0.5 * box.get_area():
                continue
            meta.update(pdf_text_method="ocr_image_region", pdf_image_rect_points=tuple(clip))
            candidates.append(row)

    def bounds(row):
        return row["provenance"]["bbox"]

    def normalized(row):
        return "".join(unicodedata.normalize("NFC", row["content"]).casefold().split())

    kept = []
    for row in sorted(candidates, key=lambda r: -len(normalized(r))):
        if any(overlaps(bounds(row), bounds(other)) and normalized(row) in normalized(other)
               for other in kept):
            continue
        kept.append(row)
    # Slight differences in detected tops must not reorder words on one line.
    lines = []
    for row in sorted(kept, key=lambda r: bounds(r)[1]):
        _, top, _, bottom = bounds(row)
        if not lines or top >= lines[-1][0]:
            lines.append([bottom, []])
        lines[-1][0] = min(lines[-1][0], bottom)
        lines[-1][1].append(row)
    return [row for _, line in lines for row in sorted(line, key=lambda r: bounds(r)[0])]


def read(path, ext, ocr, *, filetype=None):
    chunks = []
    import pymupdf

    scanned_pages = 0
    fallback_pages = 0
    hybrid_pages = 0
    read_region = getattr(ocr, "pdf_region", None) if filetype is None else None
    unresolved_pages = 0
    errors: list[str] = []
    with pymupdf.open(path, filetype=filetype) as doc:
        page_count = len(doc)
        for index, page in enumerate(doc):
            page_number = index + 1
            text = page.get_text("text")
            fonts = _font_inventory(doc, page)
            issues = _text_issues(text, fonts)
            if text.strip() and filetype is None:
                if "�" in page.get_text("text",flags=0) and "replacement_character" not in issues:
                    issues.append("missing_unicode_map")
                if page.get_images() and len(text)<20000:
                    trace = page.get_texttrace()
                    if trace and all(t["type"] == 3 for t in trace):
                        issues.append("invisible_text_layer")
            # Missing ToUnicode is a strong diagnostic, but the correction
            # pipeline can apply a verified VNI/TCVN map from the font name.
            # OCR only when extracted characters are visibly damaged.
            requires_ocr = any(
                issue in issues for issue in ("control_characters", "replacement_character",
                                              "missing_unicode_map", "invisible_text_layer")
            )

            if text.strip() and requires_ocr:
                if "invisible_text_layer" in issues:
                    errors.append(f"page {page_number}: invisible text layer requires verification")
                elif filetype is None:
                    from .pdf_glyphs import recover
                    recovered = recover(page, fonts)
                    if recovered and recovered[1] and (recovered[1] > recovered[2]*2 or
                            (recovered[1] >= 10 and recovered[2] < .03*len(text))):
                        supplemental = []
                        if len(recovered[0]) < 60:
                            supplemental, _ = _ocr_candidate(ocr,page,page_number,text,fonts)
                        for item in _merge_native(page,recovered,supplemental or []):
                            item["chunk_no"] = len(chunks)+1
                            chunks.append(item)
                        errors.append(f"page {page_number}: font recovery, {recovered[2]} unresolved glyphs")
                        continue
                    if "missing_unicode_map" in issues and not any(
                            issue in issues for issue in ("control_characters","replacement_character")):
                        unresolved_pages += 1
                        requires_ocr = False
            if text.strip() and requires_ocr:
                ocr_chunks, ocr_error = _ocr_candidate(ocr, page, page_number, text, fonts)
                if ocr_chunks:
                    for item in ocr_chunks:
                        item["chunk_no"] = len(chunks) + 1
                        chunks.append(item)
                    fallback_pages += 1
                    continue
                unresolved_pages += 1
                if ocr_error:
                    errors.append(f"page {page_number}: {ocr_error}")
                    if "invisible_text_layer" in issues and "Fragmented OCR" in ocr_error:
                        continue

            if text.strip():
                result = chunk(
                    len(chunks) + 1,
                    text,
                    "XPS sheet text" if filetype == "xps" else "PDF text",
                )
                result["page_number"] = page_number
                if fonts or issues:
                    legacy_encodings = {
                        font["legacy_encoding"] for font in fonts
                        if font["legacy_encoding"] and not font["has_to_unicode"]
                    }
                    provenance = {
                        "stage": "pdf_text",
                        "pdf_text_method": "embedded_text_unmapped" if issues else "embedded_text",
                        "pdf_font_info": fonts,
                        "pdf_text_issues": issues,
                    }
                    if len(legacy_encodings) == 1 and all(f["legacy_encoding"] for f in fonts) and not any(
                        issue in issues for issue in ("control_characters", "replacement_character")
                    ):
                        provenance["verified_encoding"] = next(iter(legacy_encodings))
                    result["provenance"] = provenance
                chunks.append(result)
                if callable(read_region) and not requires_ocr:
                    try:
                        extra = _hybrid_images(page, read_region, errors)
                    except Exception as exc:
                        errors.append(f"page {page_number} hybrid OCR: {type(exc).__name__}: {exc}")
                        continue
                    if extra:
                        hybrid_pages += 1
                    for item in extra:
                        item["chunk_no"] = len(chunks) + 1
                        chunks.append(item)
            else:
                scanned_pages += 1
                if ocr is not None:
                    ocr_chunks, ocr_error = _ocr_candidate(ocr, page, page_number, "", fonts)
                    if ocr_chunks:
                        for item in ocr_chunks:
                            item["chunk_no"] = len(chunks) + 1
                            chunks.append(item)
                        fallback_pages += 1
                    elif ocr_error:
                        errors.append(f"page {page_number}: {ocr_error}")

    notes = []
    if hybrid_pages:
        notes.append(f"Hybrid image OCR used on {hybrid_pages} page(s)")
    if scanned_pages:
        notes.append(f"{scanned_pages} page(s) had no embedded text")
    if fallback_pages:
        notes.append(f"OCR fallback used on {fallback_pages} page(s)")
    if unresolved_pages:
        notes.append(f"legacy or damaged text remains unresolved on {unresolved_pages} page(s)")
    if errors:
        notes.append("OCR notes: " + " | ".join(errors[:8]))
    detail = "; ".join(notes)

    partial = bool(scanned_pages or fallback_pages or hybrid_pages or unresolved_pages or errors)
    if not chunks:
        return chunks, page_count, detail, "METADATA_ONLY", False
    return chunks, page_count, detail, "PARTIAL" if partial else "SUCCESS", not partial
