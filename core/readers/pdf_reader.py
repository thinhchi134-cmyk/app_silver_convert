"""PDF/XPS text extraction with legacy-font detection and OCR fallback."""

from __future__ import annotations

import unicodedata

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
    try:
        results = ocr.pdf_page(page)
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"
    results = [item for item in results if isinstance(item.get("content"), str) and item["content"].strip()]
    if not results:
        return None, "OCR returned no text."
    results.sort(key=lambda item: (
        (item.get("provenance") or {}).get("bbox", (0, 0, 0, 0))[1],
        (item.get("provenance") or {}).get("bbox", (0, 0, 0, 0))[0],
    ))
    candidate = "\n".join(item["content"].strip() for item in results)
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
        provenance.update({
            "pdf_text_method": "ocr_fallback_legacy_font",
            "pdf_font_info": fonts,
            "pdf_embedded_text_raw": embedded_text if index == 0 else None,
            "pdf_page_ocr_chunks": len(results),
        })
        item["page_number"] = page_number
    return results, None


def read(path, ext, ocr, *, filetype=None):
    chunks = []
    import pymupdf

    scanned_pages = 0
    fallback_pages = 0
    unresolved_pages = 0
    errors: list[str] = []
    with pymupdf.open(path, filetype=filetype) as doc:
        page_count = len(doc)
        for index, page in enumerate(doc):
            page_number = index + 1
            text = page.get_text("text")
            fonts = _font_inventory(doc, page)
            issues = _text_issues(text, fonts)
            # Missing ToUnicode is a strong diagnostic, but the correction
            # pipeline can apply a verified VNI/TCVN map from the font name.
            # OCR only when extracted characters are visibly damaged.
            requires_ocr = any(
                issue in issues for issue in ("control_characters", "replacement_character")
            )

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
                    if len(legacy_encodings) == 1 and not any(
                        issue in issues for issue in ("control_characters", "replacement_character")
                    ):
                        provenance["verified_encoding"] = next(iter(legacy_encodings))
                    result["provenance"] = provenance
                chunks.append(result)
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
    if scanned_pages:
        notes.append(f"{scanned_pages} page(s) had no embedded text")
    if fallback_pages:
        notes.append(f"OCR fallback used on {fallback_pages} page(s)")
    if unresolved_pages:
        notes.append(f"legacy or damaged text remains unresolved on {unresolved_pages} page(s)")
    if errors:
        notes.append("OCR notes: " + " | ".join(errors[:8]))
    detail = "; ".join(notes)

    partial = bool(scanned_pages or fallback_pages or unresolved_pages or errors)
    if not chunks:
        return chunks, page_count, detail, "METADATA_ONLY", False
    return chunks, page_count, detail, "PARTIAL" if partial else "SUCCESS", not partial
