"""Supplement sparse AERO results on scanned, single-column correspondence."""

import hashlib
from difflib import SequenceMatcher
from core.processing.unicode_normalizer import without_accents


def _overlap(a, b):
    """Horizontal and vertical coverage of the smaller extent."""
    def axis(i):
        span = min(a[i + 2] - a[i], b[i + 2] - b[i])
        return max(0, min(a[i + 2], b[i + 2]) - max(a[i], b[i])) / max(1, span)
    return axis(0), axis(1)


def _document(lines, width):
    # Require a paragraph of long, high-confidence lines at a common margin.
    run = 0
    previous = None
    for line in lines:
        x, y, right, bottom = line.box
        if (line.confidence < .80 or right - x < .45 * width
                or sum(w.isalpha() for w in line.text.split()) < 6):
            run = 0
            continue
        adjacent = (previous and abs(x - previous[0]) < .06 * width
                    and 0 < y - previous[1] < 4 * (bottom - y))
        run = run + 1 if adjacent else 1
        previous = line.box
        if run >= 3:
            return True
    return False


def _match(box, other):
    x, y = _overlap(box, other)
    return x >= .7 and y >= .65


def _compare_line(line, other, check=None):
    """Only substitute close prose readings. Never rewrite technical values."""
    import re
    base = line.text.strip()
    alt = other.text.strip()
    if not alt or not (.85 <= (other.confidence or 0) <= 1) or line.confidence < .65:
        return None
    if base == alt:
        return "verified", base
    if any(c.isdigit() for c in base + alt + (check.text if check else "")):
        return None
    def words(s):
        return re.findall(r"\w+|[^\w\s]", without_accents(s).casefold())
    a, b = words(base), words(alt)
    if len(b) < 3:
        return None
    if (a == b or (check and check.confidence >= .85 and words(check.text) == b
                   and SequenceMatcher(None, a, b).ratio() >= .85)):
        if check and check.confidence >= .85:
            first, second, third = base.split(), check.text.split(), alt.split()
            if len(first) == len(second) == len(third):
                alt = " ".join(x if x == y and not x.isascii() and words(x) == words(z) else z
                               for x, y, z in zip(first, second, third))
        return "accepted", alt
    return None


def _viet_line(ocr, image, line):
    import warnings
    if not hasattr(ocr, "_scan_viet"):
        ocr._scan_viet = None
        try:
            from core.aero.compat import _routing_adapters
            model = _routing_adapters()["vietocr_rec"]
            model.initialize()
            ocr._scan_viet = model
        except Exception as exc:
            warnings.warn(f"Scan VietOCR unavailable: {exc}", RuntimeWarning)
    if ocr._scan_viet is None:
        return None
    try:
        import numpy as np
        from core.aero.recognizers.rec_adapters import RecInput
        x, y, r, b = line.box
        crop = image.crop((max(0,x-5), max(0,y-5), min(image.width,r+5), min(image.height,b+5)))
        return ocr._scan_viet.recognize(RecInput(key=str(line.box), array=np.asarray(crop)))
    except Exception as exc:
        warnings.warn(f"Scan VietOCR crop failed: {exc}", RuntimeWarning)
        return None


def supplement_scan(page, rows, ocr, *, fast=False):
    from PIL import Image
    import pymupdf
    from core.ocr.tesseract_engine import TesseractReader, find_tesseract

    exe = find_tesseract()
    if not exe:
        return None
    reader = TesseractReader(exe, "vie+eng")

    def scan(scale, languages):
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False,
                              colorspace=pymupdf.csRGB)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return image, list(reader.read(image, minimum=0, languages=languages))

    image, lines = scan(3, "vie+eng")
    if not lines or (not fast and not _document(lines, page.rect.width * 3)):
        return None
    # Two renders from one engine are a stability check, not independent votes.
    checks = [(tuple(v * .75 for v in line.box), line) for line in scan(4, "vie")[1]]
    output = []
    consumed = set()
    for i, line in enumerate(lines):
        box = line.box
        matched = []
        for j, row in enumerate(rows):
            meta = row.get("provenance") or {}
            bounds = meta.get("bbox")
            if (j not in consumed and bounds and meta.get("aero")
                    and meta.get("coordinate_space") == "pdf_pixels_216dpi"
                    and _match(box, bounds)):
                matched.append((j, row))
        # Keep independently confirmed text. A wide line may span two columns.
        if any(row["provenance"]["aero"]["state"] in ("verified", "accepted")
               for _, row in matched):
            continue
        check = max((item for bounds, item in checks if _match(box, bounds)),
                    key=lambda item: SequenceMatcher(None, line.text, item.text).ratio(),
                    default=None)
        text = line.text
        crop_match = any(row["content"].strip() == text.strip()
                         and (row["provenance"].get("confidence") or 0) >= .90
                         and row["provenance"]["aero"]["state"] == "searchable"
                         for _, row in matched)
        stable = (line.confidence >= .90 and (
            (check and check.confidence >= .90
             and SequenceMatcher(None, text, check.text).ratio() >= .96
             and [c for c in text if c.isdigit()] == [c for c in check.text if c.isdigit()])
            or (crop_match and (not check or check.text == text or
                                (not any(c.isdigit() for c in text) and check.confidence < .80)))))
        state = "accepted" if stable else "searchable" if line.confidence >= .80 else "unresolved"
        if not stable and any(row["provenance"]["aero"]["state"] == "searchable"
                              for _, row in matched):
            continue
        candidates = [dict(text=item.text, confidence=item.confidence, engine="tesseract_rec",
                           dpi=dpi) for item, dpi in ((line, 216), (check, 288)) if item]
        for j, row in matched:
            consumed.add(j)
            decision = row["provenance"]["aero"].get("decision") or {}
            candidates.extend(decision.get("candidates", ()))
        reason = "document_stable" if stable else "document_line"
        model, confidence = reader.name, line.confidence
        if (fast and not any(c.isdigit() for c in text + (check.text if check else ""))
                and sum(w.isalpha() for w in text.split()) >= 3
                and (not stable or check is None or text != check.text)):
            alt = _viet_line(ocr, image, line)
            if alt and alt.text:
                candidates.append(dict(text=alt.text, confidence=alt.confidence,
                                       engine="vietocr_rec", dpi=216))
                choice = _compare_line(line, alt, check)
                if choice:
                    state, text = choice
                    model = "vietocr_rec" if text == alt.text else "tesseract+vietocr"
                    confidence = min(line.confidence, alt.confidence)
                    reason = "scan_agreement" if state == "verified" else "scan_accents"
        decision = dict(state=state, reason=reason,
                        candidates=candidates)
        aero = dict(state=state, region=f"document:{page.number + 1}:{i}",
                    content_hash=hashlib.sha256(text.encode()).hexdigest(), decision=decision)
        meta = dict(stage="ocr", model=model, bbox=box, confidence=confidence,
                    coordinate_space="pdf_pixels_216dpi", pdf_render_scale=3, aero=aero)
        chunk = dict(content=text, section_title="OCR", provenance=meta)
        if getattr(ocr, "no_marks", False):
            chunk["content_no_marks"] = without_accents(text)
        output.append(chunk)
    output.extend(row for j, row in enumerate(rows) if j not in consumed)
    if fast:
        final = " ".join(row["content"] for row in output
                         if row["provenance"]["aero"]["state"] in ("accepted", "verified"))
        total = sum(len(row["content"]) for row in output)
        if len(final.strip()) < max(24, .5 * total) or sum(c.isalpha() for c in final) < 10:
            return None
    return output
