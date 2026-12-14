"""Bounded second pass for small Vietnamese drawing annotations."""

from difflib import SequenceMatcher
import re
import subprocess
import unicodedata
import warnings


def plain(text):
    value = unicodedata.normalize("NFD", text.upper().replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in value if c.isalpha())


def suspicious(text):
    words = re.findall(r"[^\W\d_]+", text.upper())
    return any(w in {"NHM", "TRN", "DƯÓI", "LUÓI", "CUÓN"} or
               sum(c in "\u0300\u0301\u0303\u0309\u0323" for c in unicodedata.normalize("NFD", w)) > 1
               for w in words)


def review_lines(tile, readings, tesseract):
    from PIL import Image, ImageOps
    from .ocr_router import Reading

    if "vie" not in tesseract.languages.split("+"):
        return {}
    replacements = {}
    attempts = 0
    for index, reading in enumerate(readings):
        x, y, right, bottom = reading.box
        height = bottom - y
        text = reading.text.strip()
        if (not 0 <= x < right <= tile.width or not 0 <= y < bottom <= tile.height
                or height > 48 or right - x < 2 * height or right - x > 1000
                or not 0.6 <= reading.confidence <= 1 or len(plain(text)) < 5
                or re.search(r"[\d=+/%Ø]", text) or not suspicious(text)):
            continue
        if attempts >= 6:
            break
        attempts += 1
        for scale, lang, inset in ((3, "vie", 0), (4, "vie", 2), (4, tesseract.languages, 0)):
            if inset and height < 14:
                continue
            crop = tile.crop((x + inset, y + inset, right, bottom)).convert("L")
            enlarged = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
            padded = ImageOps.expand(enlarged, 20, fill=255)
            try:
                lines = list(tesseract.read(padded, psm=7, languages=lang, minimum=0))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                warnings.warn(f"OCR second pass: {error}", RuntimeWarning)
                return replacements
            if len(lines) != 1:
                continue
            candidate = lines[0].text.strip(" '\"‘’“”")
            if text.startswith("-") and candidate.startswith("-"):
                candidate = candidate[1:]
            candidate = re.sub(r"\bLƯỚI NHỰA XÉP\b", "LƯỚI NHỰA XẾP", candidate)
            if (tesseract.minimum <= lines[0].confidence <= 1 and not suspicious(candidate)
                    and len(candidate.split()) == len(text.split())
                    and all(c.isalpha() or c.isspace() for c in candidate)
                    and SequenceMatcher(None, plain(text), plain(candidate)).ratio() >= 0.84
                    and re.search(r"[À-ỹ]", candidate)):
                replacements[index] = (Reading(candidate, lines[0].confidence, reading.box), lang)
                break
    return replacements


def vertical_lines(tile, reader, original):
    from PIL import Image
    # Isolate marginal annotations from the dense hatch in the drawing.
    width = round(tile.width / 14)
    if width < 12 or "vie" not in reader.languages.split("+"):
        return
    for offset in (0, tile.width - width):
        strip = tile.crop((offset, 0, offset + width, tile.height))
        with strip.transpose(Image.Transpose.ROTATE_270) as rotated:
            enlarged = rotated.resize((tile.height * 3, width * 3))
            found = list(reader.read(enlarged, psm=11, languages="vie", minimum=0))
        yield from _map_margin(found, offset, tile.height, original)


def _map_margin(found, offset, height, original):
    from .ocr_router import Reading, overlaps

    for item in found:
        x, y, right, bottom = (round(v / 3) for v in item.box)
        box = (offset + y, height - right, offset + bottom, height - x)
        text = item.text.strip(" `")
        if (right - x >= 3 * (bottom - y) and 0.75 <= item.confidence <= 1
                and len(plain(text)) >= 5 and len(text.split()) >= 2
                and all(c.isalpha() or c.isspace() for c in text)
                and not any(overlaps(box, old.box) for old in original)):
            yield Reading(text, item.confidence, box)
