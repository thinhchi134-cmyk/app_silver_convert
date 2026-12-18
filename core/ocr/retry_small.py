"""Retry sparse small photos, keeping coordinates in original pixels."""
from difflib import SequenceMatcher
from PIL import Image, ImageOps
from .line_review import plain


def recover(tile, reader, minimum, valid):
    from .ocr_router import Reading, overlaps

    if max(tile.size) > 480 or len(valid) > 1 or any(len(r.text) >= 5 for r in valid):
        return []
    gray = ImageOps.autocontrast(tile.convert("L"), cutoff=2)
    groups = []
    for index, (angle, scale, source) in enumerate(((90, 3, tile), (270, 3, tile),
                                                   (90, 3, gray), (90, 4, gray),
                                                   (0, 3, tile), (180, 3, gray))):
        size = (tile.width * scale, tile.height * scale)
        method = Image.Resampling.LANCZOS if source is gray else Image.Resampling.BICUBIC
        rotated = source.resize(size, method).rotate(angle, expand=True).convert("RGB")
        for row in reader.read(rotated):
            text = row.text.strip().lstrip("-").strip()
            if not (.76 <= row.confidence <= 1 and len(plain(text)) >= 5
                    and all(c.isalpha() or c.isspace() for c in text)):
                continue
            x, y, u, v = (round(n / scale) for n in row.box)
            box = {90: (tile.width-v, x, tile.width-y, u),
                   270: (y, tile.height-u, v, tile.height-x),
                   0: (x, y, u, v),
                   180: (tile.width-u, tile.height-v, tile.width-x, tile.height-y)}[angle]
            if any(overlaps(box, old.box) for old in valid):
                continue
            entry = (index, Reading(text, row.confidence, box))
            for group in groups:
                if overlaps(group[0][1].box, box):
                    group.append(entry)
                    break
            else:
                groups.append([entry])
    results = []
    for group in groups:
        best = max((r for _, r in group), key=lambda r: r.confidence)
        if best.confidence < minimum:
            continue
        candidates = []
        for _, row in group:
            key = plain(row.text)
            votes = {i for i, r in group if plain(r.text) == key}
            if len(votes) < 2:
                continue
            # Only recover one missing letter corroborated at both contrast scales.
            if key != plain(best.text):
                if (not {2, 3} <= votes or len(key) != len(plain(best.text)) + 1
                        or SequenceMatcher(None, key, plain(best.text)).ratio() < .95
                        or len(row.text.split()) != len(best.text.split()) or minimum > .85):
                    continue
            candidates.append((len(key), len(votes), row.confidence, row))
        if candidates:
            chosen = max(candidates, key=lambda item: item[:3])[-1]
            results.append((chosen, best))
    return results
