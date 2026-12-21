"""Conservative, per-image suppression of overlapping OCR readings."""
import math
import re
import unicodedata


def _key(text):
    text = unicodedata.normalize("NFC", text).replace("⁄", "/").replace("∕", "/")
    text = re.sub(r"(?<=\d)\s*[×x]\s*(?=\d)", "x", text)
    text = re.sub(r"\s*/\s*", "/", " ".join(text.split()))
    return re.sub(r"(?<=[A-Za-z]) (?=\d+/\d+\b)", "", text)


def _plain(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def _same_region(a, b, text, other):
    w, h = a[2]-a[0], a[3]-a[1]
    u, v = b[2]-b[0], b[3]-b[1]
    dx = min(a[2], b[2])-max(a[0], b[0])
    dy = min(a[3], b[3])-max(a[1], b[1])
    if dx <= 0 or dy <= 0:
        return False
    overlap = dx*dy / min(w*h, u*v)
    if overlap < .72:
        return False
    if text == other:
        return True
    if overlap < .85:
        return False
    if len(text) >= 5 and _plain(text) == _plain(other):
        return True
    # A tight crop may contain only the last digits of a dimension or one
    # word from a longer line. Never drop a sign, decimal or unit by matching
    # arbitrary substrings of technical codes.
    if len(text) <= len(other):
        return False
    numeric = text.isdecimal() and other.isdecimal() and len(other) >= 3
    if numeric:
        if not (text.endswith(other) or text.startswith(other)):
            return False
    elif not (other.isalpha() and len(other) >= 4 and _plain(other) in _plain(text).split()):
        return False
    vertical = h > w
    extent, short = (h, v) if vertical else (w, u)
    return short <= .85*extent and u*v < w*h and abs(short/extent - len(other)/len(text)) <= .24


def suppress_duplicates(rows, minimum=0.0):
    """Choose a representative without extending matches through a chain of boxes."""
    boxes, keys, neighbors = {}, {}, {}
    for i, row in enumerate(rows):
        b = row.get("bbox")
        if (b is not None and len(b) == 4 and all(math.isfinite(x) for x in b)
                and b[2] > b[0] and b[3] > b[1]):
            boxes[i] = b
            keys[i] = _key(row["text"])
            neighbors[i] = []
    active = []
    for i in sorted(boxes, key=lambda k: boxes[k][0]):
        b = boxes[i]
        active = [j for j in active if boxes[j][2] > b[0]]
        for j in active:
            a = boxes[j]
            if a[1] < b[3] and b[1] < a[3]:
                neighbors[i].append(j)
                neighbors[j].append(i)
        active.append(i)

    def rank(i):
        row = rows[i]
        score = row.get("confidence_raw")
        decision = (row.get("provenance") or {}).get("decision") or {}
        return (decision.get("state") in {"accepted", "verified"},
                score is None or score >= minimum, len(keys[i]),
                row.get("state") == "verified", score or 0, -i)

    selected = dict(enumerate(rows))
    consumed = set()
    for i in sorted(boxes, key=rank, reverse=True):
        if i in consumed:
            continue
        group = [i]
        for j in neighbors[i]:
            if j in consumed or not _same_region(boxes[i], boxes[j], keys[i], keys[j]):
                continue
            group.append(j)
        consumed.update(group)
        if len(group) > 1:
            for j in group:
                del selected[j]
                if j != i:
                    rows[i]["provenance"].setdefault("duplicates", []).append(dict(rows[j]))
            selected[min(group)] = rows[i]
    return [selected[i] for i in sorted(selected)]
