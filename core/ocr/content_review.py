"""Recheck visually ambiguous lines without replacing numbers or guessing names."""
import math
import re
from difflib import SequenceMatcher

from PIL import ImageOps

from .line_review import plain


def accent_vote(crop, text, engine):
    """Check isolated words using foreground-only crops. Never change base letters."""
    import cv2 as cv
    import numpy as np
    from PIL import Image
    import unicodedata

    gray = np.asarray(crop.convert("L"))
    _, mask = cv.threshold(gray, 0, 255, cv.THRESH_OTSU | cv.THRESH_BINARY_INV)
    if mask.mean() > 127:
        mask = 255 - mask
    x, y, w, h = cv.boundingRect(mask)
    if h < 12 or w < 12 or w > h * 10:
        return None
    tight = Image.fromarray(255 - mask[y:y+h, x:x+w])
    votes = []
    for height in (40, 64, 88):
        line = ImageOps.expand(tight.resize((round(w*height/h),height)),15,fill=255)
        found = list(engine.read(line, psm=7, languages="vie", minimum=0))
        if len(found) != 1 or not .88 <= found[0].confidence <= 1:
            return None
        candidate = unicodedata.normalize("NFC", found[0].text.strip())
        if (candidate == text or not candidate.isalpha() or not candidate.isupper()
                or plain(candidate) != plain(text) or len(candidate) != len(text)
                or any(a != b and (plain(a) not in "AEIOUY" or b.isascii())
                       for a,b in zip(text,candidate))
                or (votes and candidate != votes[0].text)):
            return None
        votes.append(found[0])
    return candidate, min(v.confidence for v in votes)


def _tilted(crop, target, rec):
    import numpy as np

    crop = crop.convert("RGB")
    image = crop.resize((crop.width * 4, crop.height * 4))
    angle = round(math.degrees(math.atan2(crop.height, crop.width)))
    votes = []
    for sign in (-1, 1):
        for delta in (6, 4, 8):
            g = image.rotate(sign * (angle - delta), expand=True, fillcolor="white")
            w, h = g.size
            strips = [g.crop((w*.07, h*(.5-r), w*.93, h*(.5+r))) for r in (.06, .08, .1)]
            scores = [float(v["rec_score"]) for v in rec([np.asarray(s)[:, :, ::-1].copy() for s in strips])
                      if v["rec_text"].strip() == target and v["rec_score"] >= .82]
            if scores:
                votes.append(max(scores))
            if len(votes) >= 2 and max(votes) >= .85:
                return min(votes)


def review_content(image, rows, reader, tess):
    from .vietnamese_retry import replace

    result = list(rows)
    pipe = getattr(getattr(reader, "model", None), "paddlex_pipeline", None)
    rec = getattr(getattr(pipe, "_pipeline", None), "text_rec_model", None)
    attempts = 0
    short_attempts = 0
    vietnamese = tess and "vie" in tess.languages.split("+") and any(
        re.search(r"[À-ỹ]", r["content"]) for r in rows)
    for i, row in enumerate(rows):
        text = row["content"]
        box = row["provenance"]["bbox"]
        x,y,u,v = box
        if (vietnamese and short_attempts < 5 and 3 <= len(text) <= 4 and text.isupper()
                and text.isalpha() and any(c in plain(text) for c in "AEIOUY")
                and 16 <= v-y <= 320 and v-y < u-x <= 900 and "ocr_retry" not in row["provenance"]):
            short_attempts += 1
            vote = accent_vote(image.crop(box), text, tess)
            if vote:
                result[i] = replace(row, *vote, "accent_consensus")
        if attempts >= 6 or not 5 <= len(text) <= 80 or re.search(r"[\d@/]", text):
            continue
        if rec is not None and len(rows) <= 8 and 24 <= v-y <= u-x <= 350 and v-y > .4*(u-x):
            for other in rows:
                target = other["content"]
                if (target == text or not re.fullmatch(r"[A-Z ]{10,}", target)
                        or SequenceMatcher(None, text, target).ratio() < .82):
                    continue
                attempts += 1
                score = _tilted(image.crop(box), target, rec)
                if score:
                    updated = replace(row, target, score, "tilted_consensus")
                    updated["provenance"]["model"] = reader.name
                    result[i] = updated
                break
        if (not tess or "vie" not in tess.languages.split("+") or not 8 <= v-y <= 160
                or not 2*(v-y) < u-x <= 1600 or "ocr_retry" in row["provenance"]
                or not re.search(r"\b[A-ZĐ]{2,4}\b", text)
                or not re.search(r"[^\x00-\x7F]", text)):
            continue
        attempts += 1
        crop = image.crop(box).convert("L")
        for height in (48, 80):
            w = round(crop.width*height/crop.height)
            if w > 3000:
                continue
            enlarged = ImageOps.expand(crop.resize((w,height)),15,fill=255)
            lines = list(tess.read(enlarged, psm=7, languages="vie", minimum=0))
            if len(lines) != 1 or lines[0].confidence < .88:
                continue
            candidate = lines[0].text.strip(" '‘’")
            if (len(candidate.split()) != len(text.split()) or len(candidate) <= len(text)
                    or not all(c.isalpha() or c.isspace() for c in candidate)):
                continue
            # Allow lost vowels only. Keep every intact word and its original accents.
            pairs = list(zip(text.split(), candidate.split()))
            if not all(a == b or (len(b) > len(a) and re.fullmatch("[AEIOUY]*".join(plain(a)), plain(b)))
                       for a,b in pairs if a):
                continue
            if not all(c.isalpha() or c.isspace() for c in text):
                continue
            result[i] = replace(row, candidate, lines[0].confidence, "vowel_retry")
            break
    if tess and "vie" in tess.languages.split("+") and max(image.size) <= 2200:
        from .vietnamese_retry import PRICE
        if sum(bool(PRICE.search(z["content"])) for z in rows) >= 5:
            lines = list(tess.read(image, psm=6, languages="vie", minimum=0))
            return table_labels(result, lines)
    return result


def table_labels(rows, lines):
    """Use only the left column of a corroborated price row."""
    from .vietnamese_retry import PRICE, replace

    result = list(rows)
    for i, row in enumerate(rows):
        text = row["content"]
        if not text.endswith(":") or PRICE.search(text):
            continue
        x, y, u, v = row["provenance"]["bbox"]
        for line in lines:
            left, top, right, bottom = line.box
            if line.confidence < .89 or not y <= (top+bottom)/2 <= v or not x-12 <= left <= u:
                continue
            label, _, price = line.text.partition(":")
            label = label.rstrip() + " :"
            repeated = any(other is not line and other.confidence >= .85
                           and other.text.partition(":")[0].rstrip() + " :" == label for other in lines)
            bad_accent = re.search(r"[ưƯ][óòỏõọÓÒỎÕỌ]", text) and plain(label) == plain(text)
            if (not PRICE.match(price.strip()) or label == text
                    or re.findall(r"[0-9]+|[^\w\s]", text) != re.findall(r"[0-9]+|[^\w\s]", label)
                    or SequenceMatcher(None, plain(text), plain(label)).ratio() < .78
                    or len(label.split()) != len(text.split())
                    or not (repeated or bad_accent or len(plain(label)) > len(plain(text)))):
                continue
            result[i] = replace(row, label, line.confidence, "table_label")
            break
    return result
