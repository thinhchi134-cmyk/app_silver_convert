"""Local recognition for small black-on-white engineering drawings."""
from collections import defaultdict
from difflib import SequenceMatcher
import re

from .line_review import plain


def regions(gray, cv, np):
    ink = (gray < 110).astype("uint8")
    bold = cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones((2, 2), np.uint8))
    for vertical in (False, True):
        kernel = (8, 3) if vertical else (3, 8)
        mask = cv.dilate(bold, np.ones(kernel, np.uint8))
        stats = cv.connectedComponentsWithStats(mask)[2]
        for x, y, w, h, _ in stats[1:]:
            width, height = (h, w) if vertical else (w, h)
            if 25 <= width <= 200 and 9 <= height <= 24 and width >= 1.6 * height:
                yield tuple(map(int, (max(0, x-3), max(0, y-2), x+w, y+h)))


def variants(gray, box, cv):
    x, y, u, v = box
    cut = gray[y:v, x:u]
    if v-y > u-x:
        cut = cv.rotate(cut, cv.ROTATE_90_CLOCKWISE)
    for p in (0, 1, 2, 3, 4):
        line = cut[p:len(cut)-p, p:cut.shape[1]-p]
        big = cv.resize(line, None, fx=4, fy=4, interpolation=cv.INTER_CUBIC)
        padded = cv.copyMakeBorder(big, 2, 2, 4, 4, cv.BORDER_CONSTANT, value=255)
        yield cv.cvtColor(padded, cv.COLOR_GRAY2BGR)

# Matching is only enabled for drawings with evidence of the corresponding domain.
TERMS = ("BỘ LÒ XO CUỐN", "KHUNG NHÔM", "DÂY KÉO", "LƯỚI NHỰA",
         "LƯỚI NHỰA XẾP", "WC PN LỚN", "PHÒNG NGỦ", "LƯỚI CHỐNG MUỖI TỰ CUỐN")


def identify(rows, dimension):
    if dimension:
        scores = defaultdict(list)
        for text, score in rows:
            if re.fullmatch(r"[1-9][0-9]{2,4}", text) and score >= .78:
                scores[text].append(score)
        for text, values in sorted(scores.items(), key=lambda p: -len(p[1])):
            if (len(values) >= 3 and max(values) >= .89 and sum(values)/len(values) >= .83
                    and not any(len(other) >= len(values) for key, other in scores.items() if key != text)):
                return text, max(values), text
        return None
    matches = []
    for text, score in rows:
        if score < .68 or any(c.isdigit() for c in text):
            continue
        key = plain(text)
        for term in TERMS:
            similarity = SequenceMatcher(None, key, plain(term)).ratio()
            if similarity >= .87 and len(key) >= 5:
                matches.append((similarity, score, term, text))
    if matches:
        _, score, term, raw = max(matches)
        return term, score, raw


def copies(gray, box, cv):
    x, y, u, v = box
    dx, dy = max(4, (u-x)//10), max(2, (v-y)//4)
    pattern = gray[y+dy:v-dy, x+dx:u-dx]
    if pattern.shape[0] < 6 or pattern.shape[1] < 32:
        return
    scores = cv.matchTemplate(gray, pattern, cv.TM_CCOEFF_NORMED)
    for _ in range(8):
        _, score, _, (left, top) = cv.minMaxLoc(scores)
        if score < .78:
            break
        scores[max(0,top-8):top+9,max(0,left-20):left+21] = 0
        yield (max(0,left-dx), max(0,top-dy), min(gray.shape[1],left+u-x-dx),
               min(gray.shape[0],top+v-y-dy)), score


def corroborate(tile, box, rows, reviewer):
    from PIL import ImageOps
    x, y, u, v = box
    for p in (1, 0, 2):
        crop = tile.crop((x+p, y+p, u-p, v-p)).convert("L")
        image = ImageOps.expand(crop.resize((crop.width*6, crop.height*6)), 24, fill=255)
        for line in reviewer.read(image, psm=7, languages="vie", minimum=0):
            if line.confidence < .50:
                continue
            for term in TERMS:
                if plain(line.text) != plain(term):
                    continue
                for raw, score in rows:
                    if score >= .70 and SequenceMatcher(None, plain(raw), plain(term)).ratio() >= .75:
                        return term, score, raw


def enhance(tile, reader, accepted, minimum, reviewer=None):
    from .ocr_router import overlaps
    if not accepted or len(accepted) > 35:
        return accepted
    if not any(re.fullmatch(r"\d{3,5}", item[0]) for item in accepted):
        return accepted
    pipeline = getattr(getattr(reader, "model", None), "paddlex_pipeline", None)
    rec = getattr(getattr(pipeline, "_pipeline", None), "text_rec_model", None)
    if rec is None:
        return accepted
    import cv2 as cv
    import numpy as np
    gray = np.asarray(tile.convert("L"))
    if np.mean(gray > 235) < .55:
        return accepted
    # Technical sheets have long perpendicular strokes. Avoid subject-specific triggers.
    ink = (gray < 150).astype("uint8")
    for shape in ((1, max(25, tile.width//8)), (max(25, tile.height//8), 1)):
        if not cv.morphologyEx(ink, cv.MORPH_OPEN, np.ones(shape, np.uint8)).any():
            return accepted
    out = list(accepted)
    for i, (text, score, box, model, old, info) in enumerate(out):
        match = identify([(text, score)], False)
        if match and match[0] != text and plain(match[0]) == plain(text):
            out[i] = (match[0], score, box, model, old, dict(info, raw_line=text, needs_review=True))
    if max(tile.size) > 1100:
        for i, (text, score, box, model, old, info) in enumerate(out):
            x, y, u, v = box
            if (re.fullmatch("0{2,4}1", text) and 12 <= u-x < v-y <= 220):
                rotations = [(r["rec_text"], float(r["rec_score"])) for r in rec(list(variants(gray, box, cv)))]
                if all(t == text[::-1] and s >= .93 for t, s in rotations) and len(rotations) == 5:
                    out[i] = (text[::-1], min(s for _, s in rotations), box, model, text,
                              dict(info, ocr_retry="vertical_votes", needs_review=True))
        if reviewer and "vie" in reviewer.languages.split("+"):
            from PIL import ImageOps
            for i, (text, score, box, model, old, info) in enumerate(out):
                if text in TERMS or any(c.isdigit() for c in text) or len(text) < 5:
                    continue
                crop = tile.crop(box).convert("L")
                if crop.width > 1600 or crop.height > 150:
                    continue
                scale = min(4, max(1, 80 / crop.height))
                crop = crop.resize((int(crop.width*scale), int(crop.height*scale)))
                lines = list(reviewer.read(ImageOps.expand(crop, 16, fill=255), psm=7,
                                           languages="vie", minimum=0))
                if len(lines) != 1 or lines[0].confidence < .65:
                    continue
                for term in TERMS:
                    if (plain(lines[0].text) == plain(term)
                            and SequenceMatcher(None, plain(term), plain(text)).ratio() >= .80):
                        out[i] = (term, lines[0].confidence, box, "tesseract/vie", text,
                                  dict(info, raw_line=lines[0].text, needs_review=True))
                        break
        # Look for missed bold labels at a smaller scale. Preserve full-resolution boxes.
        scale = round(max(tile.size) / 760)
        if scale < 2 or min(tile.size) < 500:
            return out
        small = tile.resize((tile.width // scale, tile.height // scale))
        def scaled(box, factor):
            return tuple(round(c*factor) for c in box)
        seeds = [(t,s,scaled(b,1/scale),m,o,p) for t,s,b,m,o,p in out
                 if t in TERMS or re.fullmatch(r"\d{3,5}", t)]
        if not seeds:
            return out
        for text, score, box, model, old, info in enhance(small, reader, seeds, minimum, reviewer):
            if info.get("ocr_retry") != "drawing_crop" or text not in TERMS:
                continue
            target = scaled(box, scale)
            hits = [i for i,z in enumerate(out) if overlaps(z[2], target)]
            if hits:
                existing = out[hits[0]][0]
                if (len(hits) != 1 or existing in TERMS or any(c.isdigit() for c in existing)
                        or SequenceMatcher(None, plain(text), plain(existing)).ratio() < .8):
                    continue
                out.pop(hits[0])
                old = existing
            if "source_bbox" in info:
                info = dict(info, source_bbox=scaled(info["source_bbox"],scale))
            out.append((text,score,target,model,old,info))
        return sorted(out,key=lambda z:z[2][1])
    attempts = 0
    for box in list(regions(gray, cv, np))[:48]:
        x, y, u, v = box
        hits = [i for i, item in enumerate(out) if overlaps(item[2], box)]
        if hits and (len(hits) > 1 or out[hits[0]][0] in TERMS
                     or not identify([(out[hits[0]][0], out[hits[0]][1])], False)):
            continue
        vertical = v-y > u-x
        dimension = vertical or (u-x <= 44 and v-y <= 19)
        if vertical and v-y > 75:
            continue
        crops = list(variants(gray, box, cv))
        if vertical and x > 0:
            crops.extend(list(variants(gray, (x-1,y,u-1,v), cv))[:2])
        rows = [(r["rec_text"], float(r["rec_score"])) for r in rec(crops)]
        if not rows:
            continue
        match = identify(rows, dimension)
        if (not match and not dimension and attempts < 5 and reviewer
                and "vie" in reviewer.languages.split("+") and max(s for _, s in rows) >= .70
                and len(list(copies(gray, box, cv))) >= 2):
            attempts += 1
            match = corroborate(tile, box, rows, reviewer)
        if not match:
            continue
        text, score, raw = match
        if dimension and score < minimum:
            continue
        if not dimension and not hits:
            locations = list(copies(gray, box, cv))
            if len(locations) < 2 and score < minimum:
                continue
        else:
            locations = []
        previous = None
        if hits:
            previous = out[hits[0]][0]
            if identify([(previous, out[hits[0]][1])], False)[0] != text:
                continue
            out.pop(hits[0])
        for target, similarity in [(box, 1.0), *locations]:
            if any(overlaps(target, item[2]) for item in out):
                continue
            info = dict(ocr_retry="drawing_crop", raw_line=raw, needs_review=True)
            if target != box:
                info.update(source_bbox=box, pattern_similarity=similarity)
            out.append((text, score, target, reader.name, previous if target == box else None, info))
    return sorted(out, key=lambda item: (item[2][1], item[2][0]))

