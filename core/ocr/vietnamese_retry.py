"""Conservative re-reading of Vietnamese lines and missing price cells."""
from difflib import SequenceMatcher
import re
from PIL import ImageOps
from .line_review import plain

PRICE = re.compile(r"\b\d{1,3}(?:[.,]\d{3})+\b")
GAPS = re.compile(r"\b(?:chng|lưi|lưói|dưói|dng|thit|nghip|ngn|cng|phn|đin|bng|ca đi|ca s|ca chng|ca đóng|ca lưi|s dng|hp tc|công trnh|trng|bo hành|nhâp khu|vit nam|tp đoàn)\b", re.I)


def replace(row, text, score, method):
    return {**row, "content": text, "provenance": {
        **row["provenance"], "first_pass_text": row["content"], "confidence": score,
        "model": "tesseract/vie", "ocr_retry": method, "needs_review": True}}


def review(image, rows, engine, rejected):
    if not rows or not engine or "vie" not in engine.languages.split("+"):
        return rows
    out = list(rows)
    attempts = 0
    for i, row in enumerate(rows):
        text = row["content"]
        if (attempts >= 12 or len(text) > 150 or not GAPS.search(text)
                or "ocr_retry" in row["provenance"] or "@" in text or "://" in text):
            continue
        x, y, u, v = row["provenance"]["bbox"]
        if u-x > 2000 or v-y > 180 or v-y < 7 or u-x < 2*(v-y):
            continue
        attempts += 1
        crop = image.crop((x,y,u,v)).convert("L")
        scale = min(4, max(1, 80/crop.height))
        crop = crop.resize((int(crop.width*scale), int(crop.height*scale)))
        result = list(engine.read(ImageOps.expand(crop,16,fill=255), psm=7,languages="vie",minimum=0))
        if len(result) != 1:
            continue
        line = result[0]
        candidate = line.text.strip(" '‘’")
        if "THI" in text.split():
            candidate = candidate.replace("THỊ CÔNG", "THI CÔNG")
        if (line.confidence < .86 or len(candidate.split()) != len(text.split())
                or re.findall(r"[\d\W]", re.sub(r"\s", "", text)) != re.findall(r"[\d\W]", re.sub(r"\s", "", candidate))
                or len(GAPS.findall(candidate)) >= len(GAPS.findall(text))
                or SequenceMatcher(None, plain(text), plain(candidate)).ratio() < .81):
            continue
        out[i] = replace(row, candidate, line.confidence, "vietnamese_line")
    if max(image.size) > 2200 or sum(bool(PRICE.search(z["content"])) for z in rows) < 5:
        return out
    if not rejected:
        return out
    table = list(engine.read(image, psm=6, languages="vie", minimum=0))
    for item in rejected[:12]:
        x,y,u,v = item.box
        if not (0 <= x < u <= image.width and 0 <= y < v <= image.height):
            continue
        for line in table:
            if line.confidence < .90 or not y <= (line.box[1]+line.box[3])/2 <= v:
                continue
            amount = line.text.rsplit(":",1)[-1].strip()
            if not PRICE.match(amount) or not line.box[0] <= x <= line.box[2]:
                continue
            crop = ImageOps.expand(image.crop(item.box).convert("L"),16,fill=255)
            check = list(engine.read(crop, psm=7,languages="vie",minimum=0))
            if len(check) != 1 or check[0].confidence < .75 or check[0].text.strip() != amount:
                continue
            out.append({"page_number": None, "section_title": "OCR", "content": amount,
                        "provenance": {"stage":"ocr", "model":"tesseract/vie", "bbox":item.box,
                                       "coordinate_space":"image_pixels", "first_pass_text":item.text,
                                       "confidence":check[0].confidence, "needs_review":True,
                                       "ocr_retry":"price_cell"}})
            break
    return sorted(out,key=lambda row: row["provenance"]["bbox"][1]) if len(out)>len(rows) else out
