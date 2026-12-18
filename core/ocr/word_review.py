"""Recover lost vowels while keeping original punctuation and technical tokens."""
from collections import Counter
import re
import unicodedata

from PIL import ImageOps
from .line_review import plain


def words(text):
    # Ignore punctuation-adjacent initials such as Q. and P. during alignment.
    return [m for m in re.finditer(r"[^\W\d_]+", text)
            if len(m.group()) > 1 or text[m.end():m.end()+1] != "."]


def restores(source, candidate):
    if source == candidate or len(source) < 2 or not 2 <= len(candidate) <= 7:
        return False
    if not re.search("[À-ỹ]", candidate) or not candidate.isalpha():
        return False
    if (source.isupper(), source.istitle()) != (candidate.isupper(), candidate.istitle()):
        return False
    if not source.isascii() and not re.search("[ưƯ][óòỏõọÓÒỎÕỌ]|ưi", source):
        return False
    a, b = plain(source), plain(candidate)
    if not re.fullmatch("[A-Z]+", a) or not re.fullmatch("[A-Z]+", b):
        return False
    if a == b:
        return not source.isascii()
    # Only insert a vowel between existing characters, never replace consonants.
    return len(b) == len(a)+1 and any(b[:k]+b[k+1:] == a and b[k] in "AEIOUY"
                                      for k in range(1, len(b)))


def merge(text, readings, phrases=()):
    tokens = words(text)
    alternatives = []
    for line in readings:
        if not .70 <= line.confidence <= 1:
            continue
        if re.findall(r"\d+", text) != re.findall(r"\d+", line.text):
            continue
        other = words(unicodedata.normalize("NFC", line.text))
        if len(other) != len(tokens) and all(len(m.group()) > 1 for m in tokens):
            other = [m for m in other if len(m.group()) > 1]
        if len(other) == len(tokens):
            alternatives.append([m.group() for m in other])
    edits = []
    for index, token in enumerate(tokens):
        start, end = token.span()
        if re.search(r"[\d_/-]$", text[:start]) or re.match(r"[\d_/-]", text[end:]):
            continue
        votes = Counter(row[index] for row in alternatives)
        if not votes or token.group() in votes:
            continue
        candidate, count = votes.most_common(1)[0]
        if len(token.group()) == 1 and len(candidate) == 2 and count == 3:
            # A truncated word needs a matching phrase elsewhere on the same page.
            prefix = alternatives[0][index-1] if index else None
            suffix = alternatives[0][index+1] if index+1 < len(tokens) else None
            peers = Counter(b for a,b in phrases if a == prefix and plain(b) == plain(candidate))
            peers.update(a for a,b in phrases if b == suffix and plain(a) == plain(candidate))
            if (peers and candidate.startswith(token.group()) and plain(candidate)[-1:] in "AEIOUY"
                    and not candidate.isascii() and (index or suffix)):
                best, support = peers.most_common(1)[0]
                if support*2 > sum(peers.values()) and (support >= 2 or best == candidate):
                    edits.append((start, end, best))
            continue
        if token.group().isupper() and (len(token.group()) <= 2 or count < 3):
            continue
        if count >= 2 and count*2 > len(alternatives) and restores(token.group(), candidate):
            edits.append((start, end, candidate))
    for start, end, candidate in reversed(edits):
        text = text[:start] + candidate + text[end:]
    return text


def review_words(image, rows, engine):
    if not engine or "vie" not in engine.languages.split("+"):
        return rows
    result = list(rows)
    phrases = []
    for row in rows:
        parts = row["content"].split()
        phrases.extend(zip(parts, parts[1:]))
    attempts = 0
    for i, row in enumerate(rows):
        text = row["content"]
        if (not 8 <= len(text) <= 150 or "@" in text or "://" in text
                or not re.search("[À-ỹ]", text) or len(words(text)) < 2
                or row["provenance"].get("ocr_retry") or re.search(r"\d[.,]\d{3}", text)):
            continue
        x, y, u, v = row["provenance"]["bbox"]
        if not 12 <= v-y <= 140 or not 3*(v-y) <= u-x <= 1700:
            continue
        if attempts >= 8:
            break
        attempts += 1
        crop = image.crop((x,y,u,v)).convert("L")
        votes = []
        for height in (40,64,84):
            width = round(crop.width*height/crop.height)
            if width > 3400:
                break
            enlarged = ImageOps.expand(crop.resize((width,height)),15,fill=255)
            lines = list(engine.read(enlarged, psm=7, languages="vie", minimum=0))
            if len(lines) == 1:
                votes.append(lines[0])
        updated = merge(text, votes, phrases)
        if updated != text:
            result[i] = {**row, "content": updated, "provenance": {
                **row["provenance"], "ocr_retry": "word_votes", "needs_review": True,
                "before_word_review": text, "review_model": "tesseract/vie"}}
    return result


def reading_order(rows):
    # Reorder only adjacent, non-overlapping horizontal boxes sharing a baseline.
    if len(rows) > 80:
        return rows
    result = []
    group = []
    for row in rows:
        x,y,u,v = row["provenance"]["bbox"]
        if group:
            left,top,right,bottom = group[0]["provenance"]["bbox"]
            if (min(v,bottom)-max(y,top) < .75*min(v-y,bottom-top)
                    or abs((v+y)-(bottom+top)) > .48*min(v-y,bottom-top)
                    or (len(row["content"].split()) > 1 and len(group[0]["content"].split()) > 1
                        and not any(c.isdigit() for c in row["content"] + group[0]["content"]))
                    or u-x < v-y or right-left < bottom-top
                    or any(x < z["provenance"]["bbox"][2] and u > z["provenance"]["bbox"][0]
                           for z in group)):
                result.extend(sorted(group,key=lambda z:z["provenance"]["bbox"][0]))
                group = []
        group.append(row)
    return result + sorted(group,key=lambda z:z["provenance"]["bbox"][0])
