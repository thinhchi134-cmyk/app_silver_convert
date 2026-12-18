"""Conservative technical guards and review-only Vietnamese phrase matching."""
from functools import lru_cache
import re
import unicodedata


_SYMBOLS = re.compile(r"(?<![^\W\d_])Ø(?=\s*\d)|[+\-*/=×÷≥≤<>±°^%∅]")
_UNIT = re.compile(r"(?i)\d+(?:[.,]\d+)?[ \t]*((?:mm|cm|dm|km|m|kg|g|kN|N|MPa|GPa|kPa|Pa|t|°C)(?:[²³23]|\^[23])?(?:/[a-z]+[²³23]?)?)(?!\w)")
_LABEL = re.compile(r"(?i)\b(?:chiều (?:cao|rộng|dài|dày)|cao độ|đường kính|chủ đầu tư|nhà thầu|đơn vị thiết kế)\b")
_VARIABLE = re.compile(r"\b[A-Za-z]\b(?=\s*(?:\d|[=+*/×÷-]))|(?<=[=+*/×÷-])\s*[A-Za-z]\b")
_FORMULA = re.compile(r"\b[A-Za-z]\w*\s*=\s*[^,\n;]+")
_WORD = re.compile(r"(?<![\w@/.-])[^\W\d_]+(?![\w@/-])")


def technical_match(a, b):
    if a == b:
        return True
    def signature(line):
        return (re.findall(r"\d+", line), _SYMBOLS.findall(line), _UNIT.findall(line),
                _VARIABLE.findall(line), _FORMULA.findall(line))
    left, right = a.split("\n"), b.split("\n")
    if len(left) != len(right):
        return False
    for old, new in zip(left, right):
        if signature(old) != signature(new):
            return False
        if _LABEL.search(old):
            def labels(line):
                return [(m[0].casefold(), re.findall(r"\d+", line[:m.start()])) for m in _LABEL.finditer(line)]
            if labels(old) != labels(new):
                return False
    return True


@lru_cache(maxsize=4096)
def _base(c):
    return unicodedata.normalize("NFD", c.replace("Đ", "D"))[0]


def distance(a, b):
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else .25 if _base(x) == _base(y) else 1
            row.append(min(previous[j]+1, row[-1]+1, previous[j-1]+cost))
        previous = row
    return previous[-1]


@lru_cache(maxsize=8192)
def closest(phrase, terms):
    if phrase in terms:
        return None
    limit = .5 if " " not in phrase else min(2.25, len(phrase)*.19)
    best = None
    for term in terms:
        if term.count(" ") != phrase.count(" ") or abs(len(term)-len(phrase)) > limit:
            continue
        if _base(term[0]) != _base(phrase[0]):
            continue
        score = distance(phrase, term)
        if score > limit:
            continue
        if best is None or score < best[0]:
            best = score, term
        elif score == best[0]:
            best = score, None
    return best if best and best[1] else None


def suggestions(text, terms):
    tokens = list(_WORD.finditer(text))
    for i, first in enumerate(tokens):
        for j in range(i, min(i+4, len(tokens))):
            last = tokens[j]
            if j > i and not re.fullmatch(r"[ \t]+", text[tokens[j-1].end():last.start()]):
                break
            raw = text[first.start():last.end()]
            if len(raw) > 80:
                break
            result = closest(" ".join(raw.upper().split()), terms)
            if result:
                yield dict(raw=raw, candidate=result[1], distance=result[0],
                           start=first.start(), end=last.end(), review_only=True)
