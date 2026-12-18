"""Deduplicate OCR readings using text and position together."""
import re
import unicodedata
from collections import defaultdict
from core.processing.unicode_normalizer import without_accents


def _tokens(text):
    return tuple(re.findall(r"\d+(?:[.,/:+-]\d+)+|\w+|[Øø±°%+×÷=<>≤≥]",
                            unicodedata.normalize("NFC", text).casefold()))


def _fragment(short, long):
    for start in range(len(long) - len(short) + 1):
        part = long[start:start + len(short)]
        if short == part:
            return True
        # Only excuse clipping the last word after at least one exact word.
        if (len(short) >= 2 and short[:-1] == part[:-1] and len(short[-1]) >= 2
                and short[-1].isalpha() and part[-1].isalpha()
                and part[-1].startswith(short[-1])):
            return True
    return False


def _same_line(inner, outer):
    x, y, u, v = inner
    a, b, c, d = outer
    width, height = u - x, v - y
    intersection = max(0, min(u, c) - max(x, a)) * max(0, min(v, d) - max(y, b))
    if intersection < .85 * width * height:
        return False
    # Measure thickness across the reading axis, including vertical labels.
    if d - b > 1.6 * (c - a):
        return .55 * width <= c - a <= 1.6 * width and abs(a+c-x-u) <= width
    return .55 * height <= d - b <= 1.6 * height and abs(b+d-y-v) <= height


def merge_regions(rows, *, ignore_marks=False):
    grid = defaultdict(list)
    entries = {}
    for index, row in enumerate(rows):
        meta = row.get("provenance") or {}
        box = meta.get("bbox")
        if meta.get("stage") != "ocr" or not box or len(box) != 4:
            continue
        x, y, u, v = box
        if u <= x or v <= y:
            continue
        text = row.get("content", "")
        if ignore_marks:
            text = without_accents(text)
        tokens = _tokens(text)
        if not tokens:
            continue
        scope = (row.get("page_number"), meta.get("coordinate_space"), meta.get("archive_member"))
        entries[index] = (box, tokens, scope)

    removed = set()
    def rank(index):
        _, tokens, _ = entries[index]
        return len(tokens), sum(map(len, tokens)), rows[index]["provenance"].get("confidence") or 0

    for index in sorted(entries, key=rank, reverse=True):
        box, tokens, scope = entries[index]
        x, y, u, v = box
        # Index retained regions by coverage so distinct occurrences remain separate.
        cells = [(scope, i, j) for i in range(x//256, (u-1)//256+1)
                 for j in range(y//256, (v-1)//256+1)]
        center = (scope, (x+u)//512, (y+v)//512)
        if any((_same_line(box, parent) or (tokens == words and _same_line(parent, box)))
               and _fragment(tokens, words)
               for parent, words in grid[center]):
            removed.add(index)
            continue
        for cell in cells:
            grid[cell].append((box, tokens))
    return [row for index, row in enumerate(rows) if index not in removed]
