"""Recover missing Unicode mappings per font, without guessing by character offset."""
from functools import lru_cache
from io import BytesIO
from contextlib import closing
import hashlib
import sqlite3
import os
from pathlib import Path
import unicodedata
import warnings

_LOCAL = {"ArialMT":"arial", "Arial-BoldMT":"arialbd", "Calibri":"calibri",
          "Calibri-Bold":"calibrib", "TimesNewRomanPS-BoldMT":"timesbd", "SymbolMT":"symbol"}


def _reverse(font):
    result = {}
    for code, name in (font.getBestCmap() or {}).items():
        gid = font.getGlyphID(name)
        if gid in result:
            result[gid] = None
        elif gid and chr(code).isprintable():
            result[gid] = chr(code)
    return result


@lru_cache(maxsize=8)
def _reference(name):
    from fontTools.ttLib import TTFont
    root = Path(os.environ["WINDIR"]) / "Fonts" if "WINDIR" in os.environ else None
    if name not in _LOCAL or not root:
        return None
    font = TTFont(root / (_LOCAL[name]+".ttf"), lazy=False)
    return font, _reverse(font)


def _outline(font, gid):
    table = font["glyf"]
    coords, ends, flags = table[font.getGlyphName(gid)].getCoordinates(table)
    if not len(coords):
        return None
    return font["head"].unitsPerEm, list(coords), list(ends), bytes(flags)


def _font_chars(data, name, gids):
    from fontTools.ttLib import TTFont
    with TTFont(BytesIO(data)) as font:
        lookup = _reverse(font) if "cmap" in font else {}
        ref = _reference(name) if not lookup else None
        result = {}
        for gid in gids:
            char = lookup.get(gid)
            if ref and ref[1].get(gid) and gid < len(font.getGlyphOrder()):
                shape = _outline(font, gid)
                if shape and shape == _outline(ref[0], gid):
                    char = ref[1][gid]
            if char and unicodedata.category(char) != "Co":
                result[gid] = char
        return result


def _cached_chars(data, name, gids):
    folder = os.environ.get("SILVER_FONT_CACHE")
    if not folder:
        return _font_chars(data, name, gids)
    # Identically named subset fonts can assign different glyph IDs.
    key = hashlib.sha256(data).hexdigest() + ":" + name
    try:
        Path(folder).mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(Path(folder) / "font_mappings.sqlite", timeout=1)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS glyphs (font TEXT, gid INTEGER, value TEXT, PRIMARY KEY(font,gid))")
            cached = {gid: char for gid, char in db.execute(
                "SELECT gid,value FROM glyphs WHERE font=?", (key,)) if gid in gids}
            pending = set(gids) - cached.keys()
            if pending:
                fresh = _font_chars(data, name, pending)
                with db:
                    db.executemany("INSERT OR IGNORE INTO glyphs VALUES (?,?,?)",
                                   [(key, gid, char) for gid, char in fresh.items()])
                cached.update(fresh)
            return cached
    except (OSError, sqlite3.Error) as exc:
        warnings.warn(f"Skipping PDF font cache: {exc}", RuntimeWarning)
        return _font_chars(data, name, gids)


def _mapping(doc, fonts, missing):
    maps = {}
    for item in fonts:
        name = item["name"]
        if name not in missing or item["pdf_encoding"] != "Identity-H":
            continue
        data = doc.extract_font(item["xref"])[3]
        if not data or len(data)>16_000_000:
            continue
        lookup = _cached_chars(data, name, missing[name])
        for gid in missing[name]:
            char = lookup.get(gid)
            key = (name,gid)
            maps[key] = char if maps.get(key,char)==char else None
    return maps


def recover(page, fonts):
    try:
        return _recover(page, fonts)
    except Exception as exc:
        warnings.warn(f"PDF font recovery skipped: {exc}", RuntimeWarning)
        return None


def _recover(page, fonts):
    import pymupdf
    from core.processing.text_correction import _VNI_MAP, _VNI_SEQUENCE
    raw = [line for block in page.get_text("rawdict",flags=pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE)["blocks"] for line in block.get("lines",[])]
    def key(name, origin):
        return (name, round(origin[0],2), round(origin[1],2))
    gids = {key(s["font"].split("+")[-1],origin):gid for s in page.get_texttrace()
            for code,gid,origin,_ in s["chars"] if code==65533}
    missing = {}
    parts = []
    for line in raw:
        group = []
        for span in line["spans"]:
            name = span["font"].split("+")[-1]
            mask = "".join("�" if key(name,c["origin"]) in gids else c["c"] for c in span["chars"])
            text = "".join(chr(gids[key(name,c["origin"])]) if key(name,c["origin"]) in gids else c["c"] for c in span["chars"])
            for c,m in zip(text,mask):
                if m=="�":
                    missing.setdefault(name,set()).add(ord(c))
            group.append((name,text,mask))
        parts.append((line["bbox"],group))
    maps = _mapping(page.parent,fonts,missing) if missing else {}
    result = []
    fixed = unresolved = 0
    for box, group in parts:
        line = ""
        for name,text,mask in group:
            chars = []
            for c,m in zip(text,mask):
                if m=="�":
                    c = maps.get((name,ord(c))) or "�"
                    unresolved += int(c=="�")
                    fixed += int(c!="�")
                chars.append(c)
            value = "".join(chars)
            if name.lower().startswith("vni"):
                # Apply standalone VNI glyphs only to unmapped legacy spans.
                if any(f["name"] == name and f["has_to_unicode"] for f in fonts):
                    line += value
                    continue
                extra = str.maketrans("ÔôÒòÓó", "ƠơỊịĨĩ")
                pieces = []
                pos = 0
                for match in _VNI_SEQUENCE.finditer(value):
                    pieces.extend((value[pos:match.start()].translate(extra), _VNI_MAP[match[0]]))
                    pos = match.end()
                decoded = "".join(pieces) + value[pos:].translate(extra)
                fixed += int(decoded!=value)
                value = decoded
            line += value
        if line.strip():
            result.append((box,unicodedata.normalize("NFC",line.strip())))
    return result, fixed, unresolved
