"""Conservative text repair and optional local-LLM proofreading."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from functools import lru_cache
from core.processing.correction_rules import suggestions, technical_match
from core.processing.unicode_normalizer import nfc, normalize_record


# UTF-8 decoded as a single-byte encoding often leaves these character pairs.
_MOJIBAKE = re.compile(
    # A broad ``Â.`` also matches valid Vietnamese syllables such as ÂM/ÂN
    # (e.g. "ĐÈN ÂM TRẦN"), causing a correct VNI candidate to be rejected.
    # UTF-8-as-CP1252 mojibake pairs have a non-ASCII continuation character;
    # require that shape instead of treating any following character as damage.
    r"(?:\u00c3[^\x00-\x7f]|\u00c2[^\x00-\x7f]|"
    r"\u00c6[^\x00-\x7f]|\u00c4[^\x00-\x7f]|\u00c5[^\x00-\x7f]|\u00e1\u00ba|"
    r"\u00e1\u00bb|\u00e2\u20ac|\u00ef\u00bf|\u00f0\u0178)|[\u0080-\u009f]"
)
_BROKEN_VIETNAMESE = re.compile(
    r"[\u04cb\u04d5\u04a7\u046d\u04e3\u04eb\u04d1\u04e7\u04e9\u04b7\u04b3\u049b\u0493]",
    re.IGNORECASE,
)
_HALFWIDTH = re.compile(r"[\uFF61-\uFF9F]")
_CAD_ESCAPE = re.compile(r"%%[cCdDpP]", re.IGNORECASE)
# Old AutoCAD font encodings often expose these CP1252 glyphs inside otherwise
# uppercase Vietnamese words (for example MAËT BAÈNG, PHOØNG, TRAÀN).
# Only characters that are unlikely to be valid Vietnamese letters. Keep
# ordinary Vietnamese accents (Ò, Ó, Ú, Ù, Ê, É, ...) out of this set; otherwise
# correctly decoded text is incorrectly held as a legacy-font error.
_LEGACY_CAD_GLYPHS = frozenset("\u00cb\u00c8\u00d8\u00d1\u00cf\u00c4\u00de\u00c6\u00c7\u00d0\u00ce\u00db\u00dc")
_CAD_LETTERS = r"A-Za-z\u00c0-\u024f\u1e00-\u1eff"
_LEGACY_CAD_WORD = re.compile(
    rf"(?<![{_CAD_LETTERS}])[{_CAD_LETTERS}]*["
    + re.escape("".join(_LEGACY_CAD_GLYPHS))
    + rf"][{_CAD_LETTERS}]*(?![{_CAD_LETTERS}])"
)
_PROTECTED_LITERAL = re.compile(
    r"(?<!\w)[A-Za-z%#+./_-]*\d[A-Za-z0-9%#+./_-]*(?!\w)"
)
_VIETNAMESE_LETTERS = frozenset(
    "\u0103\u00e2\u0111\u00ea\u00f4\u01a1\u01b0"
    "\u00e1\u00e0\u1ea3\u00e3\u1ea1\u1ea5\u1ea7\u1ea9\u1eab\u1ead"
    "\u1eaf\u1eb1\u1eb3\u1eb5\u1eb7\u00e9\u00e8\u1ebb\u1ebd\u1eb9"
    "\u1ebf\u1ec1\u1ec3\u1ec5\u1ec7\u00ed\u00ec\u1ec9\u0129\u1ecb"
    "\u00f3\u00f2\u1ecf\u00f5\u1ecd\u1ed1\u1ed3\u1ed5\u1ed7\u1ed9"
    "\u1edb\u1edd\u1edf\u1ee1\u1ee3\u00fa\u00f9\u1ee7\u0169\u1ee5"
    "\u1ee9\u1eeb\u1eed\u1eef\u1ef1\u00fd\u1ef3\u1ef7\u1ef9\u1ef5"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_TECH_TOKEN = re.compile(r"(?<!\w)[A-Za-z%#+./_-]*\d[A-Za-z0-9%#+./_-]*(?!\w)")

# Legacy Vietnamese mappings are only used when a reader provides verified
# encoding metadata. They are never guessed from the text alone.
_TCVN3_SRC = (
    "\u00b5\u00b8\u00b6\u00b7\u00b9\u00a8\u00bb\u00be\u00bc\u00bd"
    "\u00c6\u00a9\u00c7\u00ca\u00c8\u00c9\u00cb\u00ae\u00cc\u00d0"
    "\u00ce\u00cf\u00d1\u00aa\u00d2\u00d5\u00d3\u00d4\u00d6\u00d7"
    "\u00dd\u00d8\u00dc\u00de\u00df\u00e3\u00e1\u00e2\u00e4\u00ab"
    "\u00e5\u00e8\u00e6\u00e7\u00e9\u00ac\u00ea\u00ed\u00eb\u00ec"
    "\u00ee\u00ef\u00f3\u00f1\u00f2\u00f4\u00ad\u00f5\u00f8\u00f6"
    "\u00f7\u00f9\u00fa\u00fd\u00fb\u00fc\u00fe"
)
_TCVN3_DST = (
    "\u00e0\u00e1\u1ea3\u00e3\u1ea1\u0103\u1eb1\u1eaf\u1eb3\u1eb5"
    "\u1eb7\u00e2\u1ea7\u1ea5\u1ea9\u1eab\u1ead\u0111\u00e8\u00e9"
    "\u1ebb\u1ebd\u1eb9\u00ea\u1ec1\u1ebf\u1ec3\u1ec5\u1ec7\u00ec"
    "\u00ed\u1ec9\u0129\u1ecb\u00f2\u00f3\u1ecf\u00f5\u1ecd\u00f4"
    "\u1ed3\u1ed1\u1ed5\u1ed7\u1ed9\u01a1\u1edd\u1edb\u1edf\u1ee1"
    "\u1ee3\u00f9\u00fa\u1ee7\u0169\u1ee5\u01b0\u1eeb\u1ee9\u1eed"
    "\u1eef\u1ef1\u1ef3\u00fd\u1ef7\u1ef9\u1ef5"
)
_TCVN3_MAP = str.maketrans(_TCVN3_SRC, _TCVN3_DST)

_VNI_MAP = {"\u00f1": "\u0111", "\u00d1": "\u0110"}
for _base, _plain, _shaped in (
    ("a", "a", {"\u00ea": "\u0103", "\u00e2": "\u00e2"}),
    ("e", "e", {"\u00e2": "\u00ea"}),
    ("o", "o", {"\u00e2": "\u00f4", "\u00ea": "\u01a1"}),
    ("u", "u", {"\u00ea": "\u01b0"}), ("i", "i", {}), ("y", "y", {}),
):
    for _suffix, _mark in zip(
        "\u00f8\u00f9\u00fb\u00f5\u00ef",
        ("\u0300", "\u0301", "\u0309", "\u0303", "\u0323"),
    ):
        _VNI_MAP[_base + _suffix] = unicodedata.normalize("NFC", _plain + _mark)
_VNI_MAP.update({
    "a\u00ea": "\u0103", "a\u00e2": "\u00e2", "e\u00e2": "\u00ea",
    "o\u00e2": "\u00f4", "\u00f6": "\u01b0",
    # Contextual legacy forms found in CAD schedules/title blocks.
    # Do not map every Unicode 'ô' to 'ơ': mixed CAD text can contain valid
    # Unicode such as "Công ty" on a line beside legacy-encoded annotations.
    "s\u00f4n": "s\u01a1n", "S\u00d4N": "S\u01a0N", "S\u00f4n": "S\u01a1n",
    "v\u00f2": "v\u1ecb", "\u00f1\u00f2": "\u0111\u1ecb",
})
for _base, _vowel, _suffixes in (
    ("a", "\u0103", "\u00e8\u00e9\u00fa\u00fc\u00eb"),
    ("a", "\u00e2", "\u00e0\u00e1\u00e5\u00e3\u00e4"),
    ("e", "\u00ea", "\u00e0\u00e1\u00e5\u00e3\u00e4"),
    ("o", "\u00f4", "\u00e0\u00e1\u00e5\u00e3\u00e4"),
    ("\u00f4", "\u01a1", "\u00f8\u00f9\u00fb\u00f5\u00ef"),
    ("\u00f6", "\u01b0", "\u00f8\u00f9\u00fb\u00f5\u00ef"),
):
    for _suffix, _mark in zip(
        _suffixes, ("\u0300", "\u0301", "\u0309", "\u0303", "\u0323")
    ):
        _VNI_MAP[_base + _suffix] = unicodedata.normalize("NFC", _vowel + _mark)
for _key, _value in list(_VNI_MAP.items()):
    _VNI_MAP[_key[0].upper() + _key[1:]] = _value.upper()
# Some SHX/DXF exporters expose both the base vowel and VNI tone/shape glyph
# in uppercase (e.g. AË, AÈ, OØ). Support those only for a verified VNI font.
for _key, _value in list(_VNI_MAP.items()):
    if len(_key) == 2 and _key[0].isalpha() and _key[1].isalpha():
        _VNI_MAP[_key[0].upper() + _key[1].upper()] = _value.upper()
_VNI_SEQUENCE = re.compile("|".join(map(re.escape, sorted(_VNI_MAP, key=len, reverse=True))))

_DICTIONARY = json.loads(Path(__file__).with_name('correction_dictionary.json').read_text(encoding='utf8'))
_BUILDING_TERMS = tuple(_DICTIONARY['terms'])
_VNI_CAD_TERMS = tuple(dict.fromkeys((
    *_BUILDING_TERMS,
    "B\u00caN TRONG", "B\u00caN NGO\u00c0I", "T\u1ea6NG", "B\u1ed8",
    "V\u1eca TR\u00cd", "C\u1ed0 \u0110\u1ecaNH",
    "C\u00c1NH M\u1ede", "C\u00c1NH TR\u01af\u1ee2T", "K\u00cdNH M\u1edd",
    "THANH TR\u01af\u1ee2T", "TREO T\u01af\u1edcNG", "XEN K\u1ebc",
    "S\u01a0N N\u01af\u1edaC NGO\u00c0I", "M\u00c0U TR\u1eaeNG",
    "GI\u1ea2 \u0110\u00c1", "\u1ed0P \u0110\u00c1 M\u1eaaU",
    "\u0110\u00c8N", "\u0110\u00c8N \u00c2M TR\u1ea6N", "B\u00d3NG",
    "\u0110I\u1ec6N CHI\u1ebeU S\u00c1NG", "M\u1eb6T B\u1eb0NG TR\u1ea6N",
    "M\u1eb6T B\u1eb0NG HI\u1ec6N TR\u1ea0NG", "PH\u00d2NG KH\u00c1CH",
    "PH\u00d2NG NG\u1ee6", "CH\u1ee6 \u0110\u1ea6U T\u01af", "T\u00caN B\u1ea2N V\u1ebc",
    "H\u1ea0NG M\u1ee4C", "CH\u1ee6 TR\u00cc", "THI\u1ebeT K\u1ebe",
    "NG\u00c0Y HO\u00c0N TH\u00c0NH", "T\u1ec8 L\u1ec6", "H\u1ed2 S\u01a0 THI\u1ebeT K\u1ebe",
    "N\u1ed8I TH\u1ea4T", "K\u00cdNH C\u01af\u1edcNG L\u1ef0C", "TH\u00c9P L\u00c1",
    "S\u00c0N B\u00ca T\u00d4NG", "T\u01af\u1edcNG G\u1ea0CH",
)))

# Plumbing/sanitary plan vocabulary. Keep this separate from the general CAD
# list and use it only when file text also contains strong MEP markers such as
# PVC/PPR pipe specs or nominal diameters (Dn80, Dn100).
_VNI_MEP_TERMS = (
    "\u1ed0NG THO\u00c1T N\u01af\u1edaC", "\u1ed0NG C\u1ea4P N\u01af\u1edaC",
    "\u1ed0NG THO\u00c1T PH\u00c2N", "\u1ed0NG THO\u00c1T N\u01af\u1edaC SINH HO\u1ea0T",
    "\u1ed0NG THO\u00c1T H\u01a0I", "\u1ed0NG TH\u00d4NG H\u01a0I",
    "\u1ed0NG C\u1ea4P N\u01af\u1edaC N\u00d3NG", "M\u00c1Y B\u01a0M N\u01af\u1edaC",
    "\u0110\u1eb6T B\u00caN TRONG", "\u0110\u1ed2NG H\u1ed2", "VAN KH\u00d3A",
    "V\u00d2I C\u1ea4P N\u01af\u1edaC", "VAN PHAO", "\u0110\u01af\u1edcNG \u1ed0NG C\u1ea4P N\u01af\u1edaC",
    "M\u1ea0NG L\u01af\u1edaI TH\u00c0NH PH\u1ed0", "\u00c2M S\u00c0N", "N\u1eaeP TH\u0102M",
    "V\u00d2I T\u01af\u1edaI S\u00c2N V\u01af\u1edcN", "B\u1ec2 N\u01af\u1edaC NG\u1ea6M",
    "V\u00d2I R\u1eecA S\u00c0N", "G\u1ea6M C\u1ea6U THANG", "H\u1ed8P K\u1ef8 THU\u1eacT",
)
_MEP_SIGNATURE = re.compile(
    r"(?i)(?<![A-Z0-9])(?:PVC|PPR|DN\s*\d+|\d+(?:[.,]\d+)?\s*M3\s*/\s*H)(?![A-Z0-9])"
)

# Find byte-shaped UTF-8 sequences even when a chunk also contains smart
# punctuation that prevents whole-word Latin-1/CP1252 decoding.
_BYTE_CHARS: dict[int, set[str]] = {}
for _byte_value in range(256):
    _BYTE_CHARS.setdefault(_byte_value, set()).add(chr(_byte_value))
    try:
        _BYTE_CHARS[_byte_value].add(bytes([_byte_value]).decode("cp1252"))
    except UnicodeDecodeError:
        pass


def _byte_class(start: int, end: int) -> str:
    chars = set().union(*(_BYTE_CHARS[value] for value in range(start, end + 1)))
    return "[" + re.escape("".join(sorted(chars))) + "]"


_UTF8_SEQUENCE = re.compile(
    _byte_class(0xC2, 0xDF) + _byte_class(0x80, 0xBF) + "|"
    + _byte_class(0xE0, 0xEF) + _byte_class(0x80, 0xBF) + "{2}|"
    + _byte_class(0xF0, 0xF4) + _byte_class(0x80, 0xBF) + "{3}"
)


def _has_non_vietnamese_latin_diacritic(value: str) -> bool:
    """Reject false decodings where damaged bytes become unrelated Latin letters."""
    for char in value:
        if ord(char) < 128 or char.casefold() in _VIETNAMESE_LETTERS:
            continue
        name = unicodedata.name(char, "")
        if "LATIN" in name and "LETTER" in name:
            return True
    return False


def _encoding_damage_score(value: str) -> int:
    return len(_MOJIBAKE.findall(value))


def _decode_utf8_sequence(match: re.Match[str]) -> str:
    damaged = match.group(0)
    for encoding in ("cp1252", "latin-1"):
        try:
            decoded = damaged.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
        # Reject control characters and whitespace: this pattern represents one
        # encoded character, never a boundary between separate words.
        if any(unicodedata.category(char)[0] == "C" for char in decoded):
            continue
        return decoded
    return damaged


def repair_mojibake(text: str, max_rounds: int = 2) -> tuple[str, int]:
    """Recover UTF-8 bytes misread as CP1252/Latin-1, including mixed chunks.

    Unlike decoding a whole token, this can fix damaged Vietnamese glyphs even
    when neighboring punctuation or correctly decoded text is present. Numeric
    sequences are invariant; legacy CAD font mappings are intentionally not guessed.
    """
    current = text
    rounds = 0
    for _ in range(max_rounds):
        candidate = _UTF8_SEQUENCE.sub(_decode_utf8_sequence, current)
        # A byte-shaped sequence can also occur in legitimate technical text.
        # Accept a decode pass only when it measurably removes mojibake/control
        # markers; never turn a plausible string into a different encoding layer.
        if (candidate == current
                or _encoding_damage_score(candidate) >= _encoding_damage_score(current)
                or re.findall(r"\d+", candidate) != re.findall(r"\d+", current)):
            break
        current = candidate
        rounds += 1
    return current, rounds


def repair_rules(text: str, *, repair_encoding: bool = True) -> tuple[str, list[str]]:
    """Apply safe reversible text repair and standard AutoCAD escape expansion."""
    # An encoding candidate may already have repaired this text. Do not decode
    # a second time after a VNI/TCVN mapping has been selected.
    repaired, rounds = repair_mojibake(text) if repair_encoding else (text, 0)
    applied: list[str] = []
    if rounds:
        applied.append(f"UTF-8 mojibake recovery ({rounds} round(s))")
    normalized = nfc(repaired)
    if normalized != repaired:
        repaired = normalized
        applied.append("Unicode NFC normalization")
    # AutoCAD %%C is diameter, %%D is degrees, and %%P is plus/minus.
    for pattern, replacement, label in (
        (r"%%[cC]", "\u00d8", "AutoCAD %%C -> diameter sign"),
        (r"%%[dD]", "\u00b0", "AutoCAD %%D -> degree sign"),
        (r"%%[pP]", "\u00b1", "AutoCAD %%P -> plus/minus sign"),
    ):
        repaired, count = re.subn(pattern, replacement, repaired)
        if count:
            applied.append(label)
    return repaired, applied


def looks_suspicious(text: str) -> bool:
    if not text or not text.strip():
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    ocr_noise = (
        len(lines) >= 6
        and sum(len(line) <= 3 for line in lines) / len(lines) >= 0.75
        and sum(not any(char.isalpha() for char in line) for line in lines) >= 2
    )
    return bool(
        _CAD_ESCAPE.search(text) or _MOJIBAKE.search(text)
        or _BROKEN_VIETNAMESE.search(text) or _HALFWIDTH.search(text)
        or _CONTROL.search(text) or "\ufffd" in text or ocr_noise
        or _has_legacy_cad_glyphs(text)
    )


def _has_legacy_cad_glyphs(text: str) -> bool:
    # Ignore formatting prefixes before testing word boundaries; otherwise the
    # underline control %%U can be mistaken as part of the first text token.
    searchable = re.sub(r"%%[uUoOkK]", "", text)
    words = _LEGACY_CAD_WORD.findall(searchable)
    # These are valid after decoding and must not keep an otherwise repaired
    # chunk in the ambiguous-font bucket: È is a valid Vietnamese vowel in
    # "ĐÈN", while Ø by itself is the common CAD diameter symbol (Ø0, Ø12...).
    # Keep detecting Ø when it occurs inside a word such as the legacy "PHOØNG".
    valid_or_technical = {"\u0110\u00c8N", "\u00d8"}
    suspicious_words = [word for word in words if word not in valid_or_technical]
    marker_count = sum(
        sum(char in _LEGACY_CAD_GLYPHS for char in word)
        for word in suspicious_words
    )
    return len(suspicious_words) >= 2 or marker_count >= 3 or any(
        _legacy_term(word) != word for word in re.findall(r"\b[^\W\d_]+\b", searchable))


def _suspicious_legacy_cad_words(text: str) -> list[str]:
    searchable = re.sub(r"%%[uUoOkK]", "", text)
    words = _LEGACY_CAD_WORD.findall(searchable)
    # "ĐÈN" is valid Vietnamese; don't count its È as a remaining legacy glyph.
    valid_or_technical = {"\u0110\u00c8N", "\u00d8"}
    return [word for word in words if word not in valid_or_technical]


def _issue_codes(text: str) -> list[str]:
    """Human-readable repair diagnostics for the per-chunk debug JSON."""
    issues: list[str] = []
    if not text:
        return issues
    repaired, _ = repair_mojibake(text)
    if repaired != text:
        issues.append("mojibake")
    if unicodedata.normalize("NFC", text) != text:
        issues.append("unicode_nfc")
    if _CAD_ESCAPE.search(text):
        issues.append("cad_escape")
    if _CONTROL.search(text):
        issues.append("control_characters")
    if "\ufffd" in text:
        issues.append("replacement_character")
    if _BROKEN_VIETNAMESE.search(text):
        issues.append("possible_font_mapping")
    if _HALFWIDTH.search(text):
        issues.append("possible_halfwidth_text")
    # Mojibake can hide the original CAD glyphs (for example `AÃ‹` -> `AË`).
    # Inspect the recovered byte text too, so the font encoding stays flagged.
    if _has_legacy_cad_glyphs(repaired):
        issues.append("possible_legacy_font")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if (len(lines) >= 6
            and sum(len(line) <= 3 for line in lines) / len(lines) >= 0.75
            and sum(not any(char.isalpha() for char in line) for line in lines) >= 2):
        issues.append("possible_ocr_noise")
    return issues


def _phrase_hits(text: str, phrases: tuple[str, ...]) -> list[str]:
    # CAD uses %%U/%%O/%%K formatting controls immediately before text.
    # Strip those markers and normalize spacing so they do not hide a phrase
    # from the VNI evidence scorer.
    searchable = re.sub(r"%%[uUoOkK]", "", text)
    upper = re.sub(r"\s+", " ", unicodedata.normalize("NFC", searchable).upper())
    return [
        phrase for phrase in phrases
        if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", upper)
    ]


def _repair_vni_context(text: str) -> tuple[str, list[str]]:
    """Fix a few well-supported VNI/OCR forms without editing other words."""
    repairs: list[str] = []
    contextual_terms = (
        (r"(?<!\w)v" + "\u00f2" + r"\s+tr" + "\u00ed" + r"(?!\w)",
         "v\u1ecb tr\u00ed", "vni_context_vi_tri"),
        (r"(?<!\w)" + "\u0111\u00f2nh" + r"(?!\w)",
         "\u0111\u1ecbnh", "vni_context_dinh"),
        # Common CAD legacy-font spellings seen in MEP drawings.
        (r"(?<!\w)T\u00c6\s+L\u1ec6(?!\w)",
         "T\u1ef7 L\u1ec7", "vni_context_ty_le"),
        # Thorn is sometimes used in these drawings where the diameter symbol
        # should be; restrict the substitution to a symbol immediately before
        # a dimension so ordinary prose is not changed.
        (r"\u00de(?=\s*\d)", "\u00d8", "cad_diameter_symbol"),
    )
    for pattern, replacement, label in contextual_terms:
        def preserve_case(match: re.Match[str], value: str = replacement) -> str:
            source = match.group(0)
            if source.isupper():
                return value.upper()
            if source[:1].isupper():
                return value[:1].upper() + value[1:]
            return value

        text, count = re.subn(pattern, preserve_case, text, flags=re.IGNORECASE)
        if count:
            repairs.append(label)
    return text, repairs


def _text_invariants_match(source: str, candidate: str) -> bool:
    """Protect dimensions, technical identifiers, and drawing line layout."""
    return (
        re.findall(r"\d+", candidate) == re.findall(r"\d+", source)
        and _TECH_TOKEN.findall(candidate) == _TECH_TOKEN.findall(source)
        and candidate.count("\n") == source.count("\n")
    )


def _candidate_metrics(text: str, terms: tuple[str, ...]) -> dict:
    legacy_words = _suspicious_legacy_cad_words(text)
    return {
        "phrase_hits": _phrase_hits(text, terms),
        "mojibake_markers": len(_MOJIBAKE.findall(text)),
        "legacy_glyphs": sum(char in _LEGACY_CAD_GLYPHS for char in text),
        "legacy_words": len(legacy_words),
        "broken_vietnamese": len(_BROKEN_VIETNAMESE.findall(text)),
        "halfwidth_chars": len(_HALFWIDTH.findall(text)),
        "control_chars": len(_CONTROL.findall(text)),
    }


def _candidate_score(metrics: dict) -> int:
    return (
        len(metrics["phrase_hits"]) * 5
        - metrics["mojibake_markers"] * 5
        - metrics["legacy_words"] * 3
        - metrics["broken_vietnamese"] * 3
        - metrics["halfwidth_chars"] * 3
        - metrics["control_chars"] * 8
    )


_KNOWN_DAMAGE = _DICTIONARY['verified_exceptions']
_TERM_WORDS = frozenset(word for phrase in _BUILDING_TERMS for word in phrase.split())
_DAMAGED_PHRASE = re.compile(
    r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(_KNOWN_DAMAGE, key=len, reverse=True))) + r")(?!\w)"
)
_LOCKED = re.compile(
    r"(?im)^(?:[A-Z]{1,3}\d+:\s*)?[ \t]*=[^\n]*|(?:https?://|[A-Z]:\\|\\\\)\S+"
    r"|\b(?:TCVN|QCVN|ISO|ASTM)\s+[\w.:/-]+|\S*\d\S*|%%[A-Za-z]"
)


def _cad_symbols(text):
    symbols = {"c": "Ø", "d": "°", "p": "±"}
    return _CAD_ESCAPE.sub(lambda m: symbols[m[0][-1].lower()], text)


def _safe_change(raw, corrected, cad):
    if cad:
        raw = _cad_symbols(raw)
    raw = unicodedata.normalize("NFC", raw)
    corrected = unicodedata.normalize("NFC", corrected)
    if "×" in raw and raw.count("×") != corrected.count("×"):
        # TCVN3 uses the multiplication glyph for ì. Require the exact decoded word.
        def decode_operator(match):
            word = match[0].translate(_TCVN3_MAP)
            return word if word.upper() in _TERM_WORDS and word in corrected else match[0]
        raw = re.sub(r"\b[^\W\d_]+×[^\W\d_]+\b", decode_operator, raw)
    return (technical_match(raw, corrected) and _LOCKED.findall(raw) == _LOCKED.findall(corrected)
            and _text_invariants_match(raw, corrected))


def _context_repair(text, stage):
    if stage == "ocr":
        from core.ocr.phrase_review import complete
        text = complete(text)
        text = re.sub(r"\bCa đi(?=\s+\d+(?:\s*-\s*\d+)?\s+cánh\b)", "Cửa đi", text)
        text = re.sub(r"\bCông trinh(?=\s*:)", "Công trình", text)
        text = re.sub(r"\bMÔ TÁ(?=\s*-\s*Description\b)", "MÔ TẢ", text)
    if stage in {"ocr", "pdf_text"}:
        text = re.sub(r"\b([Kk]) +t +q(?:uả| +ả) +(?:tín +toán|ính +oán)\b",
                      lambda m: m[1] + "ết quả tính toán", text)
        text = re.sub(r"(?<=kết quả tính toán như) +au(?=\s*:)", " sau", text, flags=re.I)
    return text


def _repair_fragments(text):
    pieces = []
    start = 0
    for match in _LOCKED.finditer(text):
        pieces.append(_DAMAGED_PHRASE.sub(lambda m: _KNOWN_DAMAGE[m[0]], text[start:match.start()]))
        pieces.append(match[0])
        start = match.end()
    pieces.append(_DAMAGED_PHRASE.sub(lambda m: _KNOWN_DAMAGE[m[0]], text[start:]))
    return "".join(pieces)


def _legacy_term(word, *, contextual=False):
    mapped = _VNI_SEQUENCE.sub(lambda m: _VNI_MAP[m[0]], word)
    return mapped if mapped.upper() in (_TERM_WORDS if contextual else _BUILDING_TERMS) else word


_LEGACY_TOKEN = re.compile(r"(?<![\w./@-])[a-zA-ZÀ-ỹµ¸¶·¹®§«»×]+(?![\w/@-])")
_TCVN_SIGNAL = re.compile(r"[µ¸¶·¹®§«»]|[a-zA-Z]×[a-zA-Z]|[A-Z]Æ[A-Z]")


def _recover_terms(value, verified):
    """Require a complete dictionary phrase for unmarked legacy encodings."""
    if not (_TCVN_SIGNAL.search(value) or _VNI_SEQUENCE.search(value)):
        return value
    tokens = list(_LEGACY_TOKEN.finditer(value))
    edits = []
    for i, token in enumerate(tokens):
        if edits and token.start() < edits[-1][1]:
            continue
        for j in range(min(i+4, len(tokens)), i, -1):
            group = tokens[i:j]
            if any(not re.fullmatch(r"[ \t]+", value[a.end():b.start()]) for a, b in zip(group, group[1:])):
                continue
            phrase = value[token.start():group[-1].end()]
            if len(phrase) > 90:
                continue
            candidates = set()
            if verified != "tcvn3" and _VNI_SEQUENCE.search(phrase):
                candidates.add(_VNI_SEQUENCE.sub(lambda m: _VNI_MAP[m[0]], phrase))
            if verified != "vni" and _TCVN_SIGNAL.search(phrase):
                decoded = phrase.translate(_TCVN3_MAP)
                candidates.add(decoded.upper() if phrase.isupper() else decoded)
            matches = [s for s in candidates if s != phrase and " ".join(s.upper().split()) in _BUILDING_TERMS]
            if len(matches) == 1:
                edits.append((token.start(), group[-1].end(), matches[0]))
                break
    for start, end, replacement in reversed(edits):
        value = value[:start] + replacement + value[end:]
    return value


_CAD_WORD = re.compile(r"[^\W\d_]+")
_CAD_SHX = re.compile(r"(?<![\w/])(?:[A-Z]|/[DMFSRJXdmfsrjx{}])+?(?![\w/])")
_CAD_TONES = dict(F="\u0300", S="\u0301", R="\u0309", X="\u0303", J="\u0323")
_CAD_SHAPES = {"A": "Â", "E": "Ê", "O": "Ô"}
_CAD_SPECIAL = {"D": "Đ", "}": "Ư", "{": "Ơ"}
_CAD_MARK = re.compile(r"[ÑñÖöØøÙùÛûÏïËëÄäÅåÆæ]|[AaEe][ÀÁÂÃÈÉÊàáâãèéê]|[Oo][Ââ]|[ｦ-ﾟ｡-･]")


def _shx_token(match):
    token = match[0]
    if "/" not in token:
        return token
    result = []
    for part in re.findall(r"/.|.", token):
        if not part.startswith("/"):
            result.append(part)
            continue
        code = part[1].upper()
        if code in _CAD_SPECIAL:
            result.append(_CAD_SPECIAL[code])
        elif code == "M" and result and result[-1] in _CAD_SHAPES:
            result[-1] = _CAD_SHAPES[result[-1]]
        elif code in _CAD_TONES and result and result[-1] in "AEIOUYÂÊÔƠƯ":
            result[-1] = nfc(result[-1] + _CAD_TONES[code])
        else:
            return token
    value = "".join(result)
    # Some schedule fonts attach the tone to the first glyph of ƯƠ.
    value = re.sub(r"([ỪỨỬỮỰ])Ơ", lambda m: "Ư" + "ỜỚỞỠỢ"["ỪỨỬỮỰ".index(m[1])], value)
    return value if len(value) > 1 and not value.isascii() else token


@lru_cache(maxsize=16384)
def _cad_word(word):
    if word.isascii() or len(word) > 64:
        return word
    # OA and OE plus a tone can be valid Unicode (HOÀNG, THOÁT).
    if word.upper() in {"OÁNG", "SOÁ", "NOÁI", "COÁT", "OÁP", "DOÁC", "MOÁI", "TOÁI",
                        "BOÁ", "BOÀN", "UOÁN", "MOÁC", "COÁ", "GOÁI", "KHOÁI", "BUOÀNG",
                        "LOÁI", "LOÃ", "GOÃ", "CHOÃ", "MOÃI", "TROÀNG", "VOÀNG"}:
        return _VNI_SEQUENCE.sub(lambda m: _VNI_MAP[m[0]], word)
    if re.search(r"[Oo][ÀÁàá]", word) and not _CAD_MARK.search(word):
        return word
    if word.casefold() in {"vò", "sôn"}:
        return word
    if not _CAD_MARK.search(word) and not re.search(r"[aeiouyAEIOUY][ÕõÜü]", word):
        return word
    mapped = _VNI_SEQUENCE.sub(lambda m: _VNI_MAP[m[0]], word)
    if mapped == word or len(mapped) < 2 and word.upper() not in {"ÔÛ", "OÂ", "ÔÙ"}:
        return word
    return mapped


def _cad_recover(text, title):
    # A slash denotes a modifier only in the legacy schedule alphabet.
    shx = "vn_vni" in title.lower() or text.count("/M/") >= 2
    vni = bool(re.search(r"vni|font=V(?:HELV|AVO|ARIAL)", title, re.I))
    tcvn = bool(re.search(r"font=(?:VHARIAL|Cicarlnh|\.VN)", title, re.I)) or bool(
        re.search(r"[a-z]Æ[a-z]|[a-z]»[a-z]", text) and re.search(r"®[a-zµ-ÿ]", text))
    def convert(line):
        if re.search(r"(?:https?://|\\\\|[A-Za-z]:\\|^\s*=|\b[A-Za-z]\s*=\s*.*[+*/])", line):
            return line
        if tcvn and re.search(r"[®µ¸¶·¹»\xad]|[a-z][ÆÕÊäãÇÞÐ][a-z]", line):
            def translate_word(match):
                word = match[0]
                decoded = word.translate(_TCVN3_MAP)
                if any(c.islower() for c in word) and decoded.isalpha():
                    return decoded
                return word
            candidate = re.sub(r"(?<!\w)[A-Za-z\x80-\xff]+(?!\w)", translate_word, line)
            if candidate != line and _safe_change(line, candidate, False):
                return candidate
        if re.search(r"[\x80-\xff]{8,}", line):
            # Avoid interpreting Chinese CAD byte strings as Vietnamese accents.
            def gb_text(m):
                try:
                    value = m[0].encode("latin1").decode("gb2312")
                except UnicodeError:
                    return m[0]
                return value if re.fullmatch(r"[\u4e00-\u9fff]{4,}", value) else m[0]
            line = re.sub(r"[\x80-\xff]{8,}", gb_text, line)
            if re.search(r"[\x80-\xff]{8,}", line):
                return line
        if shx and "/" in line:
            line = _CAD_SHX.sub(_shx_token, line)
        if _HALFWIDTH.search(line):
            try:
                restored = _HALFWIDTH.sub(lambda m: m[0].encode("cp932").decode("latin1"), line)
                if len(_VNI_SEQUENCE.findall(restored)) >= (1 if shx else 2) and re.search(r"[A-Za-z]", restored):
                    line = restored
            except UnicodeError:
                pass
        legacy = vni or bool(_CAD_MARK.search(line))
        def replace(match):
            word = match[0]
            if (match.start() and line[match.start()-1].isdigit()) or (
                    match.end() < len(line) and line[match.end()].isdigit()):
                return word
            if legacy:
                if re.fullmatch(r"(?:CH|T|TH|G|Đ|D|K|V|H|M|B)Æ(?:NH|M|U)?", word):
                    return word.replace("Æ", "Ỉ")
                if word == "ÑÔN":
                    return "ĐƠN"
            value = _cad_word(word)
            return value.replace("ƯÔ", "ƯƠ").replace("ưô", "ươ") if value != word else word
        mapped = _CAD_WORD.sub(replace, line)
        mapped = re.sub(r"\bĐÔN V[ÒỊ]\b", "ĐƠN VỊ", mapped)
        mapped = re.sub(r"\bĐƠN VÒ\b", "ĐƠN VỊ", mapped)
        mapped = re.sub(r"\bHOÀ SÔ\b", "HỒ SƠ", mapped)
        mapped = re.sub(r"\bSÔN TÓNH\b", "SƠN TĨNH", mapped)
        mapped = re.sub(r"\bTAY VÒN\b", "TAY VỊN", mapped)
        mapped = re.sub(r"\bVÒ(?= TRÍ\b)", "VỊ", mapped)
        mapped = re.sub(r"\bHOÀ(?= (?:NƯỚC|BƠI|SƠ)\b)", "HỒ", mapped)
        mapped = re.sub(r"\bCHOÁNG(?= (?:THẤM|CHÁY|SÉT|MỐI)\b)", "CHỐNG", mapped)
        if _safe_change(line, mapped, False):
            return mapped
        # A separator can attach a word to a protected number (443,TÔØ or T3->TAÀNG).
        # Validate each run independently, keeping separators and decimal commas intact.
        runs = re.split(r"(->|(?<=\w),(?=[^\W\d_])|:(?=\d)|(?<!\S)[^\W\d_]+[<>]?=\S+)", line)
        if len(runs) > 1:
            return "".join(convert(part) if i % 2 == 0 else part for i, part in enumerate(runs))
        return line
    return "\n".join(convert(line) for line in text.split("\n"))


def _source_repair(text: str, provenance: dict) -> tuple[str, list[str], dict]:
    local = _repair_fragments(text)
    rules = ["known_damaged_phrases"] if local != text else []
    verified = str(provenance.get("verified_encoding", "")).casefold()

    def recover(match):
        word = match[0]
        if _MOJIBAKE.search(word):
            word = repair_mojibake(word)[0]
        if not word.isalpha() or verified not in {"", "vni"}:
            return word
        if verified == "vni" and _VNI_SEQUENCE.search(word) and word.casefold() not in {"vò", "sôn"}:
            return _VNI_SEQUENCE.sub(lambda m: _VNI_MAP[m[0]], word)
        return _legacy_term(word, contextual=bool(rules))

    if not provenance.get("verified_glyph_map"):
        # Keep identifiers, paths and formulas opaque while repairing mixed runs.
        def repair_gap(value):
            return re.sub(r"[\w\u0080-\u00ff]+", recover, _recover_terms(value, verified))
        parts, offset = [], 0
        for token in _LOCKED.finditer(local):
            parts.extend((repair_gap(local[offset:token.start()]), token[0]))
            offset = token.end()
        parts.append(repair_gap(local[offset:]))
        repaired = "".join(parts)
        if repaired != local and _safe_change(local, repaired, False):
            rules.append("verified_vni_mapping" if verified == "vni" else "mixed_encoding_recovery")
            local = repaired
    result, extra, diagnostics = _encoding_candidates(local, provenance)
    if rules:
        diagnostics.update(accepted=True, selected_candidate="+".join(rules + extra))
        if "verified_vni_mapping" in rules:
            diagnostics.update(mapping_applied=True, inferred_encoding="vni", confidence=.99)
    return result, rules + extra, diagnostics


def _encoding_candidates(text, provenance):
    """Score independent encoding candidates; preserve raw when evidence is weak."""
    diagnostics = {
        "verified_encoding": provenance.get("verified_encoding"),
        "inferred_encoding": None,
        "mapping_applied": False,
        "legacy_marker_count": sum(char in _LEGACY_CAD_GLYPHS for char in text),
        "vni_phrase_hits_before": [],
        "vni_phrase_hits_after": [],
        "selected_candidate": "raw",
        "candidate_scores": [],
        "accepted": False,
        "confidence": 0.0,
    }

    # Generate independent UTF-8 recovery depths. Later selection compares
    # candidates instead of blindly applying repeated decoding passes.
    layers = [(text, 0)]
    current = text
    for depth in range(1, 3):
        candidate, rounds = repair_mojibake(current, max_rounds=1)
        if candidate == current or not rounds:
            break
        layers.append((candidate, depth))
        current = candidate

    glyph_map = provenance.get("verified_glyph_map")
    if (isinstance(glyph_map, dict) and glyph_map
            and all(isinstance(key, str) and len(key) == 1
                    and isinstance(value, str) and value for key, value in glyph_map.items())):
        mapped = "".join(glyph_map.get(char, char) for char in layers[-1][0])
        if not _text_invariants_match(text, mapped):
            return text, [], diagnostics
        if mapped != text:
            diagnostics.update({"mapping_applied": True, "selected_candidate": "verified_glyph_map",
                                "accepted": True, "confidence": 0.99})
            return mapped, ["verified_glyph_mapping"], diagnostics
        return mapped, [], diagnostics

    encoding = str(provenance.get("verified_encoding", "")).casefold()
    if encoding in {"tcvn3", "vni"}:
        if not (_suspicious_legacy_cad_words(text) or _BROKEN_VIETNAMESE.search(text)
                or _MOJIBAKE.search(text) or (encoding == "tcvn3" and re.search(r"[µ¸¶·¹®§]", text))):
            return text, [], diagnostics
        source, depth = layers[-1]
        if encoding == "tcvn3":
            mapped = source.translate(_TCVN3_MAP)
            rule = "verified_tcvn3_mapping"
        else:
            mapped = _VNI_SEQUENCE.sub(lambda match: _VNI_MAP[match.group(0)], source)
            mapped, context_rules = _repair_vni_context(mapped)
            rule = "verified_vni_mapping"
            diagnostics["vni_contextual_repairs"] = context_rules
        if not _text_invariants_match(text, mapped):
            return text, [], diagnostics
        rules = ([f"UTF-8 mojibake recovery ({depth} round(s))"] if depth else [])
        if mapped != source:
            rules.append(rule)
        diagnostics.update({"inferred_encoding": encoding, "mapping_applied": mapped != source,
                            "selected_candidate": f"verified_{encoding}_depth_{depth}",
                            "accepted": bool(rules), "confidence": 0.99 if rules else 0.0})
        return mapped, rules, diagnostics

    mep_signature = bool(_MEP_SIGNATURE.search(text))
    terms = _VNI_CAD_TERMS + (_VNI_MEP_TERMS if mep_signature else ())
    before_hits = _phrase_hits(text, terms)
    diagnostics["vni_phrase_hits_before"] = before_hits
    is_cad = provenance.get("stage") in {"cad_dxf", "auto-convert"}
    has_legacy = any(_has_legacy_cad_glyphs(candidate) for candidate, _ in layers)

    if is_cad and has_legacy:
        raw_score = _candidate_score(_candidate_metrics(text, terms))
        scored = []
        for source, depth in layers:
            mapped = _VNI_SEQUENCE.sub(lambda match: _VNI_MAP[match.group(0)], source)
            mapped, contextual = _repair_vni_context(mapped)
            replacements = sum(
                match.group(0) != _VNI_MAP[match.group(0)]
                for match in _VNI_SEQUENCE.finditer(source)
            )
            metrics = _candidate_metrics(mapped, terms)
            score = _candidate_score(metrics)
            diagnostics["candidate_scores"].append({
                "candidate": f"utf8_depth_{depth}_plus_vni",
                "score": score,
                "phrase_hit_count": len(metrics["phrase_hits"]),
                "mojibake_markers": metrics["mojibake_markers"],
                "legacy_words": metrics["legacy_words"],
                "replacements": replacements,
            })
            if (_text_invariants_match(text, mapped) and replacements >= 5
                    and len(metrics["phrase_hits"]) >= 4
                    and len(metrics["phrase_hits"]) >= len(before_hits) + 3):
                scored.append((score, len(metrics["phrase_hits"]), -depth,
                               mapped, replacements, metrics, contextual))

        if scored:
            scored.sort(reverse=True, key=lambda item: item[:3])
            score, hit_count, negative_depth, mapped, replacements, metrics, contextual = scored[0]
            residual = sum(metrics[key] for key in (
                "mojibake_markers", "legacy_words", "broken_vietnamese",
                "halfwidth_chars", "control_chars",
            ))
            if score >= raw_score + 12 and residual == 0:
                depth = -negative_depth
                diagnostics.update({
                    "inferred_encoding": "vni",
                    "mapping_applied": True,
                    "selected_candidate": f"utf8_depth_{depth}_plus_vni",
                    "vni_replacements": replacements,
                    "vni_phrase_hits_after": metrics["phrase_hits"],
                    "vni_domain": "mep_plumbing" if mep_signature else None,
                    "vni_mep_phrase_hits_after": (
                        _phrase_hits(mapped, _VNI_MEP_TERMS) if mep_signature else []
                    ),
                    "vni_contextual_repairs": contextual,
                    "accepted": True,
                    "confidence": min(0.97, 0.72 + hit_count * 0.01),
                })
                rules = ([f"UTF-8 mojibake recovery ({depth} round(s))"] if depth else [])
                rules.append("inferred_vni_mapping")
                rules.extend(f"vni_context:{item}" for item in contextual)
                return mapped, rules, diagnostics

        # A partial candidate is more dangerous than the source. Surface its
        # metrics in debug, but do not silently put it into the Silver record.
        return text, [], diagnostics

    # For ordinary UTF-8 mojibake, accept a recovery only when it removes a
    # detected marker and preserves all technical tokens and line breaks.
    valid_baselines = []
    original_damage = len(_MOJIBAKE.findall(text))
    for candidate, depth in layers[1:]:
        metrics = _candidate_metrics(candidate, terms)
        if (_text_invariants_match(text, candidate)
                and metrics["mojibake_markers"] < original_damage):
            valid_baselines.append((candidate, depth, metrics))
    if valid_baselines:
        valid_baselines.sort(key=lambda item: (
            -len(item[2]["phrase_hits"]), item[2]["mojibake_markers"], item[1]
        ))
        repaired, depth, _ = valid_baselines[0]
        diagnostics.update({"selected_candidate": f"utf8_depth_{depth}",
                            "accepted": True, "confidence": 0.95})
        return repaired, [f"UTF-8 mojibake recovery ({depth} round(s))"], diagnostics
    return text, [], diagnostics


def _dictionary_suggestions(text: str) -> list[dict]:
    return list(suggestions(text, _BUILDING_TERMS))


def _suspicious_regions(text: str) -> list[tuple[int, int]]:
    return [(0, len(text))] if looks_suspicious(text) else []


def _strip_debug_provenance(chunk: dict, *, review_state: str = "reviewed") -> None:
    """Keep diagnostic extraction details in the debug JSON only."""
    provenance = chunk.get("provenance")
    if not isinstance(provenance, dict):
        return
    if provenance.get("stage") == "ocr":
        # The diagnostic record has already been written. Only routing needs the stage.
        chunk["provenance"] = {k: provenance[k] for k in ("stage", "archive_member", "member_extension") if k in provenance}
        return
    for key in (
        "confidence", "bbox", "coordinate_space", "model",
        "pdf_font_info", "pdf_text_issues", "pdf_text_method",
        "pdf_embedded_text_raw", "pdf_page_ocr_chunks",
        "verified_encoding", "verified_glyph_map", "cad_text_styles", "cad_font",
    ):
        provenance.pop(key, None)


def _proofread(client, text: str, suggestions: list[dict] | None = None) -> tuple[str, float, str]:
    schema = {
        "type": "object", "additionalProperties": False,
        "required": ["corrected_text", "confidence"],
        "properties": {
            "corrected_text": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }
    system = (
        "B\u1ea1n hi\u1ec7u \u0111\u00ednh v\u0103n b\u1ea3n tr\u00edch xu\u1ea5t t\u1eeb h\u1ed3 s\u01a1 x\u00e2y d\u1ef1ng v\u00e0 b\u1ea3n v\u1ebd k\u1ef9 thu\u1eadt. "
        "Ch\u1ec9 s\u1eeda l\u1ed7i font, l\u1ed7i m\u00e3 h\u00f3a ho\u1eb7c l\u1ed7i ch\u00ednh t\u1ea3 c\u00f3 c\u0103n c\u1ee9 r\u00f5. Gi\u1eef nguy\u00ean to\u00e0n b\u1ed9 "
        "s\u1ed1, k\u00edch th\u01b0\u1edbc, m\u00e3 b\u1ea3n v\u1ebd, t\u00ean ri\u00eang, c\u00f4ng th\u1ee9c, k\u00fd hi\u1ec7u c\u1ea5u ki\u1ec7n v\u00e0 th\u1ee9 t\u1ef1 d\u00f2ng. "
        "Kh\u00f4ng t\u1ef1 suy di\u1ec5n ph\u1ea7n kh\u00f4ng \u0111\u1ecdc \u0111\u01b0\u1ee3c; n\u1ebfu kh\u00f4ng ch\u1eafc, tr\u1ea3 nguy\u00ean v\u0103n v\u1edbi confidence th\u1ea5p. "
        "Ch\u1ec9 tr\u1ea3 JSON \u0111\u00fang schema."
    )
    suggestion_context = ""
    if suggestions:
        candidates = "; ".join(
            f"{item['raw']} -> {item['candidate']}" for item in suggestions[:12]
        )
        suggestion_context = (
            "\nC\u1ee5m OCR g\u1ea7n v\u1edbi thu\u1eadt ng\u1eef x\u00e2y d\u1ef1ng: " + candidates
            + ". Ch\u1ec9 d\u00f9ng n\u1ebfu c\u00e2u v\u00e0 ng\u1eef c\u1ea3nh x\u00e1c nh\u1eadn; n\u1ebfu kh\u00f4ng th\u00ec gi\u1eef nguy\u00ean."
        )
    prompt = (
        "Hi\u1ec7u \u0111\u00ednh \u0111o\u1ea1n sau. Tr\u1ea3 nguy\u00ean v\u0103n n\u1ebfu kh\u00f4ng th\u1ec3 kh\u00f4i ph\u1ee5c ch\u1eafc ch\u1eafn. "
        "Confidence l\u00e0 \u0111\u1ed9 ch\u1eafc ch\u1eafn c\u1ee7a to\u00e0n b\u1ed9 b\u1ea3n s\u1eeda."
        + suggestion_context + "\n\n" + text
    )
    response = client.request("/api/chat", {
        "model": client.model, "stream": False, "format": schema,
        "keep_alive": "5m",
        "options": {"temperature": 0, "num_predict": 1200, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }, timeout=120)
    data = json.loads(response["message"]["content"])
    corrected = data["corrected_text"]
    confidence = float(data["confidence"])
    if not isinstance(corrected, str) or not 0 <= confidence <= 1:
        raise ValueError("Ollama returned invalid proofreading output")
    return corrected, confidence, json.dumps({
        "prompt_eval_count": response.get("prompt_eval_count", 0),
        "eval_count": response.get("eval_count", 0),
    })


def clean_silver(silver: Path, *, output_path: Path | None = None,
                 model: str | None = None, max_calls: int = 30,
                 confidence_threshold: float = 0.90) -> dict:
    """Repair Silver chunks; keep original text and decisions in a debug JSON file."""
    target = output_path or silver
    target.parent.mkdir(parents=True, exist_ok=True)
    debug_path = (
        target.with_name("text_corrections.json") if output_path is None
        else target.with_name(target.stem + ".text_corrections.json")
    )
    if debug_path.resolve() in {silver.resolve(), target.resolve()}:
        raise ValueError("Debug JSON path must not overwrite the Silver input or output")
    temp_path = target.with_suffix(target.suffix + ".correcting.tmp")
    debug_temp_path = debug_path.with_suffix(debug_path.suffix + ".correcting.tmp")
    unknown_path = target.with_name("unknown_fonts.jsonl" if output_path is None
                                    else target.stem + ".unknown_fonts.jsonl")
    if unknown_path.resolve() in {silver.resolve(), target.resolve()}:
        raise ValueError("Font report must not overwrite Silver data")
    unknown_temp = unknown_path.with_suffix(".jsonl.correcting.tmp")
    unknown_count = 0
    client = None
    calls = changed = rejected = flagged = llm_errors = 0
    input_tokens = output_tokens = 0
    total_chunks = eligible_chunks = unresolved = rule_changed = nfc_changed = 0
    issue_counts: Counter[str] = Counter()
    debug_record_count = 0

    def write_debug_record(stream, item: dict) -> None:
        nonlocal debug_record_count
        if debug_record_count:
            stream.write(",\n")
        stream.write(json.dumps(item, ensure_ascii=False))
        debug_record_count += 1

    review_fonts = Counter()
    with silver.open(encoding="utf-8-sig") as source, \
            unknown_temp.open("w", encoding="utf-8", newline="\n") as unknown, \
            temp_path.open("w", encoding="utf-8", newline="\n") as output, \
            debug_temp_path.open("w", encoding="utf-8", newline="\n") as debug:
        debug_header = {
            "format_version": 1,
            "source_file": str(silver),
            "output_file": str(target),
        }
        debug.write(json.dumps(debug_header, ensure_ascii=False)[:-1] + ',"records":[\n')
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            outer_extension = Path(record.get("file_name") or "").suffix.casefold()
            for chunk in record.get("chunks") or []:
                total_chunks += 1
                raw = chunk.get("content")
                if not isinstance(raw, str):
                    continue
                meta = chunk.get("provenance")
                if isinstance(meta, dict) and meta.get("aero"):
                    continue
                nfc_changed += nfc(raw) != raw
                provenance = chunk.get("provenance") or {}
                if not isinstance(provenance, dict):
                    provenance = {}
                extension = outer_extension
                if outer_extension in {".zip", ".7z", ".rar"} and provenance.get("archive_member"):
                    extension = provenance.get("member_extension") or Path(provenance["archive_member"]).suffix.casefold()
                if provenance.get("stage") == "cad_proxy_inventory":
                    continue
                eligible = (
                    extension in {
                        ".dwg", ".bak", ".dxf", ".pdf", ".xps",
                        ".doc", ".docx", ".xls", ".xlsx", ".xlsm",
                        ".ppt", ".pptx", ".txt", ".csv", ".rtf",
                        ".odt", ".ods", ".odp", ".xml", ".html", ".htm",
                        ".json", ".md", ".log",
                        ".zip", ".rar", ".7z", ".tmp",
                    }
                    or provenance.get("stage") == "ocr"
                    or provenance.get("stage") == "emf_text"
                    or provenance.get("verified_encoding")
                    or provenance.get("verified_glyph_map")
                    or provenance.get("pdf_text_issues")
                    or provenance.get("cad_font")
                    or nfc(raw) != raw
                    or _MOJIBAKE.search(raw)
                    or _TCVN_SIGNAL.search(raw)
                    or _VNI_SEQUENCE.search(raw)
                    or _DAMAGED_PHRASE.search(raw)
                    or _has_legacy_cad_glyphs(raw)
                    or "\ufffd" in raw
                )
                if not eligible:
                    continue
                eligible_chunks += 1
                stage = provenance.get("stage")
                is_cad = stage == "cad_dxf" or extension in {".dwg", ".bak", ".dxf"} or bool(provenance.get("cad_font"))
                baseline = nfc(raw)
                if is_cad:
                    baseline = re.sub(r"%%[uUoOkK]", "", baseline)
                if is_cad and not provenance.get("verified_glyph_map") and provenance.get("verified_encoding") != "tcvn3":
                    baseline = _cad_recover(baseline, (chunk.get("section_title") or "") + " " +
                                            str((provenance.get("cad_font") or {}).get("font", "")))
                source_text, source_rules, encoding_analysis = _source_repair(baseline, provenance)
                if baseline != nfc(raw):
                    source_rules.insert(0, "cad_legacy_runs")
                if nfc(raw) != raw:
                    source_rules.insert(0, "Unicode NFC normalization")
                contextual = _context_repair(source_text, stage)
                if contextual != source_text and _safe_change(raw, contextual, is_cad):
                    source_text = contextual
                    source_rules.append("contextual_phrase")
                exact = raw in _KNOWN_DAMAGE and source_text == _KNOWN_DAMAGE[raw]
                issues = _issue_codes(raw)
                if "contextual_phrase" in source_rules:
                    issues.append("contextual_phrase")
                if "known_damaged_phrases" in source_rules:
                    issues.append("known_damaged_phrases")
                fonts = set()
                cad = provenance.get("cad_font") or {}
                if cad.get("font") and not provenance.get("verified_encoding"):
                    fonts.add(cad["font"])
                for font in provenance.get("pdf_font_info") or []:
                    if not font.get("legacy_encoding") and not font.get("has_to_unicode"):
                        fonts.add(font.get("name") or "unknown")
                if fonts and (issues or provenance.get("pdf_text_issues") or cad.get("font_available") is False):
                    review_fonts.update(fonts)
                    encoding_analysis["fonts_to_review"] = sorted(fonts)
                    issues.append("font_review")
                for pdf_issue in provenance.get("pdf_text_issues", []):
                    if pdf_issue == "legacy_font_without_to_unicode":
                        issues.append("possible_legacy_font")
                    elif pdf_issue not in issues:
                        issues.append(str(pdf_issue))
                suggestion_text = re.sub(r"%%[uUoOkK]", "", source_text)
                dictionary_suggestions = (
                    _dictionary_suggestions(suggestion_text)
                    if provenance.get("stage") in {"ocr", "cad_dxf", "auto-convert"}
                    or extension in {".dwg", ".bak", ".dxf"}
                    else []
                )
                if dictionary_suggestions:
                    issues.append("construction_term_suggestion")
                issue_counts.update(issues)
                suspicious = bool(issues)
                # Encoding selection has already happened above; a second
                # UTF-8 recovery here could damage the selected VNI result.
                rule_text, rules = repair_rules(source_text, repair_encoding=False)
                if exact or not is_cad:
                    rule_text, rules = source_text, []
                    if is_cad and _CAD_ESCAPE.search(source_text):
                        rule_text = _cad_symbols(source_text)
                        rules.append("cad_symbols")
                rules = source_rules + rules
                rule_changed += rule_text != raw
                remaining_issues = _issue_codes(rule_text)
                budget_exhausted = max_calls > 0 and calls >= max_calls
                blocked_issues = {
                    "possible_font_mapping", "possible_pdf_glyph_mapping",
                    "possible_legacy_font", "possible_halfwidth_text",
                    "mojibake", "control_characters", "replacement_character",
                    "possible_ocr_noise",
                }
                can_proofread = bool(model and not is_cad and not exact and not fonts
                                     and not any(item.get("review_only") for item in dictionary_suggestions)
                                     and extension not in {".zip", ".rar", ".7z", ".tmp"}
                                     and (remaining_issues or dictionary_suggestions)
                                     and not blocked_issues.intersection(remaining_issues))
                if not suspicious and not rules:
                    write_debug_record(debug, {
                        "line": line_no,
                        "document_id": record.get("document_id"),
                        "version_id": record.get("version_id"),
                        "file_name": record.get("file_name"),
                        "file_path": record.get("file_path"),
                        "chunk_no": chunk.get("chunk_no"),
                        "section_title": chunk.get("section_title"),
                        "stage": provenance.get("stage", "extractor"),
                        "raw": raw, "rule_corrected": source_text,
                        "llm_corrected": None, "final_corrected": raw,
                        "confidence": provenance.get("confidence"),
                        "decision": "unchanged_no_anomaly",
                        "rules": source_rules, "provenance": provenance,
                        "encoding_analysis": encoding_analysis,
                        "dictionary_suggestions": dictionary_suggestions,
                    })
                    _strip_debug_provenance(chunk)
                    continue
                if suspicious:
                    flagged += 1
                corrected = rule_text
                confidence = (
                    encoding_analysis.get("confidence", 0.0)
                    if encoding_analysis.get("accepted")
                    else (1.0 if rules and not remaining_issues else (0.65 if rules else 0.0))
                )
                if rules and remaining_issues:
                    decision = "rules_partial_needs_manual_review"
                else:
                    decision = "rules_only" if rules else "needs_manual_review_ai_disabled"
                if "inferred_vni_mapping" in rules:
                    decision = "inferred_vni_mapping_reviewable"
                    confidence = encoding_analysis.get("confidence", 0.0)
                if dictionary_suggestions and not rules:
                    decision = "construction_term_suggestions_manual_review"
                if remaining_issues and blocked_issues.intersection(remaining_issues):
                    decision = "needs_manual_review_ambiguous_glyphs"
                    confidence = 0.0
                llm_candidate = None
                llm_error = None
                if can_proofread and (max_calls == 0 or calls < max_calls):
                    try:
                        if client is None:
                            from core.ai.ai_client import OllamaClient
                            client = OllamaClient(model)
                        calls += 1
                        candidate, confidence, usage_json = _proofread(
                            client, rule_text, dictionary_suggestions
                        )
                        llm_candidate = candidate
                        usage = json.loads(usage_json)
                        input_tokens += usage.get("prompt_eval_count", 0) or 0
                        output_tokens += usage.get("eval_count", 0) or 0
                        if (candidate.strip()
                                and re.findall(r"\d+", candidate) == re.findall(r"\d+", rule_text)
                                and _TECH_TOKEN.findall(candidate) == _TECH_TOKEN.findall(rule_text)
                                and candidate.count("\n") == rule_text.count("\n")
                                and confidence >= confidence_threshold
                                and not _issue_codes(candidate)):
                            corrected = candidate
                            decision = "llm_accepted"
                        else:
                            confidence = min(confidence, 0.89)
                            decision = "llm_rejected_or_low_confidence"
                            rejected += 1
                    except Exception as error:
                        confidence = 0.0
                        decision = "llm_error_rules_retained" if rule_text != raw else "llm_error_raw_retained"
                        llm_error = f"{type(error).__name__}: {error}"
                        llm_errors += 1
                        rejected += 1
                elif can_proofread and budget_exhausted:
                    decision = "needs_llm_limit_reached"
                    rejected += 1
                elif remaining_issues:
                    rejected += 1

                final_issues = _issue_codes(corrected)
                critical_remaining = blocked_issues.intersection(final_issues)
                if corrected != raw and (
                    not _safe_change(baseline, corrected, is_cad)
                    or critical_remaining
                    or (fonts and not exact and "inferred_vni_mapping" in rules
                        and len(encoding_analysis.get("vni_phrase_hits_after", [])) < 2)
                    or (not exact and any(term in raw and corrected.count(term) < raw.count(term)
                                          for term in _BUILDING_TERMS))
                ):
                    # Never publish a partial font/encoding repair as clean
                    # Silver text. Keep the attempted result in debug only.
                    corrected = baseline
                    final_issues = _issue_codes(corrected)
                    confidence = 0.0
                    decision = "partial_cad_recovery" if baseline != nfc(raw) else "raw_retained_unresolved_encoding"
                if dictionary_suggestions and (corrected == raw or _dictionary_suggestions(corrected)):
                    final_issues.append("construction_term_suggestion")
                for issue in issues:
                    if (issue == "font_review" or (issue == "possible_legacy_font" and
                            "legacy_font_without_to_unicode" in (provenance.get("pdf_text_issues") or []))
                            or issue in (provenance.get("pdf_text_issues") or [])):
                        if issue not in final_issues and (corrected == raw or not encoding_analysis.get("mapping_applied")):
                            final_issues.append(issue)
                unresolved += bool(final_issues)
                font_issues = set(final_issues).intersection({
                    "font_review", "possible_legacy_font", "possible_font_mapping",
                    "possible_pdf_glyph_mapping", "replacement_character", "missing_unicode_map",
                    "control_characters", "mojibake",
                })
                if font_issues:
                    unknown_count += 1
                    print(json.dumps(dict(file_path=record.get("file_path"),
                                          file_name=record.get("file_name"),
                                          member=provenance.get("archive_member"),
                                          page=chunk.get("page_number"), chunk_no=chunk.get("chunk_no"),
                                          fonts=sorted(fonts), issues=sorted(font_issues)),
                                     ensure_ascii=False), file=unknown)

                corrected = nfc(corrected)
                write_debug_record(debug, {
                    "line": line_no,
                    "document_id": record.get("document_id"),
                    "version_id": record.get("version_id"),
                    "file_name": record.get("file_name"),
                    "file_path": record.get("file_path"),
                    "chunk_no": chunk.get("chunk_no"),
                    "section_title": chunk.get("section_title"),
                    "stage": provenance.get("stage", "extractor"),
                    "raw": raw, "rule_corrected": rule_text,
                    "llm_corrected": llm_candidate,
                    "final_corrected": corrected,
                    "confidence": confidence,
                    "decision": decision,
                    "llm_error": llm_error,
                    "rules": rules,
                    "issues": issues,
                    "remaining_issues": final_issues,
                    "provenance": chunk.get("provenance"),
                    "encoding_analysis": encoding_analysis,
                    "dictionary_suggestions": dictionary_suggestions,
                })
                if corrected != raw:
                    chunk["content"] = corrected
                    changed += 1
                _strip_debug_provenance(
                    chunk, review_state="corrected" if corrected != raw else "raw_retained"
                )
            if outer_extension in {".dwg", ".bak", ".dxf", ".zip", ".rar", ".7z"}:
                from .cad_search import compact
                compact(record, outer_extension)
            output.write(json.dumps(normalize_record(record), ensure_ascii=False) + "\n")

        summary = {
            "flagged": flagged,
            "changed": changed,
            "rejected": rejected,
            "calls": calls,
            "llm_errors": llm_errors,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_chunks": total_chunks,
            "nfc_changed": nfc_changed,
            "font_review_chunks": unknown_count,
            "eligible_chunks": eligible_chunks,
            "unresolved": unresolved,
            "rule_changed": rule_changed,
            "issues": dict(issue_counts),
            "fonts_to_review": dict(review_fonts.most_common()),
        }
        debug.write("\n],\"summary\":" + json.dumps(summary, ensure_ascii=False, indent=2) + "}\n")

    temp_path.replace(target)
    debug_temp_path.replace(debug_path)
    unknown_temp.replace(unknown_path)
    if client is not None:
        try:
            client.unload()
        except Exception:
            pass
    return {**summary, "debug_file": str(debug_path)}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="S\u1eeda m\u00e3 h\u00f3a v\u0103n b\u1ea3n trong Silver JSONL; l\u01b0u raw v\u00e0 debug ri\u00eang."
    )
    parser.add_argument("--silver", required=True, type=Path, help="JSONL ngu\u1ed3n c\u1ea7n hi\u1ec7u ch\u1ec9nh")
    parser.add_argument("--out", required=True, type=Path, help="JSONL k\u1ebft qu\u1ea3 m\u1edbi; kh\u00f4ng ghi \u0111\u00e8 ngu\u1ed3n")
    parser.add_argument("--model", help="T\u00ean model Ollama; b\u1ecf tr\u1ed1ng \u0111\u1ec3 ch\u1ec9 d\u00f9ng thu\u1eadt to\u00e1n")
    parser.add_argument("--max-calls", type=int, default=30, help="Gi\u1edbi h\u1ea1n l\u01b0\u1ee3t Ollama; 0 l\u00e0 kh\u00f4ng gi\u1edbi h\u1ea1n")
    args = parser.parse_args()
    if args.max_calls < 0:
        parser.error("--max-calls ph\u1ea3i t\u1eeb 0 tr\u1edf l\u00ean")
    report = clean_silver(
        args.silver.resolve(strict=True), output_path=args.out.resolve(),
        model=args.model, max_calls=args.max_calls,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
