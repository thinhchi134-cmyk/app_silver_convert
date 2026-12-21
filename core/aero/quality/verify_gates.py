"""Phase 08 verify gates — port tối thiểu từ legacy, tuân isolation AERO.

Isolation (C29): module này KHÔNG import core.ocr/core.processing/core.ai —
mọi gate là bản port thuần (copy logic, đối chiếu với bản gốc bằng
tests/test_aero_verify_gates.py, tests được phép import legacy).

Nguồn port:
- core/ai/ocr_diacritic.py — fold, marked, subsequence, digits, check_diacritic,
  check_fill, check_fill_word, _plausible, _KNOWN_GOOD (tokens TERMS drawing)
- core/ocr/hybrid_review.py — _plain, _language, _ENGLISH/_VIETNAMESE,
  _supports_change
- core/processing/correction_rules.py — technical_match, distance, closest,
  suggestions + regex bảo vệ (_SYMBOLS/_UNIT/_LABEL/_VARIABLE/_FORMULA/_WORD)
- core/ocr/ensemble.py — plain_word, _invariant, _similarity, _has_mark,
  _match_case, _PLAIN_ONLY,TERMS snapshot, merge_line (bỏ phiếu skeleton tối
  thiểu — không có dictionary_fix/vote nhỏ bên trong)
- core/ocr/drawing.py — TERMS snapshot (hợp nhất theo AUDIT §9.3; quyết định
  hai nguồn ghi DECISION_LOG C34)

Từ điển: core/processing/correction_dictionary.json — ĐỌC DỮ LIỆU (json),
không import module legacy.

Giai đoạn Phase 08 KHÔNG gọi LLM (llm_calls=0; ownership LLM repair chờ O3) —
semantic gate LLM hoãn, ghi event tường minh ở verify_stage.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DICTIONARY_PATH = _REPO_ROOT / "core" / "processing" / "correction_dictionary.json"

# ---------------------------------------------------------------------------
# Port ocr_diacritic.py — cổng skeleton/dấu tiếng Việt (hàm thuần, không LLM)
# ---------------------------------------------------------------------------


def fold(word: str) -> str:
    """Skeleton chữ: NFD, bỏ dấu kết hợp, đ→d, thường, chỉ giữ chữ và số."""
    return "".join(c for c in unicodedata.normalize("NFD", word.casefold().replace("đ", "d"))
                   if c.isalnum() and not unicodedata.combining(c))


_MARK_BASE = set("ăâđêôơưĂÂĐÊÔƠƯ")


def marked(word: str) -> bool:
    """Từ đã mang dấu tiếng Việt (dấu cơ bản hoặc kết hợp) thì không đoán dấu nữa."""
    return any(c in _MARK_BASE or unicodedata.combining(c)
               for c in unicodedata.normalize("NFD", word))


def subsequence(needle: str, hay: str) -> bool:
    iterator = iter(hay)
    return all(char in iterator for char in needle)


def digits(text: str) -> list:
    return re.findall(r"\d+", text)


def check_fill_word(old: str, new: str) -> str:
    """Cổng từng từ: chỉ nhận bản vá NỐI THẮM chữ vào skeleton, không đổi dấu thuần."""
    if old == new:
        return ""
    a, b = fold(old), fold(new)
    if not subsequence(a, b):
        return "Skeleton từ không phải bản nối thắm"
    if len(b) <= len(a):
        return "Chỉ đổi dấu, không thêm chữ"
    if old.isupper() != new.isupper():
        return "Đổi kiểu chữ hoa/thường"
    return ""


def plausible(old: str, new: str) -> bool:
    """Cặp từ đủ 'có vẻ' để đưa vào cờ người xem lại; rác bị bỏ."""
    if not (old.isalpha() and new.isalpha()):
        return False
    a, b = fold(old), fold(new)
    return bool(a and b) and SequenceMatcher(None, a, b).ratio() >= .6


def check_diacritic(before: str, after: str) -> str:
    """Cổng vá dấu: chỉ dấu thay đổi; skeleton, số, dấu câu, kiểu chữ giữ nguyên.
    Trả "" nếu đạt, ngược lại trả lý do từ chối (nguyên văn legacy)."""
    if not before or not after or before == after:
        return ""
    if len(before.split()) != len(after.split()):
        return "Đổi số từ"
    if fold(before) != fold(after):
        return "Đổi skeleton (thêm/xóa phụ âm)"
    if digits(before) != digits(after):
        return "Đổi số"
    if re.sub(r"\w", "", before) != re.sub(r"\w", "", after):
        return "Đổi dấu câu"
    for old, new in zip(before.split(), after.split()):
        if old.isupper() != new.isupper():
            return "Đổi kiểu chữ hoa/thường"
    return ""


def check_fill(before: str, after: str) -> str:
    """Cổng vá khuyết: mỗi từ chỉ được NỐI THẮM chữ vào skeleton; số/dấu câu/số từ giữ nguyên."""
    if not before or not after or before == after:
        return ""
    old_words, new_words = before.split(), after.split()
    if len(old_words) != len(new_words):
        return "Đổi số từ"
    for old, new in zip(old_words, new_words):
        if old != new and fold(old) == fold(new):
            return "Chỉ đổi dấu, không thêm chữ"
        if not subsequence(fold(old), fold(new)):
            return "Skeleton từ không phải bản nối thắm"
    if digits(before) != digits(after):
        return "Đổi số"
    if re.sub(r"\w", "", before) != re.sub(r"\w", "", after):
        return "Đổi dấu câu"
    return ""


# ---------------------------------------------------------------------------
# Port hybrid_review.py — ngôn ngữ + cổng supports_change
# ---------------------------------------------------------------------------

_ENGLISH = set("ground floor plan elevation section detail general notes ceiling "
               "roof schedule drawing".split())
_VIETNAMESE = {"mat bang", "mat dung", "mat cat", "ket cau", "chi tiet", "tang",
               "chieu cao"}


def plain_text(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(c for c in text if not unicodedata.combining(c))


def detect_language(text: str):
    words = set(re.findall(r"[a-z]+", plain_text(text)))
    if any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", text)) \
            or "đ" in text.casefold():
        return "vie"
    plain = " ".join(re.findall(r"[a-z]+", plain_text(text)))
    if any(re.search(r"\b" + phrase + r"\b", plain) for phrase in _VIETNAMESE):
        return "vie"
    if len(words & _ENGLISH) >= 2:
        return "eng"
    return None


def supports_change(original: str, candidate: str, language) -> bool:
    """Cổng legacy: bản thay thế chỉ được phép đổi dấu/đọc chuẩn hoá trong cùng
    skeleton — số, punctuation, spelling gốc và dấu hiện có phải bảo toàn."""
    if original.isupper() and not candidate.isupper():
        return False
    if language == "eng":
        old = re.findall(r"[A-Za-z]+|[^A-Za-z\s]+", original)
        new = re.findall(r"[A-Za-z]+|[^A-Za-z\s]+", candidate)
        return len(old) == len(new) and all(
            a == b or (a.lower() not in _ENGLISH and b.lower() in _ENGLISH
                       and a.isascii() and a.isalpha() and len(a) >= 4
                       and re.sub(r"([a-z])\1+", r"\1", a.lower()) == b.lower())
            for a, b in zip(old, new))
    original = unicodedata.normalize("NFC", original)
    if len(original) != len(candidate) or plain_text(original) != plain_text(candidate):
        return False
    # Existing marks must agree at their original position.
    return all(set(unicodedata.normalize("NFD", a.casefold())[1:]) <=
               set(unicodedata.normalize("NFD", b.casefold())[1:])
               for a, b in zip(original, candidate))


# ---------------------------------------------------------------------------
# Port correction_rules.py — guard kỹ thuật + từ điển review-only
# ---------------------------------------------------------------------------

_SYMBOLS = re.compile(r"(?<![^\W\d_])Ø(?=\s*\d)|[+\-*/=×÷≥≤<>±°^%∅]")
_UNIT = re.compile(r"(?i)\d+(?:[.,]\d+)?[ \t]*((?:mm|cm|dm|km|m|kg|g|kN|N|MPa|GPa|"
                   r"kPa|Pa|t|°C)(?:[²³23]|\^[23])?(?:/[a-z]+[²³23]?)?)(?!\w)")
_LABEL = re.compile(r"(?i)\b(?:chiều (?:cao|rộng|dài|dày)|cao độ|đường kính|"
                    r"chủ đầu tư|nhà thầu|đơn vị thiết kế)\b")
_VARIABLE = re.compile(r"\b[A-Za-z]\b(?=\s*(?:\d|[=+*/×÷-]))|(?<=[=+*/×÷-])\s*[A-Za-z]\b")
_FORMULA = re.compile(r"\b[A-Za-z]\w*\s*=\s*[^,\n;]+")
_WORD = re.compile(r"(?<![\w@/.-])[^\W\d_]+(?![\w@/-])")


def technical_match(a: str, b: str) -> bool:
    """Signature kỹ thuật (số, ký hiệu, đơn vị, biến, công thức, nhãn) phải khớp."""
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
                return [(m[0].casefold(), re.findall(r"\d+", line[:m.start()]))
                        for m in _LABEL.finditer(line)]
            if labels(old) != labels(new):
                return False
    return True


@lru_cache(maxsize=4096)
def _base(c):
    return unicodedata.normalize("NFD", c.replace("Đ", "D"))[0]


def weighted_distance(a: str, b: str) -> float:
    """distance() của correction_rules: chi phí 0.25 cho chữ cùng skeleton khác dấu."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            cost = 0 if x == y else .25 if _base(x) == _base(y) else 1
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + cost))
        previous = row
    return previous[-1]


@lru_cache(maxsize=8192)
def closest(phrase, terms):
    """(score, term) gần nhất trong `terms` (hashable) hoặc None — port nguyên văn."""
    if phrase in terms:
        return None
    limit = .5 if " " not in phrase else min(2.25, len(phrase) * .19)
    best = None
    for term in terms:
        if term.count(" ") != phrase.count(" ") or abs(len(term) - len(phrase)) > limit:
            continue
        if _base(term[0]) != _base(phrase[0]):
            continue
        score = weighted_distance(phrase, term)
        if score > limit:
            continue
        if best is None or score < best[0]:
            best = score, term
        elif score == best[0]:
            best = score, None
    return best if best and best[1] else None


def suggestions(text, terms):
    """Sinh ứng viên từ điển theo span 1–4 từ liền nhau — port nguyên văn."""
    tokens = list(_WORD.finditer(text))
    for i, first in enumerate(tokens):
        for j in range(i, min(i + 4, len(tokens))):
            last = tokens[j]
            if j > i and not re.fullmatch(r"[ \t]+", text[tokens[j - 1].end():last.start()]):
                break
            raw = text[first.start():last.end()]
            if len(raw) > 80:
                break
            result = closest(" ".join(raw.upper().split()), terms)
            if result:
                yield dict(raw=raw, candidate=result[1], distance=result[0],
                           start=first.start(), end=last.end(), review_only=True)


# ---------------------------------------------------------------------------
# Port ensemble.py — invariant, match_case, bỏ phiếu skeleton (merge_line tối thiểu)
# ---------------------------------------------------------------------------

_TIE_ORDER = {"tesseract_rec": 0, "tesseract": 0, "mobile": 1, "server": 2}
_PLAIN_ONLY = frozenset({"TƯ"})

# Snapshot TERMS (data, không import): ensemble.py + drawing.py — hợp nhất theo
# AUDIT §9.3; lý do giữ hai nguồn snapshot ghi DECISION_LOG C34.
_ENSEMBLE_TERMS = frozenset({
    "NHÀ THẦU", "CỔ PHẦN", "TẬP ĐOÀN", "VIỆT NAM", "THANH XUÂN", "HÀ NỘI",
    "CÔNG TRÌNH", "TƯ VẤN", "CAO CẤP", "KIẾN TRÚC", "NỘI THẤT", "THI CÔNG",
    "NHÔM KÍNH", "CỬA LƯỚI", "SỬA CHỮA",
    "NHÀ", "THẦU", "PHẦN", "TẬP", "ĐOÀN", "XUÂN", "TRÌNH", "CAO", "CẤP",
    "LƯỚI", "TƯ",
})
_DRAWING_TERMS = frozenset({
    "BỘ LÒ XO CUỐN", "KHUNG NHÔM", "DÂY KÉO", "LƯỚI NHỰA",
    "LƯỚI NHỰA XẾP", "WC PN LỚN", "PHÒNG NGỦ", "LƯỚI CHỐNG MUỖI TỰ CUỐN",
})


def plain_word(word: str) -> str:
    text = unicodedata.normalize("NFD", word.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


_DIGITS = re.compile(r"\d+")
_PUNCT = re.compile(r"[^\w\s]+")


def invariant(text: str):
    return (tuple(_DIGITS.findall(text)), tuple(_PUNCT.findall(text)))


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def has_mark(word: str) -> bool:
    plain = word.replace("đ", "d").replace("Đ", "D")
    return plain != word or unicodedata.normalize("NFD", plain) != plain


def match_case(source: str, candidate: str) -> str:
    src_words, cand_words = source.split(), candidate.split()
    if len(src_words) != len(cand_words):
        return candidate
    out = []
    for src, cand in zip(src_words, cand_words):
        if src.isupper():
            out.append(cand.upper())
        elif src.islower():
            out.append(cand.lower())
        else:
            out.append(cand.capitalize())
    return " ".join(out)


def vote_candidates(original: str, candidates):
    """Bỏ phiếu skeleton cấp từ — port tối thiểu của ensemble.merge_line.

    `candidates`: sequence (engine, text). Chỉ nhận khi ≥2 bản đọc alignment
    được (invariant số+dấu câu giữ nguyên, cùng số từ hoặc thừa đúng 1 từ cuối
    với prefix khớp ≥.8). Trả (merged|None, info); info["support"] đếm phiếu
    cross-engine. KHÁC merge_line gốc: không chạy dictionary_fix/merge_small
    bên trong (verify_stage gọi từ điển riêng) và ngưỡng chấp nhận dùng
    cross_engine/tesseract thay cho bộ support ba nguồn.
    Phiếu ở Phase 08 CHỈ sinh proposal (evidence kind "vote") — không bao giờ
    tự nâng verified.
    """
    pool = [(engine, text.strip()) for engine, text in candidates
            if text and text.strip()]
    info = {"candidates": [{"engine": e, "text": t} for e, t in pool]}
    if len(pool) < 2:
        return None, {**info, "merge": "no_candidates"}
    shaped = [(e, t) for e, t in pool if invariant(t) == invariant(original)]
    words = original.split()
    aligned = []
    for item in shaped:
        cand = item[1].split()
        if len(cand) == len(words):
            aligned.append(item)
        elif len(words) < len(cand) <= len(words) + 1:
            prefix = [plain_word(w) for w in cand[:len(words)]]
            if all(similarity(p, plain_word(w)) >= .8 for p, w in zip(prefix, words)):
                aligned.append(item)
    if len(aligned) < 2:
        return None, {**info, "merge": "rejected_shape", "aligned": len(aligned)}
    support = Counter()
    merged = []
    for index, base in enumerate(words):
        base_plain = plain_word(base)
        votes = Counter()
        orders = {}
        for order, (engine, text) in enumerate(aligned):
            plain = plain_word(text.split()[index])
            votes[plain] += 1
            orders[plain] = min(orders.get(plain, 9), order)
        skeleton = min(votes, key=lambda p: (-votes[p], -similarity(p, base_plain), orders[p]))
        engines = {engine for engine, text in aligned
                   if plain_word(text.split()[index]) == skeleton}
        if len(engines) > 1:
            support["cross_engine"] += 1
        voters = [(_TIE_ORDER.get(engine, 9), order, word)
                  for order, (engine, text) in enumerate(pool)
                  for word in text.split()
                  if similarity(plain_word(word), skeleton) >= .8]
        voters.append((.5 if base_plain == skeleton or len(engines) < 2 else 9, -1, base))
        win = min(voters, key=lambda item: (item[0], 0 if has_mark(item[2]) else 1, item[1]))
        if win[0] == 0:
            support["tesseract"] += 1
        merged.append(match_case(base, win[2]))
    result = " ".join(merged)
    if result != original and (support["tesseract"] or support["cross_engine"]):
        return result, {**info, "merge": "accepted", "support": dict(support)}
    return None, {**info, "merge": "rejected_gate", "support": dict(support)}


# ---------------------------------------------------------------------------
# Từ điển (đọc data file, không import legacy)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def load_terms(dictionary_path=None, extra=()):
    """Hợp nhất từ điển: correction_dictionary.json + snapshot TERMS (ensemble
    + drawing) + extra (test/CLI). Trả dict(terms, exceptions, known_good,
    sources). known_good = tokens TERMS drawing + giá trị verified_exceptions
    (tương tự _KNOWN_GOOD legacy — veto việc 'sửa' chữ đã đúng của bản vẽ).
    """
    path = Path(dictionary_path) if dictionary_path else DEFAULT_DICTIONARY_PATH
    terms = set(_ENSEMBLE_TERMS) | set(_DRAWING_TERMS)
    sources = ["ensemble.TERMS(snapshot)", "drawing.TERMS(snapshot)"]
    exceptions = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        terms.update(str(t) for t in data.get("terms", []))
        raw_exc = data.get("verified_exceptions", {})
        if isinstance(raw_exc, dict):
            exceptions = {str(k): str(v) for k, v in raw_exc.items()}
        sources.append(str(path))
    extra = tuple(str(t) for t in extra if t)
    if extra:
        terms.update(extra)
        sources.append("extra_terms")
    known_good = frozenset(tok for phrase in _DRAWING_TERMS for tok in phrase.split())
    known_good |= frozenset(exceptions.values())
    return {"terms": frozenset(terms), "exceptions": exceptions,
            "known_good": known_good, "sources": tuple(sources)}


# ---------------------------------------------------------------------------
# Unicode / ký tự nghi vấn / garbage heuristic / protected spans (mới, Phase 08)
# ---------------------------------------------------------------------------

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\ufffd\u200b-\u200f\u202a-\u202e]")
_DIMENSION = re.compile(r"\b\d+(?:[.,]\d+)?\s*[x×]\s*\d+(?:[.,]\d+)?\b")
_DIGIT_RUN = re.compile(r"\d+(?:[.,]\d+)?")
_IDENTIFIER = re.compile(r"\b[A-Z][A-Z0-9]*(?:[_-][A-Z0-9]+)*\d[A-Z0-9_-]*\b")


def nfc_info(text: str):
    """(is_nfc, normalized). NFC idempotent — ghi log, không sửa raw ở đâu khác."""
    normalized = unicodedata.normalize("NFC", text)
    return normalized == text, normalized


def suspicious_characters(text: str) -> bool:
    """Ký tự điều khiển, replacement char U+FFFD, dấu zero-width/ bidi control."""
    return bool(_CONTROL.search(text))


def garbage_flags(text: str, max_len: int | None = None) -> tuple:
    """Heuristic garbage theo spec Phase 08 §5 (alnum ratio, hợp lý vi/en, độ
    dài bất thường). KHÔNG LLM. False-positive trên font lạ/mã kỹ thuật là
    rủi ro đã biết (spec §9) — flags chỉ để review, không drop/sửa."""
    flags = []
    stripped = text.strip()
    if not stripped:
        return ()
    visible = sum(1 for c in text if not c.isspace())
    alnum = sum(1 for c in text if c.isalnum())
    if visible and alnum / visible < 0.5:
        flags.append("low_alnum_ratio")
    for word in re.findall(r"[^\W\d_]{4,}", text):
        if not set(fold(word)) & set("aeiouy"):
            flags.append("no_vowel_word")
            break
    if max_len is not None and len(stripped) > max_len:
        flags.append("abnormal_length")
    return tuple(flags)


def protected_spans(text: str, terms=frozenset()) -> tuple:
    """Quét số/kích thước/đơn vị/ký hiệu/biến/công thức/nhân dạng/mã/mặt hàng
    từ điển trong text → tuple span dict(start, end, value, kind). Span lồng
    nhau: giữ kind ưu tiên (dimension/unit trước digits)."""
    spans = []

    def add(match, kind, priority, span=None):
        start, end = (span if span else (match.start(), match.end()))
        spans.append({"start": start, "end": end, "kind": kind,
                      "value": text[start:end], "priority": priority})

    for m in _DIMENSION.finditer(text):
        add(m, "dimension", 0)
    for m in _UNIT.finditer(text):
        add(m, "unit", 1)
    for m in _FORMULA.finditer(text):
        add(m, "formula", 2)
    for m in _IDENTIFIER.finditer(text):
        add(m, "identifier", 2)
    for m in _LABEL.finditer(text):
        add(m, "label", 2)
    for m in _VARIABLE.finditer(text):
        add(m, "variable", 3)
    for m in _SYMBOLS.finditer(text):
        add(m, "symbol", 4)
    for m in _DIGIT_RUN.finditer(text):
        add(m, "digits", 5)
    lowered = text.casefold()
    for term in sorted(terms, key=len, reverse=True):
        needle = term.casefold()
        if not needle:
            continue
        start = lowered.find(needle)
        while start != -1:
            add(None, "proper_noun", 1, span=(start, start + len(needle)))
            start = lowered.find(needle, start + 1)
    # Bỏ digit-run nằm trọn trong dimension/unit; ổn định theo vị trí.
    spans.sort(key=lambda s: (s["start"], s["priority"]))
    result = []
    for span in spans:
        if span["kind"] == "digits" and any(
                other["kind"] in ("dimension", "unit", "identifier", "formula")
                and other["start"] <= span["start"] and span["end"] <= other["end"]
                for other in result):
            continue
        span.pop("priority")
        result.append(span)
    return tuple(result)


def protected_values_preserved(before: str, after: str, spans) -> bool:
    """Mọi giá trị protected của `before` phải còn nguyên văn trong `after`
    (bảo toàn số/kích thước/đơn vị/ký hiệu/mã/tên riêng — spec Phase 08 scope)."""
    return all(span["value"] in after for span in spans)


def classify_text_type(text: str, protected_kinds=()) -> str:
    """TextTypeLabel — CHỈ phân loại (spec §3), không phải quyết định.
    handwritten/table cần model ảnh/bảng — Phase 08 tối thiểu để unknown."""
    letters = sum(1 for c in text if c.isalpha())
    digit_count = sum(1 for c in text if c.isdigit())
    words = text.split()
    if digit_count and digit_count >= letters:
        return "identifier"
    if {"dimension", "unit"} & set(protected_kinds):
        return "drawing"
    if len(words) >= 6 and letters / max(1, len(text)) >= .6:
        return "document"
    return "unknown"
