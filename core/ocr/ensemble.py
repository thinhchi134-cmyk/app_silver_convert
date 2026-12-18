"""Hợp nhất kết quả đọc lại của nhiều engine trên từng vùng chữ của ảnh.

Mỗi engine sai một kiểu: bản mobile giữ dấu nhưng rơi ký tự, bản server giữ
skeleton nhưng mất dấu, Tesseract đúng dấu nhưng vỡ fragment. Vùng chữ được
đọc lại bằng cả ba rồi hợp nhất theo bất biến (chuỗi số, dấu câu) và bỏ phiếu:
skeleton theo đa số, dấu theo phiếu Tesseract khi skeleton khớp.
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

from PIL import Image

from core.processing.correction_rules import suggestions

# Từ điển vá các từ mà cả ba engine cùng đọc sai (đã đo trên ảnh hiện trường).
# Chỉ giữ cụm đa từ và từ ĐƠN mà skeleton không trùng một từ phổ biến khác.
# Bản cũ để cả từ đơn của các cụm (CỔ, TƯ, NAM, THANH, HÀ, NỘI, CÔNG, VẤN,
# KIẾN, THẤT, NHÔM, KÍNH, CỬA, SỬA, CHỮA, VIỆT, THI...) — distance() chỉ tính
# 0.25 cho chữ cùng base nên các từ đúng hay bị "vá" thành term: có->cổ,
# tự->tư, chưa->chữa, kiện->kiến, năm->nam, thì->thi (đo trên batch 30 ảnh
# 17/12/2026: 10/19 dòng "sửa" là regression từ đường từ điển này).
TERMS = frozenset({
    "NHÀ THẦU", "CỔ PHẦN", "TẬP ĐOÀN", "VIỆT NAM", "THANH XUÂN", "HÀ NỘI",
    "CÔNG TRÌNH", "TƯ VẤN", "CAO CẤP", "KIẾN TRÚC", "NỘI THẤT", "THI CÔNG",
    "NHÔM KÍNH", "CỬA LƯỚI", "SỬA CHỮA",
    "NHÀ", "THẦU", "PHẦN", "TẬP", "ĐOÀN", "XUÂN", "TRÌNH", "CAO", "CẤP",
    "LƯỚI", "TƯ",
})

# Term từ đơn mà skeleton trùng từ phổ biến có dấu (TƯ <- từ/tự): chỉ vá khi
# từ gốc chưa mang dấu nào (TU -> TƯ được; TỪ/TỰ đã có dấu -> để phiếu engine).
_PLAIN_ONLY = frozenset({"TƯ"})

_DIGITS = re.compile(r"\d+")
_PUNCT = re.compile(r"[^\w\s]+")
# Thứ tự thắng khi đồng phiếu: fragment Tesseract rồi engine gốc rồi skeleton.
_TIE_ORDER = {"tesseract": 0, "mobile": 1, "server": 2}


def plain_word(word):
    text = unicodedata.normalize("NFD", word.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def _invariant(text):
    return (tuple(_DIGITS.findall(text)), tuple(_PUNCT.findall(text)))


def _similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()


def _has_mark(word):
    plain = word.replace("đ", "d").replace("Đ", "D")
    return plain != word or unicodedata.normalize("NFD", plain) != plain


def _match_case(source, candidate):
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


def _dictionary_fix(text):
    """Vá dấu cùng skeleton; áp dụng theo chỉ số từ để không đụng vào từ khác
    có chứa chuỗi con giống (bản cũ dùng str.replace từng thế vào giữa từ)."""
    words = text.split()
    for _ in range(len(words) + 1):
        offsets = [m.start() for m in re.finditer(r"\S+", text)]
        chosen = None
        for hit in suggestions(text, TERMS):
            if hit["distance"] > 1.0:
                continue
            # Từ điển chỉ được vá DẤU, không đổi skeleton: PHÁN->PHẦN được,
            # nhưng không invent từ mới có phụ âm/nguyên âm khác.
            if plain_word(hit["raw"]) != plain_word(hit["candidate"]):
                continue
            if hit["candidate"] in _PLAIN_ONLY and _has_mark(hit["raw"]):
                continue
            i = bisect.bisect_left(offsets, hit["start"])
            j = bisect.bisect_right(offsets, hit["end"] - 1) - 1
            cand = hit["candidate"].split()
            if not 0 <= i <= j < len(words) or len(cand) != j - i + 1:
                continue
            chosen = (i, j, cand)
            break
        if chosen is None:
            return text
        i, j, cand = chosen
        words[i:j + 1] = [_match_case(w, c) for w, c in zip(words[i:j + 1], cand)]
        text = " ".join(words)
    return text


def merge_line(original, candidates):
    """Hợp nhất các đọc lại của một vùng. Trả về (kết quả, thông tin audit)."""
    pool = [(engine, text.strip(), confidence)
            for engine, text, confidence in candidates if text.strip()]
    info = {"candidates": [{"engine": e, "text": t, "confidence": c} for e, t, c in pool]}
    if len(pool) < 2:
        return original, {**info, "merge": "no_candidates"}
    shaped = [item for item in pool if _invariant(item[1]) == _invariant(original)]
    words = original.split()
    aligned = []
    for item in shaped:
        cand = item[1].split()
        if len(cand) == len(words):
            aligned.append(item)
        elif len(words) < len(cand) <= len(words) + 1:
            # Crop dòng có thể dính chữ của dòng kế bên; cho phép thừa đúng một
            # từ ở cuối, với điều kiện các từ đầu khớp nguyên văn từng vị trí.
            prefix = [plain_word(w) for w in cand[:len(words)]]
            if all(_similarity(p, plain_word(w)) >= .8 for p, w in zip(prefix, words)):
                aligned.append(item)
    if len(aligned) < 2:
        return original, {**info, "merge": "rejected_shape", "aligned": len(aligned)}
    support = Counter()
    merged = []
    for index, base in enumerate(original.split()):
        base_plain = plain_word(base)
        votes = Counter()
        orders = {}
        for order, (engine, text, _confidence) in enumerate(aligned):
            plain = plain_word(text.split()[index])
            votes[plain] += 1
            orders[plain] = min(orders.get(plain, 9), order)
        skeleton = min(votes, key=lambda p: (-votes[p], -_similarity(p, base_plain), orders[p]))
        engines = {engine for engine, text, _ in aligned
                   if plain_word(text.split()[index]) == skeleton}
        if len(engines) > 1:
            support["cross_engine"] += 1
        # Phiếu Tesseract chỉ được thắng một vị trí khi có engine khác trong danh
        # sách khớp cũng đọc ra cùng skeleton tại đó; cô lập thì giữ nguyên văn,
        # tránh fragment dài ăn khớp lệch vị trí (hiện tượng "VẤN VẤN" trên biển
        # hiệu: "van" khớp "va" với đúng 0.8 và thắng cả hai ô).
        plains = {plain_word(text.split()[index]) for _engine, text, _ in aligned}
        voters = [( _TIE_ORDER.get(engine, 9), order, word)
                  for order, (engine, text, _confidence) in enumerate(pool)
                  for word in text.split()
                  if _similarity(plain_word(word), skeleton) >= .8
                  and (_TIE_ORDER.get(engine, 9) != 0 or plain_word(word) in plains)]
        # Nguyên văn là phiếu giữa Tesseract và mobile khi skeleton khớp skeleton
        # của nó; chỉ bị đẩy xuống cuối khi các engine đã bỏ skeleton nguyên văn
        # VÀ ít nhất hai engine trong số đó khớp skeleton mới (sửa ĐON -> ĐOÀN).
        # Skeleton do MỘT engine đọc đơn độc không được thắng nguyên văn: server
        # đọc một mình "Cura" từng đè lên "Cửa sổ 1 cánh" (batch 30 ảnh,
        # 17/12/2026).
        voters.append((.5 if base_plain == skeleton or len(engines) < 2 else 9, -1, base))
        winner = min(voters, key=lambda item: (item[0], 0 if _has_mark(item[2]) else 1, item[1]))
        word = _match_case(base, winner[2])
        if winner[0] == 0:
            support["tesseract"] += 1
        merged.append(word)
    result = " ".join(merged)
    fixed = _dictionary_fix(result)
    if fixed != result and _invariant(fixed) == _invariant(original):
        support["dictionary"] += 1
        result = fixed
    if result != original and (support["tesseract"] or support["cross_engine"]
                               or support["dictionary"]):
        return result, {**info, "merge": "accepted", "support": dict(support)}
    return original, {**info, "merge": "rejected_gate", "support": dict(support)}


def _merge_small_text(original, candidates):
    """Recover letters with two independent readings, keeping original separators."""
    spans = list(re.finditer(r"[^\W\d_]+|\d+", original))
    base = [plain_word(m[0]) for m in spans]
    votes = [dict() for _ in spans]
    for engine, text, confidence in candidates:
        words = re.findall(r"[^\W\d_]+|\d+", text)
        if confidence < .80 or _DIGITS.findall(text) != _DIGITS.findall(original):
            continue
        matcher = SequenceMatcher(None, base, [plain_word(word) for word in words], autojunk=False)
        for tag, a, b, x, y in matcher.get_opcodes():
            if tag not in {"equal", "replace"} or b-a != y-x:
                continue
            for i, word in zip(range(a, b), words[x:y]):
                key = plain_word(word)
                if word.isalpha() and _similarity(base[i], key) >= .5:
                    votes[i].setdefault(key, {})[engine] = word
    output = original
    count = 0
    for span, options in reversed(list(zip(spans, votes))):
        supported = [values for key, values in options.items() if len(values) >= 2 and key != plain_word(span[0])]
        if len(supported) != 1:
            continue
        values = supported[0]
        word = values.get("tesseract") or next(iter(values.values()))
        replacement = word.capitalize() if len(span[0]) == 1 and span[0].isupper() and not word.isupper() else _match_case(span[0], word)
        output = output[:span.start()] + replacement + output[span.end():]
        count += 1
    return (output, count) if _invariant(output) == _invariant(original) else (original, 0)


def review_ensemble(image, rows, readers, enhance=False):
    """Đọc lại vùng chữ bằng mọi engine, phóng lớn riêng bbox mỏng dưới 20 px.

    enhance=True thì Crop được làm nét (autocontrast + unsharp) trước khi đọc,
    dùng cho pipeline vùng vốn đã tăng họa khối chữ ngay từ lượt đọc đầu.
    """
    from .deskew import rectify_line

    reviewed = []
    for row in rows:
        meta = row.get("provenance") or {}
        text = row.get("content", "")
        box = meta.get("bbox")
        if meta.get("stage") != "ocr" or not box or "\n" in text:
            reviewed.append(row)
            continue
        x, y, right, bottom = box
        height, width = bottom - y, right - x
        if not (0 <= x < right <= image.width and 0 <= y < bottom <= image.height):
            reviewed.append(row)
            continue
        rectified = rectify_line(image, meta.get("text_polygon"))
        if rectified:
            crop, height, angle = rectified
            width = crop.width
            meta = {**meta, "deskew_angle": angle, "deskew_height_px": height}
        if height < 6 or height > 160 or width < 1.2 * height or width > 1800:
            reviewed.append({**row, "provenance": {**meta, "ensemble_flag": "region_too_small",
                                                   "needs_review": True}})
            continue
        small = height < 20
        pad_y = min(2, max(1, height // 10)) if small else 4
        if not rectified:
            crop = image.crop((max(0, x - 4), max(0, y - pad_y),
                               min(image.width, right + 4), min(image.height, bottom + pad_y)))
        scale = max(2, min(6, (48 + height - 1) // height if small else 48 // height))
        big = crop.convert("RGB").resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        if enhance or small:
            from .enhance_region import sharpen
            big = sharpen(big)
        candidates = []
        for name, read in readers:
            try:
                results = read(big)
            except (OSError, ValueError, RuntimeError):
                continue
            if results:
                candidates.append((name, " ".join(t for t, _ in results),
                                   sum(c for _, c in results) / len(results)))
        merged, info = merge_line(text, candidates)
        if small:
            meta = {**meta, "small_text_retry": {"height_px": height, "scale": scale}}
        if small or rectified:
            if info["merge"] != "accepted":
                merged, recovered = _merge_small_text(text, candidates)
                if recovered:
                    info.update(merge="accepted", support={"small_text_consensus": recovered})
        if info["merge"] == "accepted":
            reviewed.append({**row, "content": merged, "provenance": {
                **meta, "ensemble_before": text, "ensemble_support": info["support"],
                "ensemble_candidates": info["candidates"],
                "model": f"{meta.get('model')}+ensemble"}})
        else:
            if small or rectified:
                meta["needs_review"] = True
            reviewed.append({**row, "provenance": {**meta, "ensemble_flag": info["merge"],
                                                   "ensemble_candidates": info["candidates"]}})
    return reviewed


def ensemble_readers(device="cpu", tesseract_path=None):
    """Danh sách (tên, hàm đọc) cho bước hợp nhất: mobile, server và Tesseract vie."""
    from .paddle_engine import PADDLE_SERVER_REC, PaddleReader
    from .tesseract_engine import TesseractReader, find_tesseract

    mobile = PaddleReader(device)
    server = PaddleReader(device, rec_name=PADDLE_SERVER_REC)
    executable = tesseract_path or find_tesseract()
    readers = [("mobile", lambda crop: [(r.text, r.confidence) for r in mobile.read(crop)]),
               ("server", lambda crop: [(r.text, r.confidence) for r in server.read(crop)])]
    if executable:
        tess = TesseractReader(executable, "vie")

        def read_tesseract(crop):
            results = [(r.text, r.confidence) for r in tess.read(crop, psm=7, languages="vie")]
            if not results:
                # psm 7 đôi khi trả rỗng trên crop sát dòng; psm 6 vẫn bắt được
                # fragment có dấu (đo trên dòng "KHÁCH SAN CAO CP": psm7 rỗng,
                # psm6 cho "cập" 0.93 — đủ phiếu vá CẤP).
                results = [(r.text, r.confidence) for r in tess.read(crop, psm=6, languages="vie")]
            return results

        readers.append(("tesseract", read_tesseract))
    return readers
