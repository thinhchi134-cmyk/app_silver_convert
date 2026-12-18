"""Optional Vietnamese/English recognition on existing OCR boxes."""
import math
import re
import unicodedata


def _plain(text):
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(c for c in text if not unicodedata.combining(c))


_ENGLISH = set("ground floor plan elevation section detail general notes ceiling roof schedule drawing".split())
_VIETNAMESE = {"mat bang", "mat dung", "mat cat", "ket cau", "chi tiet", "tang", "chieu cao"}


def _language(text):
    words = set(re.findall(r"[a-z]+", _plain(text)))
    if any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", text)) or "đ" in text.casefold():
        return "vie"
    plain = " ".join(re.findall(r"[a-z]+", _plain(text)))
    if any(re.search(r"\b" + phrase + r"\b", plain) for phrase in _VIETNAMESE):
        return "vie"
    if len(words & _ENGLISH) >= 2:
        return "eng"
    return None


def _supports_change(original, candidate, language):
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
    if len(original) != len(candidate) or _plain(original) != _plain(candidate):
        return False
    # Existing marks must agree at their original position.
    return all(set(unicodedata.normalize("NFD", a.casefold())[1:]) <=
               set(unicodedata.normalize("NFD", b.casefold())[1:])
               for a, b in zip(original, candidate))


class HybridReview:
    def __init__(self, tess, weights=None):
        self.tess = tess
        self.weights = weights
        self.predictor = None

    def _vietocr(self, crop):
        if self.predictor is None:
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor

            config = Cfg.load_config_from_name("vgg_seq2seq")
            config["device"] = "cpu"
            config["cnn"]["pretrained"] = False
            if self.weights:
                config["weights"] = self.weights
            self.predictor = Predictor(config)
        return self.predictor.predict(crop, return_prob=True)

    def review(self, image, rows):
        reviewed = []
        for row in rows:
            meta = row.get("provenance") or {}
            text = row["content"]
            language = _language(text) if meta.get("stage") == "ocr" else None
            box = meta.get("bbox")
            if not language or not box or "\n" in text or not any(c.isalpha() for c in text):
                reviewed.append(row)
                continue
            x, y, right, bottom = box
            if not (0 <= x < right <= image.width and 0 <= y < bottom <= image.height
                    and 1.35 * (bottom-y) <= right-x <= 1800 and bottom-y <= 160):
                reviewed.append(row)
                continue
            with image.crop(box).convert("RGB") as crop:
                if language == "vie":
                    candidate, confidence = self._vietocr(crop)
                    model = "vietocr/vgg_seq2seq"
                else:
                    lines = list(self.tess.read(crop, psm=7, languages="eng"))
                    candidate, confidence = (lines[0].text, lines[0].confidence) if len(lines) == 1 else ("", 0)
                    model = "tesseract/eng"
            candidate = unicodedata.normalize("NFC", candidate.strip())
            # Keep numbers, punctuation, spelling and existing accent marks protected.
            if (candidate != text and math.isfinite(confidence) and .93 <= confidence <= 1
                    and _supports_change(text, candidate, language)):
                row = {**row, "content": candidate, "provenance": {**meta, "model": model,
                       "confidence": confidence, "hybrid_before": text}}
            reviewed.append(row)
        return reviewed
