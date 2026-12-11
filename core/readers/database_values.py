"""Helpers shared by the optional key/value database readers."""

from base64 import b64encode
import hashlib
import json
import os


def positive_env(name, default):
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return value if value > 0 else default


def value_for_json(value, *, max_binary=2048, max_text=16384):
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        if len(value) <= max_text:
            return value
        return {
            "text_prefix": value[:max_text],
            "text_truncated": True,
            "character_length": len(value),
            "sha256": hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest(),
        }
    if isinstance(value, memoryview):
        value = value.tobytes()
    if isinstance(value, bytearray):
        value = bytes(value)
    if isinstance(value, bytes):
        if not value:
            return ""
        for encoding in ("utf-8", "utf-16-le", "cp1252"):
            try:
                text = value.decode(encoding)
            except (UnicodeDecodeError, UnicodeError):
                continue
            if text and sum(ch.isprintable() or ch in "\r\n\t" for ch in text) / len(text) >= 0.88:
                return text.rstrip("\x00")
        if len(value) <= max_binary:
            return {"binary_base64": b64encode(value).decode("ascii"), "byte_length": len(value)}
        return {
            "binary_omitted": True,
            "byte_length": len(value),
            "sha256": hashlib.sha256(value).hexdigest(),
        }
    if isinstance(value, (list, tuple)):
        return [value_for_json(item, max_binary=max_binary, max_text=max_text) for item in value]
    if isinstance(value, dict):
        return {str(key): value_for_json(item, max_binary=max_binary, max_text=max_text) for key, item in value.items()}
    return str(value)


def json_record(value):
    return json.dumps(value_for_json(value), ensure_ascii=False, separators=(",", ":"))
