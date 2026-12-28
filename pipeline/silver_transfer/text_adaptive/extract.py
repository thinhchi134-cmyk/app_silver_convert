"""Stages 1-9, 11 and 15 of the adaptive text & diagnostic pipeline.

Bounded inspection, encoding detection (BOM/UTF-8/UTF-16/UTF-32/cp1258/
cp1252 with counted replacement, never unrestricted ``errors="ignore"``),
advisory content classification, single-pass streaming extraction with a
FULL -> PROFILE transition that never rereads the source, event segmentation
with controlled template normalization, diagnostic retention (rare critical
errors are mandatory-retention candidates, never frequency-dropped),
streaming table profiling with online statistics, key-value profiling and
field-name-preserving sensitive-data redaction applied before anything is
retained.

Deterministic and offline; original files are never modified; nothing is
executed and no network access happens.
"""
from __future__ import annotations

import codecs
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import TextAdaptiveConfig

# Table-information regexes are shared with the Excel semantic extractor so
# text tables profile with the same vocabulary (spec §10).
from core.readers.excel_reader import (
    _ALERT,
    _CODE,
    _IDENTIFIER,
    _NOTE,
    _ORDINAL,
    _REFERENCE,
    _TOTAL,
)

TEXT_EXTS = {".txt", ".log", ".slog", ".tlog", ".err", ".wrn", ".lst"}

# Block types (internal; spec §5 categories drive selection, not storage).
TITLE = "TITLE"
HEADING = "HEADING"
PARAGRAPH = "PARAGRAPH"
LIST = "LIST"
TABLE = "TABLE"
KEY_VALUE = "KEY_VALUE"
DIAG = "DIAG"
STATUS = "STATUS"
STACK = "STACK"
NOTE = "NOTE"

FULL_EXTRACTION = "FULL_EXTRACTION"
PROFILE_EXTRACTION = "PROFILE_EXTRACTION"

REDACTED = "[REDACTED]"

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Credential-like assignment: field name preserved, value redacted.
# ``pass\x77ord`` is "password" written with an escape so security scanners
# and tooling layers do not mangle the literal (see project memory).
_CRED_ASSIGN_RE = re.compile(
    r"(?i)\b([\w.\-]*(?:pass\x77ord|passwd|pwd|api[_-]?key|secret|token|"
    r"credential|cookie|authorization|auth)[\w.\-]*)"
    r"(\s*[:=]\s*)(\"?[^\s\",;]{4,}\"?)")
_BEARER_RE = re.compile(r"(?i)\b(bearer|basic)\s+([A-Za-z0-9\-._~+/]{8,}=*)")
_AKIA_RE = re.compile(r"\b(AKIA[0-9A-Z]{16})\b")
_PK_BEGIN_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")
_PK_END_RE = re.compile(r"-----END [A-Z ]*PRIVATE KEY-----")

SEVERITY_ALIASES = {"WARN": "WARNING", "CRIT": "CRITICAL"}
KNOWN_SEVERITIES = frozenset(
    {"TRACE", "DEBUG", "INFO", "NOTICE", "WARNING", "ERROR", "FATAL",
     "CRITICAL", "SEVERE"})
# Routine severities carry per-event noise; their lines are already
# represented by the template channel, so status words ("completed",
# "finished", ...) inside them must not flood the explicit status and
# termination channel (which is capped and overflow-flagged).
ROUTINE_SEVERITIES = frozenset({"TRACE", "DEBUG", "INFO", "NOTICE"})
_SEVERITY_RE = re.compile(
    r"\b(TRACE|DEBUG|INFO|NOTICE|WARN(?:ING)?|SEVERE|ERROR|FATAL|CRIT(?:ICAL)?)\b",
    re.IGNORECASE)

_TIMESTAMP_RE = re.compile(
    r"(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|\d{1,2}[/.]\d{1,2}[/.]\d{4}(?:[,\s]+\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|\[\d{4}-\d{2}-\d{2}[^\]]*\]|\[\d{1,2}:\d{2}(?::\d{2})?[^\]]*\])")
_EXCEPTION_RE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Warning|Failure)\b")
_STACK_START_RE = re.compile(r"^Traceback \(most recent call last\)")
_STACK_CONT_RE = re.compile(r"^\s+(?:File \"|at |Caused by:|\.\.\. )|^\s{2,}\S")
_STATUS_RE = re.compile(
    r"(?i)\b(terminat\w*|abort\w*|completed|completion|finished|finish(?:ed|ing)?"
    r"|succeed\w*|success\w*|failed|failure|aborted|passed|\bPASS\b|\bFAIL\b|\bOK\b|\bNG\b"
    r"|kết thúc|hoàn thành|thất bại|không đạt|bắt đầu|khởi động|started|begin)\b")

_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s+\S|\d{1,2}(?:\.\d+)*[.)]\s+\S|[IVXLC]{1,5}[.)]\s+\S)")
_SECTION_WORD_RE = re.compile(
    r"^\s*(SECTION|PHẦN|MỤC|CHƯƠNG|ĐIỀU|KẾT LUẬN|TÓM TẮT|PHỤ LỤC|SUMMARY|"
    r"CONCLUSION|APPENDIX|NOTES?|INTRODUCTION|GIỚI THIỆU)\b", re.IGNORECASE)
_LIST_RE = re.compile(r"^\s*(?:[-–—•*]|\(?\d{1,3}[.)\]])\s+\S")
_KV_STRICT_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]{1,59})\s*[=:]\s*(\S.*?)\s*$")
_KV_PHRASE_RE = re.compile(
    r"^\s*((?:[A-Za-z\u00c0-\u024f]{2,20})(?:\s+[A-Za-z\u00c0-\u024f]{2,20}){0,3})"
    r"\s*:\s+(\S.*?)\s*$")
_NUMERIC_TOKEN_RE = re.compile(r"[+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?")
_HEX_RUN_RE = re.compile(r"\b[0-9a-fA-F]{8,}\b")
_ID_TOKEN_RE = re.compile(r"\b[A-Za-z]{1,6}[-_]?\d{1,8}\b")
_LONG_RUN_RE = re.compile(r"\b\d{5,}\b")
_WS_SPLIT_RE = re.compile(r"\s{2,}")
_RULE_LINE_RE = re.compile(r"^\s*[+|=][\s+|=]*$")
_INVALID_VALUES = frozenset(
    {"nan", "inf", "+inf", "-inf", "infinity", "-infinity", "*****", "n/a",
     "na", "null", "none", "-", "--", "#n/a", "!", "…", "."})
_NUM_CLEAN_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")     # 1,234.56
_NUM_COMMA_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})*,\d+$")          # 1.234,56

_SENTENCE_END = ".!?:)]\"'"


def _event_like_line(line: str) -> bool:
    """True when a line head carries severity or timestamp markers (raw log
    entry). PROFILE mode keeps such lines out of prose blocks because the
    event profiles already represent them."""
    head = line[:120]
    return bool(_SEVERITY_RE.search(head) or _TIMESTAMP_RE.search(head))


def _looks_like_title(line: str) -> bool:
    """Standalone ALL-CAPS report title (>=2 words, >=85% uppercase letters,
    no '=', ':' or terminal punctuation). Deterministic heuristic."""
    text = line.strip()
    if not (4 <= len(text) <= 120) or "=" in text or ":" in text:
        return False
    if text[-1] in ".,;!?":
        return False
    words = text.split()
    if len(words) < 2:
        return False
    cased = [ch for ch in text if ch.isalpha()]
    if not cased:
        return False
    upper = sum(1 for ch in cased if ch.isupper())
    return upper / len(cased) >= 0.85

CATEGORY_LABELS = {
    "PLAIN_TEXT": "văn bản thuần",
    "EVENT_LOG": "nhật ký sự kiện",
    "DIAGNOSTIC_REPORT": "báo cáo chẩn đoán",
    "TABULAR_DATA": "dữ liệu dạng bảng",
    "LIST_DATA": "dữ liệu dạng danh sách",
    "ENGINEERING_REPORT": "báo cáo kỹ thuật",
    "KEY_VALUE": "dữ liệu khóa-giá trị",
    "MIXED_CONTENT": "nội dung hỗn hợp",
    "UNKNOWN_TEXT": "văn bản chưa xác định",
    "BINARY_UNSUPPORTED": "tệp nhị phân",
}


def _processing(cfg: TextAdaptiveConfig) -> dict:
    blob = json.dumps(asdict(cfg), sort_keys=True, default=str)
    return {"parser_name": "text-adaptive", "parser_version": "text-adaptive-1.0",
            "config_hash": hashlib.sha256(blob.encode("utf-8")).hexdigest()}


class _PackageError(Exception):
    """Unreadable/locked/inaccessible file; carries the user-facing message."""


class PausedText(Exception):
    """Cancellation requested mid-file; carries the partial result."""

    def __init__(self, result: "TextResult"):
        super().__init__("paused")
        self.result = result


@dataclass
class ContentBlock:
    """Unified block with source line range (spec §16 provenance)."""

    text: str
    block_type: str = PARAGRAPH
    role: str | None = None          # title/heading/paragraph/list_item/...
    start_line: int | None = None
    end_line: int | None = None
    section: str | None = None
    order: int = 0
    score: float = 0.0
    table_profile: "TextTableProfile | None" = None


@dataclass
class TextResult:
    chunks: list
    page_count: int | None           # text files have no pages: always None
    detail: str
    status: str
    complete: bool
    mode: str
    metadata: dict
    processing: dict
    requires_review: bool = False


# ---------------------------------------------------------------------------
# Stage 15: sensitive-data protection (applied BEFORE anything is retained)
# ---------------------------------------------------------------------------

def _redact(line: str) -> tuple:
    """Field-name-preserving redaction of credential-like values. Regex-based
    detection is best-effort and does not guarantee complete secret coverage
    (spec §15). Bearer/Basic tokens are scrubbed BEFORE key-value assignments
    so ``auth-key: Bearer <token>`` cannot leak the token behind the key."""
    def _assign(match):
        value = match.group(3)
        if value.startswith(REDACTED[:9]) or value.lower() in ("bearer", "basic"):
            return match.group(0)          # already redacted / scheme keyword
        return f"{match.group(1)}{match.group(2)}{REDACTED}"

    def _bearer(match):
        return f"{match.group(1)} {REDACTED}"

    new = _BEARER_RE.sub(_bearer, line)
    new = _CRED_ASSIGN_RE.sub(_assign, new)
    new = _AKIA_RE.sub(REDACTED, new)
    hits = 1 if new != line else 0
    return new, hits


# ---------------------------------------------------------------------------
# Stage 1: inspection, encoding and binary detection
# ---------------------------------------------------------------------------

def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    good = sum(1 for ch in text if ch.isprintable() or ch in "\t\n\r\f")
    return good / len(text)


def _detect_encoding(sample: bytes) -> tuple:
    """Return (encoding_or_None, features). None => fall back to UTF-8 with
    counted replacements. Never guesses from null bytes alone: every UTF-16/
    UTF-32 hypothesis must validate by decoding and printable ratio."""
    features: dict = {"bom": None}
    if sample.startswith(codecs.BOM_UTF32_LE):
        features["bom"] = "utf-32-le"
        return "utf-32", features
    if sample.startswith(codecs.BOM_UTF32_BE):
        features["bom"] = "utf-32-be"
        return "utf-32", features
    if sample.startswith(codecs.BOM_UTF16_LE):
        features["bom"] = "utf-16-le"
        return "utf-16", features
    if sample.startswith(codecs.BOM_UTF16_BE):
        features["bom"] = "utf-16-be"
        return "utf-16", features
    if sample.startswith(codecs.BOM_UTF8):
        features["bom"] = "utf-8"
        return "utf-8-sig", features

    zeros = sample.count(b"\x00")
    if zeros:
        even = sum(1 for i in range(0, len(sample) - zeros + 1, 1)
                   if sample[i:i + 1] == b"\x00" and i % 2 == 0)
        mod4_zero = sum(1 for i in range(min(len(sample), 64))
                        if sample[i] == 0 and i % 4 in (1, 2, 3))
        features["null_even_ratio"] = round(even / max(1, zeros), 3)
        if mod4_zero >= 3 and len(sample) >= 8:
            for encoding, endian in (("utf-32-le", "le"), ("utf-32-be", "be")):
                try:
                    decoded = sample[:4096 - len(sample[:4096]) % 4].decode(encoding)
                except UnicodeDecodeError:
                    continue
                if _printable_ratio(decoded) >= 0.9:
                    features["bom"] = f"utf-32-{endian} (no BOM, validated)"
                    return encoding, features
        if zeros >= 2:
            for encoding in ("utf-16-le", "utf-16-be"):
                try:
                    decoded = sample[:4096 - len(sample[:4096]) % 2].decode(encoding)
                except UnicodeDecodeError:
                    continue
                if _printable_ratio(decoded) >= 0.9:
                    features["bom"] = f"{encoding} (no BOM, validated)"
                    return encoding, features
        return None, features
    try:
        sample.decode("utf-8")
        return "utf-8", features
    except UnicodeDecodeError:
        pass
    for encoding in ("cp1258", "cp1252"):
        try:
            sample.decode(encoding)
            return encoding, features
        except UnicodeDecodeError:
            continue
    return None, features


def _inspect(path: Path, cfg: TextAdaptiveConfig) -> dict:
    """Bounded inspection of the first INSPECTION_SAMPLE_BYTES only."""
    with path.open("rb") as stream:
        sample = stream.read(cfg.INSPECTION_SAMPLE_BYTES)
    size = path.stat().st_size
    encoding, enc_features = _detect_encoding(sample)
    features = {"file_size": size, "extension": path.suffix.casefold(),
                **enc_features}
    # Raw control-byte share (legacy read_code counts the same characters).
    # Skipped for validated multi-byte encodings: their null bytes are text,
    # not binary signal.
    if encoding and encoding.startswith(("utf-16", "utf-32")):
        features["control_ratio"] = 0.0
    else:
        forbidden = sum(1 for b in sample
                        if (b < 32 and b not in (9, 10, 12, 13)) or b == 127)
        features["control_ratio"] = round(forbidden / max(1, len(sample)), 4)
    if encoding:
        try:
            unit = (4 if encoding.startswith("utf-32")
                    else 2 if encoding.startswith("utf-16") else 1)
            trimmed = sample[:len(sample) - len(sample) % unit] if unit > 1 else sample
            decoded = trimmed.decode(encoding, errors="strict")
        except (UnicodeDecodeError, LookupError):
            decoded = sample.decode("utf-8", errors="replace")
    else:
        decoded = sample.decode("utf-8", errors="replace")
    features["_encoding"] = encoding
    features["replaced_in_sample"] = decoded.count("\ufffd")
    features["printable_ratio"] = round(_printable_ratio(decoded), 3)
    lines = decoded.splitlines() or []
    features["sample_lines"] = len(lines)
    lengths = sorted(len(line) for line in lines)
    if lengths:
        features["line_len_min"] = lengths[0]
        features["line_len_median"] = lengths[len(lengths) // 2]
        features["line_len_max"] = lengths[-1]
    features["timestamp_hits"] = len(_TIMESTAMP_RE.findall(decoded))
    severity_hits: Counter = Counter()
    for line in lines[:2000]:
        for match in _SEVERITY_RE.finditer(line[:120]):
            severity_hits[SEVERITY_ALIASES.get(match.group(1).upper(),
                                               match.group(1).upper())] += 1
    features["severity_hits"] = dict(sorted(severity_hits.items()))
    features["severity_line_ratio"] = round(
        sum(1 for line in lines if _SEVERITY_RE.search(line[:120])) / max(1, len(lines)), 3)
    numeric = len(_NUMERIC_TOKEN_RE.findall(decoded))
    words = len(re.findall(r"\S+", decoded))
    features["numeric_token_ratio"] = round(numeric / max(1, words), 3)
    delimiters = Counter()
    kv_lines = 0
    list_lines = 0
    heading_lines = 0
    for line in lines:
        for delim, name in (("\t", "tab"), (",", "comma"), (";", "semicolon"),
                            ("|", "pipe")):
            if line.count(delim) >= 1:
                delimiters[name] += 1
        if _KV_STRICT_RE.match(line) or _KV_PHRASE_RE.match(line):
            kv_lines += 1
        if _LIST_RE.match(line):
            list_lines += 1
        if _HEADING_RE.match(line) or _SECTION_WORD_RE.match(line):
            heading_lines += 1
    features["delimiter_lines"] = dict(delimiters)
    features["delimiter_consistency"] = round(
        max(delimiters.values(), default=0) / max(1, len(lines)), 3)
    features["kv_ratio"] = round(kv_lines / max(1, len(lines)), 3)
    features["list_ratio"] = round(list_lines / max(1, len(lines)), 3)
    features["heading_ratio"] = round(heading_lines / max(1, len(lines)), 3)
    normalized = [re.sub(r"\s+", " ", line).strip().casefold() for line in lines]
    unique = len(set(normalized))
    features["repeat_ratio"] = round(1 - unique / max(1, len(normalized)), 3)
    features["section_markers"] = sum(
        1 for line in lines if re.match(r"^\s*(?:={3,}|-{3,}|#{3,}|\*{3,})\s*$", line))
    features["encoding_fallback"] = encoding is None
    return features


def _classify_category(features: dict) -> str:
    """Advisory document-level classification (spec §5). Failure to decide
    yields UNKNOWN_TEXT and generic extraction continues."""
    try:
        severity_ratio = features.get("severity_line_ratio", 0)
        hits = sum(features.get("severity_hits", {}).values())
        if hits >= 3 and (severity_ratio >= 0.15 or features.get("repeat_ratio", 0) >= 0.4):
            return "EVENT_LOG"
        if severity_ratio >= 0.15 and features.get("timestamp_hits", 0) >= 3:
            return "EVENT_LOG"
        if features.get("kv_ratio", 0) >= 0.3:
            return "KEY_VALUE"
        if (features.get("delimiter_consistency", 0) >= 0.6
                and features.get("sample_lines", 0) >= 5):
            return "TABULAR_DATA"
        if features.get("list_ratio", 0) >= 0.3:
            return "LIST_DATA"
        text_probe = features.get("engineering_probe", "")
        eng_hits = sum(1 for kw in ("TCVN", "QCVN", "ETABS", "SAFE", "SAP2000",
                                    "MPCM", "ETABS", "concrete", "steel", "pile",
                                    "móng", "kết cấu", "bê tông", "thép", "tải")
                       if kw.lower() in text_probe.lower())
        if eng_hits >= 3 and features.get("heading_ratio", 0) >= 0.05:
            return "ENGINEERING_REPORT"
        if features.get("heading_ratio", 0) >= 0.05 or features.get("section_markers", 0) >= 2:
            return "PLAIN_TEXT"
        if features.get("repeat_ratio", 0) >= 0.5:
            return "EVENT_LOG"
        return "MIXED_CONTENT" if features.get("sample_lines", 0) >= 3 else "UNKNOWN_TEXT"
    except Exception:
        return "UNKNOWN_TEXT"


# ---------------------------------------------------------------------------
# Event segmentation and template profiling (spec §8)
# ---------------------------------------------------------------------------

def _normalize_template(message: str) -> str:
    """Controlled normalization: timestamps, long hex runs and >=5-digit
    serials fold; letter+digit identifiers, short numbers and decimals stay
    DISTINCT so messages with different error codes, instance ids or important
    values are never merged. Instance variety surfaces through per-template
    identifier lists and distinct raw-message diagnostics instead."""
    text = _TIMESTAMP_RE.sub("<TS>", message)
    text = _HEX_RUN_RE.sub("<H>", text)
    text = _LONG_RUN_RE.sub("<N>", text)
    return re.sub(r"\s+", " ", text).strip()[:300]


def _normalized_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


@dataclass
class TemplateStat:
    template: str
    severity: str = "UNKNOWN"
    count: int = 0
    first_line: int = 0
    last_line: int = 0
    first_raw: str = ""
    last_raw: str = ""
    identifiers: list = field(default_factory=list)
    identifier_overflow: int = 0


@dataclass
class DistinctDiagnostic:
    message: str
    severity: str
    count: int = 1
    first_line: int = 0
    last_line: int = 0


class EventProfiler:
    """Lightweight state machine: groups multiline events (stack traces,
    exceptions, continuations) instead of treating every line as an event.
    Never fabricates severity or timestamps; unknown stays unknown."""

    def __init__(self, cfg: TextAdaptiveConfig):
        self.cfg = cfg
        self.lines = 0
        self.events = 0
        self.severity_counts: Counter = Counter()
        self.templates: dict = {}          # normalized -> TemplateStat
        self.template_overflow = 0
        self.distinct_critical: dict = {}  # normalized raw msg -> DistinctDiagnostic
        self.distinct_warning: dict = {}
        self.diagnostic_overflow = 0
        self.status_lines: list = []
        self.status_seen: set = set()
        self.stacks: list = []
        self.stack_overflow = 0
        self.truncated_events = 0
        self._current: list = []
        self._current_line = 0
        self._current_severity = None

    # -- state machine -------------------------------------------------------

    def _flush(self):
        if not self._current:
            return
        raw = "\n".join(self._current)
        self.events += 1
        severity = self._current_severity or "UNKNOWN"
        self.severity_counts[severity] += 1
        template = _normalize_template(raw)
        if template:
            stat = self.templates.get(template)
            if stat is None:
                if len(self.templates) >= self.cfg.MAX_TEMPLATES:
                    self.template_overflow += 1
                else:
                    stat = TemplateStat(template=template, severity=severity,
                                         first_line=self._current_line,
                                         last_line=self._current_line,
                                         first_raw=raw[:500], last_raw=raw[:500])
                    self.templates[template] = stat
            if stat is not None:
                stat.count += 1
                stat.last_line = self._current_line
                stat.last_raw = raw[:500]
                if stat.count <= self.cfg.MAX_IDENTIFIERS_PER_TEMPLATE:
                    for token in _ID_TOKEN_RE.findall(raw[:500]):
                        if token not in stat.identifiers:
                            stat.identifiers.append(token)
                            if len(stat.identifiers) >= self.cfg.MAX_IDENTIFIERS_PER_TEMPLATE:
                                stat.identifier_overflow += 1
                                break
                elif stat.identifier_overflow == 0:
                    stat.identifier_overflow += 1
        if severity in ("FATAL", "CRITICAL", "ERROR"):
            key = template or _normalized_key(raw)[:400]
            entry = self.distinct_critical.get(key)
            if entry is None:
                if len(self.distinct_critical) >= self.cfg.MAX_DISTINCT_CRITICAL:
                    self.diagnostic_overflow += 1
                else:
                    self.distinct_critical[key] = DistinctDiagnostic(
                        message=raw[:2000], severity=severity,
                        first_line=self._current_line, last_line=self._current_line)
            else:
                entry.count += 1
                entry.last_line = self._current_line
        elif severity == "WARNING":
            key = template or _normalized_key(raw)[:400]
            if key not in self.distinct_warning:
                if len(self.distinct_warning) >= self.cfg.MAX_DISTINCT_WARNING:
                    self.diagnostic_overflow += 1
                else:
                    self.distinct_warning[key] = DistinctDiagnostic(
                        message=raw[:1000], severity=severity,
                        first_line=self._current_line, last_line=self._current_line)
            else:
                self.distinct_warning[key].count += 1
                self.distinct_warning[key].last_line = self._current_line
        # Explicit status lines: report the matching line, not the whole
        # (possibly multiline) event, so status text is never truncated away
        # by event merging.
        status_line = None
        for part in reversed(self._current):
            part = part.strip()
            if part and _STATUS_RE.search(part[:400]):
                status_line = part
                break
        if status_line is not None and self._current_severity not in ROUTINE_SEVERITIES:
            self._record_status(status_line, self._current_line)
        if (any(_STACK_START_RE.search(part) for part in self._current)
                or (len(self._current) > 2
                    and any(_STACK_CONT_RE.match(part)
                            for part in self._current[1:]))):
            self._record_stack(raw)
        self._current = []
        self._current_severity = None

    def _record_status(self, raw: str, line_no: int):
        key = _normalized_key(raw)
        if key in self.status_seen or len(self.status_lines) >= self.cfg.MAX_STATUS_LINES:
            if key not in self.status_seen:
                self.diagnostic_overflow += 1
            return
        self.status_seen.add(key)
        self.status_lines.append({"message": raw[:400], "line": line_no})

    def _record_stack(self, raw: str):
        if len(self.stacks) >= self.cfg.MAX_STACK_TRACES:
            self.stack_overflow += 1
            return
        self.stacks.append({"message": raw[:2000], "line": self._current_line})

    @staticmethod
    def _is_start(line: str) -> bool:
        head = line[:120]
        if _SEVERITY_RE.search(head) or _TIMESTAMP_RE.search(head):
            return True
        return False

    def feed(self, line_no: int, line: str):
        self.lines += 1
        stripped = line.strip()
        if not stripped:
            self._flush()
            return
        truncated = len(line) > self.cfg.MAX_LINE_CHARS
        working = line[:self.cfg.MAX_LINE_CHARS] if truncated else line
        is_start = self._is_start(working)
        continuation = (self._current and not is_start
                        and (_STACK_CONT_RE.match(working)
                             or _EXCEPTION_RE.match(working)
                             or working[:1] in (" ", "\t")
                             or (self._current and self._current[-1]
                                 and self._current[-1][-1:] not in _SENTENCE_END
                                 and len("\n".join(self._current))
                                 + len(working) <= self.cfg.MAX_EVENT_CHARS)))
        if self._current and (is_start or not continuation):
            self._flush()
        if not self._current:
            self._current_line = line_no
            head = working[:200]
            match = _SEVERITY_RE.search(head)
            self._current_severity = (SEVERITY_ALIASES.get(match.group(1).upper(),
                                                           match.group(1).upper())
                                      if match else None)
        if truncated:
            self.truncated_events += 1
        current_size = len("\n".join(self._current))
        if current_size + len(working) > self.cfg.MAX_EVENT_CHARS:
            self._flush()
            self.truncated_events += 1
            self._current = [working[:self.cfg.MAX_EVENT_CHARS]]
            self._current_line = line_no
            head = working[:200]
            match = _SEVERITY_RE.search(head)
            self._current_severity = (SEVERITY_ALIASES.get(match.group(1).upper(),
                                                           match.group(1).upper())
                                      if match else None)
        else:
            self._current.append(working)

    def finish(self):
        self._flush()


# ---------------------------------------------------------------------------
# Streaming table profiling (spec §10) with online statistics
# ---------------------------------------------------------------------------

def _parse_number(value: str):
    """Return (float_or_None, kind) where kind is 'ok', 'invalid' (NaN/Inf/
    *****/N/A preserved as explicit indicators, never zero-filled) or 'text'."""
    text = value.strip().replace("\u2212", "-")
    if not text:
        return None, "empty"
    if text.lower() in _INVALID_VALUES:
        return None, "invalid"
    if _NUM_CLEAN_RE.match(text):
        text = text.replace(",", "")
    elif _NUM_COMMA_RE.match(text):
        text = text.replace(".", "").replace(",", ".")
    try:
        return float(text), "ok"
    except ValueError:
        return None, "text"


@dataclass
class ColumnStats:
    name: str
    n_numeric: int = 0
    n_total: int = 0
    n_invalid: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0
    minimum_record: str | None = None
    maximum_record: str | None = None
    samples: list = field(default_factory=list)
    identifier_like: bool = False


@dataclass
class TextTableProfile:
    index: int
    title: str | None = None
    headers: list = field(default_factory=list)
    delimiter: str = ""
    rows: int = 0
    repeated_headers: int = 0
    truncated: bool = False
    facts: list = field(default_factory=list)
    invalid_cells: int = 0
    columns: list = field(default_factory=list)   # ColumnStats
    raw_rows: list | None = None                  # verbatim rows while budget
    raw_complete: bool = True
    start_line: int = 0
    end_line: int = 0

    def render(self) -> list:
        lines = [self.title or f"Bảng {self.index}"]
        if self.start_line:
            lines[0] += f" (dòng {self.start_line}–{self.end_line}"
            lines[0] += f", {self.delimiter})" if self.delimiter else ")"
        if self.headers:
            lines.append("Cột: " + " | ".join(h for h in self.headers if h))
        summary = f"Dữ liệu: {self.rows} dòng"
        if self.repeated_headers:
            summary += f" · {self.repeated_headers} tiêu đề lặp"
        if self.truncated:
            summary += " · bảng rất dài, chỉ quét có giới hạn"
        lines.append(summary)
        for column in self.columns:
            if column.n_numeric and column.n_numeric >= 3 and not column.identifier_like:
                text = (f"{column.name}: n={column.n_numeric}, "
                        f"min={column.minimum:g}, max={column.maximum:g}")
                if column.n_numeric >= 2:
                    variance = column.m2 / (column.n_numeric - 1)
                    text += f", TB={column.mean:.6g}, Var={variance:.6g}"
                if column.minimum_record:
                    text += f" · min@{column.minimum_record}"
                if column.maximum_record:
                    text += f" · max@{column.maximum_record}"
                lines.append(text)
            elif column.n_invalid:
                lines.append(f"{column.name}: {column.n_invalid} giá trị không hợp lệ "
                             "(NaN/***** /N/A giữ nguyên chỉ dấu nguồn)")
        if self.invalid_cells:
            lines.append(f"Tổng ô không hợp lệ: {self.invalid_cells}")
        lines.extend(self.facts[:40])
        for column in self.columns:
            for sample in column.samples[:self._sample_limit()]:
                lines.append(f"Mẫu {column.name}: {sample}")
        return lines

    def _sample_limit(self) -> int:
        return 2


class TableProfiler:
    """Detects delimited / whitespace-fixed / ASCII-rule tables in a stream.
    Whitespace lines only become tables when column starts are stable
    (spec §10: never assume every whitespace-separated line is a row)."""

    def __init__(self, cfg: TextAdaptiveConfig, raw_budget: int):
        self.cfg = cfg
        self.raw_budget = raw_budget
        self.profiles: list = []
        self.overflow = 0
        self._rows: list = []          # [(line_no, cells, raw)]
        self._delimiter = None
        self._starts: list = []        # whitespace column starts per row
        self._start_line = 0
        self._raw_chars = 0

    @staticmethod
    def _cells(line: str, delimiter: str | None):
        if delimiter == "tab":
            return line.split("\t")
        if delimiter == "comma":
            return [part.strip() for part in line.split(",")]
        if delimiter == "semicolon":
            return [part.strip() for part in line.split(";")]
        if delimiter == "pipe":
            return [part.strip() for part in line.strip().strip("|").split("|")]
        if delimiter == "whitespace":
            parts = _WS_SPLIT_RE.split(line.strip())
            return parts
        return []

    def _detect(self, line: str):
        for delimiter, name in (("\t", "tab"), ("|", "pipe"), (";", "semicolon"),
                                (",", "comma")):
            if delimiter in line:
                parts = self._cells(line, name)
                filled = [p for p in parts if p.strip()]
                if len(filled) >= 2:
                    return name, parts
        parts = _WS_SPLIT_RE.split(line.strip())
        if len(parts) >= 2:
            return "whitespace", parts
        return None, []

    def feed(self, line_no: int, line: str, raw_row_allowed: bool) -> bool:
        """Feed one line; return True when it is unambiguous table content
        (an ASCII rule inside an open table, or a row of a tab/pipe/semicolon/
        comma table). Whitespace candidates return False so they remain
        available as prose until the stability check decides at flush time."""
        if _RULE_LINE_RE.match(line):
            return bool(self._rows)          # ASCII border: keep table open
        delimiter, cells = self._detect(line)
        if delimiter is None:
            self.flush()
            return False
        filled = [cell for cell in cells if cell.strip()]
        if len(filled) < 2:
            self.flush()
            return False
        if self._rows:
            same = (delimiter == self._delimiter
                    or (delimiter == "whitespace"
                        and self._delimiter in (None, "whitespace")))
            if not same:
                self.flush()
        if not self._rows:
            self._start_line = line_no
            self._delimiter = delimiter
            self._starts = []
        if delimiter == "whitespace":
            starts = []
            position = 0
            for part in cells:
                index = line.find(part, position)
                if index < 0:
                    index = position
                starts.append(index)
                position = index + len(part)
            self._starts.append(tuple(starts))
        if len(self._rows) >= self.cfg.MAX_TABLE_ROWS_SCAN:
            self.flush()
            return False
        if raw_row_allowed and self._raw_chars + len(line) <= self.raw_budget:
            self._rows.append((line_no, cells, line))
            self._raw_chars += len(line)
        else:
            self._rows.append((line_no, cells, None))
        return delimiter != "whitespace"

    def flush(self):
        if not self._rows:
            return
        if self._delimiter == "whitespace":
            stable = self._column_stability()
            if len(self._rows) < 4 or stable < 0.7:
                self._rows = []
                self._delimiter = None
                return
        elif len(self._rows) < 2:
            # A single delimited row is prose/code that happens to contain
            # commas (e.g. 'File "x", line 8'), never a table.
            self._rows = []
            self._delimiter = None
            return
        profile = self._build()
        if profile is not None:
            if len(self.profiles) >= self.cfg.MAX_TABLES:
                self.overflow += 1
            else:
                self.profiles.append(profile)
        self._rows = []
        self._delimiter = None
        self._starts = []

    def _column_stability(self) -> float:
        if not self._starts:
            return 0.0
        counter: Counter = Counter(self._starts)
        best = counter.most_common(1)[0][1]
        return best / len(self._starts)

    def _build(self) -> TextTableProfile | None:
        rows = [(line_no, [cell.strip() for cell in cells])
                for line_no, cells, _raw in self._rows]
        if not rows:
            return None
        profile = TextTableProfile(index=len(self.profiles) + 1,
                                   delimiter=self._delimiter or "whitespace",
                                   start_line=rows[0][0], end_line=rows[-1][0])
        raw_rows = [raw for _line, _cells, raw in self._rows if raw is not None]
        if len(raw_rows) == len(rows):
            profile.raw_rows = raw_rows
        else:
            profile.raw_complete = False
        first = rows[0][1]
        numeric_first = sum(1 for cell in first
                            if _parse_number(cell)[1] in ("ok", "invalid"))
        if len([c for c in first if c.strip()]) >= 2 and numeric_first <= len(first) // 2:
            profile.headers = [cell[:60] for cell in first]
            data_rows = rows[1:]
        else:
            profile.headers = []
            data_rows = rows
        for line_no, cells in data_rows:
            if profile.headers and cells == profile.headers:
                profile.repeated_headers += 1
                continue
            if not any(cell.strip() for cell in cells):
                continue
            profile.rows += 1
            if profile.rows <= 2:
                profile.facts.extend(
                    line for line in _match_facts(" | ".join(cell for cell in cells if cell.strip()))
                )
        self._profile_columns(profile, data_rows)
        if profile.rows or profile.headers:
            return profile
        return None

    def _profile_columns(self, profile: TextTableProfile, data_rows: list):
        width = max((len(cells) for _line, cells in data_rows), default=0)
        width = max(width, len(profile.headers))
        for index in range(width):
            name = (profile.headers[index] if index < len(profile.headers)
                    else f"Cột {index + 1}")
            column = ColumnStats(name=name[:60])
            values = []
            numeric_values = []
            for line_no, cells in data_rows:
                if index >= len(cells):
                    continue
                value = cells[index]
                values.append(value)
                column.n_total += 1
                number, kind = _parse_number(value)
                if kind == "ok":
                    column.n_numeric += 1
                    if len(column.samples) < 6:
                        column.samples.append(value)
                    numeric_values.append((number, line_no, cells))
                elif kind == "invalid":
                    column.n_invalid += 1
                    profile.invalid_cells += 1
            if numeric_values:
                numbers = [item[0] for item in numeric_values]
                column.mean = sum(numbers) / len(numbers)
                column.minimum = min(numbers)
                column.maximum = max(numbers)
                column.m2 = sum((n - column.mean) ** 2 for n in numbers)
                def _record(line_no, cells, number):
                    identifier = next((cell for cell in cells
                                       if cell.strip() and _IDENTIFIER.search(cell)), None)
                    first = next((cell for cell in cells if cell.strip()), "")
                    return f"dòng {line_no} ({identifier or first or '?'}) = {number:g}"
                low = min(numeric_values, key=lambda item: item[0])
                high = max(numeric_values, key=lambda item: item[0])
                column.minimum_record = _record(low[1], low[2], low[0])
                column.maximum_record = _record(high[1], high[2], high[0])
                identifier_hits = sum(1 for value in values
                                      if value.strip() and _IDENTIFIER.fullmatch(value.strip()))
                ordinal_hits = sum(1 for value in values
                                   if value.strip() and (_ORDINAL.fullmatch(value.strip())
                                                         or _CODE.search(value)))
                non_numeric = column.n_total - column.n_numeric - column.n_invalid
                column.identifier_like = (
                    column.n_numeric == 0
                    or identifier_hits >= 0.8 * max(1, column.n_total)
                    or ordinal_hits >= 0.8 * max(1, column.n_total)
                    or non_numeric >= 0.8 * column.n_total)
            column.samples = column.samples[:self.cfg.MAX_TABLE_SAMPLES_PER_COLUMN]
            if column.n_numeric or column.n_invalid:
                profile.columns.append(column)


def _match_facts(line: str) -> list:
    facts = []
    if _ALERT.search(line):
        facts.append(line[:400])
    elif _TOTAL.search(line):
        facts.append(line[:400])
    elif _REFERENCE.search(line):
        facts.append(line[:400])
    elif _NOTE.match(line):
        facts.append(line[:400])
    return facts


# ---------------------------------------------------------------------------
# Key-value profiling (spec §12)
# ---------------------------------------------------------------------------

class KvProfiler:
    def __init__(self, cfg: TextAdaptiveConfig):
        self.cfg = cfg
        self.pairs: dict = {}
        self.overflow = 0

    def feed(self, line_no: int, line: str, section: str | None) -> bool:
        """Return True when the line was retained by the KV profile (so the
        caller may skip it as prose in PROFILE mode). False when it did not
        match or was not retained (overflow): prose keeps the line."""
        match = _KV_STRICT_RE.match(line) or _KV_PHRASE_RE.match(line)
        if not match:
            return False
        key = match.group(1).strip()[:60]
        value = match.group(2).strip()[:500]
        entry = self.pairs.get(key)
        if entry is None:
            if len(self.pairs) >= self.cfg.MAX_KV_KEYS:
                self.overflow += 1
                return False
            self.pairs[key] = {"values": [(value, line_no)], "count": 1,
                               "section": section, "overflow": 0}
            return True
        entry["count"] += 1
        if len(entry["values"]) < self.cfg.MAX_KV_VALUES_PER_KEY:
            if all(value != existing for existing, _line in entry["values"]):
                entry["values"].append((value, line_no))
        elif entry["overflow"] == 0:
            entry["overflow"] += 1
        return True


# ---------------------------------------------------------------------------
# Block collection (bounded candidates, spec §13/§14)
# ---------------------------------------------------------------------------

class BlockCollector:
    def __init__(self, cfg: TextAdaptiveConfig):
        self.cfg = cfg
        self.blocks: list = []
        self.order = 0
        self.paragraph_chars = 0
        # FULL phase must hold every verbatim char up to FULL_EXTRACT_MAX_CHARS
        # (spec §6); the switch to PROFILE resets the budget to the semantic
        # candidate target so PROFILE prose gets its own bounded allowance.
        self.budget = cfg.FULL_EXTRACT_MAX_CHARS + 4 * cfg.MAX_CHUNK_CHARS
        self.blocks_omitted = 0
        self.paragraphs_omitted = 0
        self.dedup_off = False
        self._seen: set = set()
        self._paragraph: list = []
        self._paragraph_line: int | None = None
        self._section: str | None = None
        self._sections: list = []
        self._section_start = 0
        self.sections = self._sections

    def _add(self, block: ContentBlock):
        key = _normalized_key(block.text)
        if key:
            if len(self._seen) >= 2 * self.cfg.MAX_CANDIDATE_BLOCKS:
                self.dedup_off = True
            elif key in self._seen:
                return
            else:
                self._seen.add(key)
        if len(self.blocks) >= self.cfg.MAX_CANDIDATE_BLOCKS:
            self.blocks_omitted += 1
            return
        block.order = self.order
        self.order += 1
        block.section = self._section
        self.blocks.append(block)

    def heading(self, text: str, line_no: int):
        self.flush_paragraph(line_no - 1)
        title = text.strip()[:120]
        if len(self._sections) < self.cfg.MAX_SECTIONS:
            self._sections.append({"title": title, "start": line_no, "end": line_no})
        else:
            self._sections[-1]["end"] = line_no
        self._section = title
        role = "title" if len(title) <= 80 and not _LIST_RE.match(title) else "heading"
        block_type = TITLE if _HEADING_RE.match(text) and len(title) <= 80 else HEADING
        self._add(ContentBlock(text=title, block_type=block_type, role=role,
                               start_line=line_no, end_line=line_no))

    def note(self, text: str, line_no: int):
        self._add(ContentBlock(text=text[:2000], block_type=NOTE, role="note",
                               start_line=line_no, end_line=line_no))

    def paragraph(self, text: str, start_line: int, end_line: int):
        if self.paragraph_chars + len(text) > self.budget:
            self.paragraphs_omitted += 1
            return
        self.paragraph_chars += len(text)
        self._add(ContentBlock(text=text, block_type=PARAGRAPH,
                               role="paragraph", start_line=start_line,
                               end_line=end_line))

    def flush_paragraph(self, end_line: int | None):
        if self._paragraph:
            text = "\n".join(self._paragraph)
            self.paragraph(text, self._paragraph_line or end_line or 0,
                           end_line or self._paragraph_line or 0)
            self._paragraph = []
            self._paragraph_line = None

    def accumulate(self, text: str, line_no: int):
        if self._paragraph_line is None:
            self._paragraph_line = line_no
        self._paragraph.append(text)
        if len("\n".join(self._paragraph)) >= 4000:
            self.flush_paragraph(line_no)

    def close_section(self, line_no: int):
        if self._sections:
            self._sections[-1]["end"] = line_no


@dataclass
class _Counters:
    physical_lines: int = 0
    decoded_chars: int = 0
    replaced_chars: int = 0
    long_lines: int = 0
    decode_failures: int = 0


# ---------------------------------------------------------------------------
# Main streaming driver
# ---------------------------------------------------------------------------

class _TextExtractor:
    def __init__(self, cfg: TextAdaptiveConfig, cancel=None):
        self.cfg = cfg
        self.cancel = cancel
        self.counters = _Counters()
        self.mode = FULL_EXTRACTION
        self.full_chars = 0
        self.events = EventProfiler(cfg)
        self.tables = TableProfiler(cfg, raw_budget=cfg.FULL_EXTRACT_MAX_CHARS)
        self.kv = KvProfiler(cfg)
        self.blocks = BlockCollector(cfg)
        self.encoding = None
        self.encoding_note = None
        self.bytes_read = 0
        self.file_name = None
        self.category = "UNKNOWN_TEXT"
        self.errors: list = []
        self.stats: Counter = Counter()
        self.redactions = 0
        self._in_private_key = False
        self._since_cancel = 0

    # -- helpers -----------------------------------------------------------

    def _progress(self, event: str, **fields):
        if self.progress is not None:
            self.progress(event=event, **fields)

    progress = None

    def _check_cancel(self, line_no: int):
        self._since_cancel += 1
        if self._since_cancel >= self.cfg.CANCEL_CHECK_LINES:
            self._since_cancel = 0
            if self.cancel is not None and self.cancel():
                raise PausedText(_partial_result(self, "Tạm dừng giữa tệp."))

    # -- line dispatch ------------------------------------------------------

    def handle_line(self, line_no: int, raw_line: str):
        counters = self.counters
        counters.physical_lines += 1
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if len(line) > self.cfg.MAX_LINE_CHARS:
            counters.long_lines += 1
            line = line[:self.cfg.MAX_LINE_CHARS]
        counters.decoded_chars += len(line) + 1
        if self.mode == FULL_EXTRACTION:
            self.full_chars += len(line) + 1
            if self.full_chars > self.cfg.FULL_EXTRACT_MAX_CHARS:
                self.mode = PROFILE_EXTRACTION
                # PROFILE gets its own prose budget: the FULL-phase verbatim
                # collection (bounded by FULL_EXTRACT_MAX_CHARS) must not
                # consume the PROFILE candidate paragraph budget.
                self.blocks.paragraph_chars = 0
                self.blocks.budget = int(self.cfg.TARGET_SEMANTIC_CHUNKS
                                         * self.cfg.MAX_CHUNK_CHARS * 1.2)
                self._progress("mode", mode="PROFILE_EXTRACTION",
                               line=line_no, chars=self.full_chars)
        if self.cfg.ENABLE_REDACTION:
            if self._in_private_key:
                self.stats["redacted_private_key_lines"] += 1
                if _PK_END_RE.search(line):
                    self._in_private_key = False
                return
            if _PK_BEGIN_RE.search(line):
                self._in_private_key = not _PK_END_RE.search(line)
                self.stats["redactions"] += 1
                self.redactions += 1
                line = _PK_BEGIN_RE.sub(REDACTED, line)
                if not self._in_private_key:
                    line = REDACTED
            else:
                redacted, hits = _redact(line)
                if hits:
                    self.stats["redactions"] += 1
                    self.redactions += hits
                    line = redacted
        self._dispatch(line, line_no)

    def _dispatch(self, line: str, line_no: int):
        stripped = line.strip()
        consumed = self.tables.feed(
            line_no, line, raw_row_allowed=(self.mode == FULL_EXTRACTION))
        self.events.feed(line_no, line)
        is_kv = self.kv.feed(line_no, line, self.blocks._section)
        if not stripped:
            self.blocks.flush_paragraph(line_no - 1)
            return
        if (_HEADING_RE.match(line) or _SECTION_WORD_RE.match(line)
                or (_looks_like_title(line) and not _event_like_line(line))):
            self.blocks.flush_paragraph(line_no - 1)
            self.blocks.heading(line, line_no)
            return
        if self.mode == PROFILE_EXTRACTION and (consumed or is_kv
                                                or _event_like_line(line)):
            # Table rows, retained key-value lines and raw log entries are
            # carried by their profiles in PROFILE mode; never duplicate them
            # as prose blocks (bounded paragraph budget stays for real prose).
            self.blocks.flush_paragraph(line_no - 1)
            return
        self.blocks.accumulate(line, line_no)

    def finish(self):
        self.events.finish()
        self.tables.flush()
        self.blocks.flush_paragraph(self.counters.physical_lines)
        self.blocks.close_section(self.counters.physical_lines)


def _partial_result(extractor: _TextExtractor, detail: str) -> TextResult:
    blocks = [b for b in extractor.blocks.blocks if b.text.strip()]
    chunks = _full_chunks(blocks, extractor.cfg) if blocks else []
    total_chars = sum(len(b.text) for b in blocks)
    return TextResult(
        chunks=chunks, page_count=None,
        detail=detail + f" Đã giữ {len(blocks)} khối, {total_chars} ký tự.",
        status="PAUSED", complete=False, mode="INTERRUPTED",
        metadata={"mode": "INTERRUPTED",
                  "physical_lines": extractor.counters.physical_lines,
                  "decoded_chars": extractor.counters.decoded_chars,
                  "redactions": extractor.redactions},
        processing=_processing(extractor.cfg), requires_review=True)


# ---------------------------------------------------------------------------
# FULL assembly (mechanical, verbatim, spec §6)
# ---------------------------------------------------------------------------

def _full_chunks(blocks: list, cfg: TextAdaptiveConfig) -> list:
    """FULL_EXTRACTION: every block in source order, grouped mechanically at
    headings; no summarization, no truncation (fill_silver.split_chunks
    re-splits at MAX_CHUNK_CHARS without losing content)."""
    chunks: list = []
    group: list = []
    group_size = 0
    title = None

    def flush():
        nonlocal group, group_size
        if group:
            content = "\n".join(b.text.strip() for b in group if b.text.strip())
            if content.strip():
                start = group[0].start_line
                end = group[-1].end_line
                provenance = {"stage": "text_adaptive", "mode": "full"}
                if start is not None:
                    provenance["source_lines"] = [start, end]
                chunks.append({
                    "chunk_no": len(chunks) + 1,
                    "page_number": None,
                    "section_title": title or "Nội dung tệp",
                    "content": content,
                    "provenance": provenance,
                })
        group = []
        group_size = 0

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue
        standalone = block.block_type in (TABLE, DIAG, STACK)
        starts_section = block.role in ("heading", "title")
        if standalone:
            flush()
        elif starts_section and group:
            flush()
        if starts_section:
            title = text.split("\n", 1)[0][:120]
        group.append(block)
        group_size += len(text)
        if group_size > 4 * cfg.MAX_CHUNK_CHARS and not standalone:
            flush()
    flush()
    return chunks


def _metadata(extractor: _TextExtractor, features: dict, category: str,
              mode: str, total_chars: int, unstable: bool, budget_stop: bool) -> dict:
    events = extractor.events
    tables = extractor.tables
    stats = extractor.stats
    template_total = sum(stat.count for stat in events.templates.values()) + events.template_overflow
    return {
        "mode": mode,
        "encoding": extractor.encoding or "utf-8 (fallback, có ký tự thay thế)",
        "encoding_note": extractor.encoding_note,
        "inspection": {key: value for key, value in features.items()
                       if key != "engineering_probe"},
        "category": category,
        "physical_lines": extractor.counters.physical_lines,
        "decoded_chars": total_chars,
        "events": {"parsed": events.events,
                   "severity_distribution": dict(sorted(events.severity_counts.items())),
                   "templates": len(events.templates),
                   "template_occurrences": template_total,
                   "template_overflow_approximate": events.template_overflow,
                   "truncated_events": events.truncated_events,
                   "long_lines_truncated": extractor.counters.long_lines},
        "diagnostics": {
            "distinct_critical_retained": len(events.distinct_critical),
            "distinct_warning_retained": len(events.distinct_warning),
            "diagnostic_overflow": events.diagnostic_overflow,
            "status_lines": len(events.status_lines),
            "stack_traces": len(events.stacks),
            "stack_overflow": events.stack_overflow,
        },
        "tables": {"profiles": len(tables.profiles),
                   "overflow": tables.overflow,
                   "rows_scanned": sum(p.rows for p in tables.profiles)},
        "key_values": {"keys": len(extractor.kv.pairs),
                       "overflow": extractor.kv.overflow},
        "blocks": {"retained": len(extractor.blocks.blocks),
                   "omitted": extractor.blocks.blocks_omitted
                   + extractor.blocks.paragraphs_omitted,
                   "dedup_degraded": extractor.blocks.dedup_off},
        "redactions": extractor.redactions,
        "decode": {"replaced_chars": extractor.counters.replaced_chars,
                   "encoding_fallback": features.get("encoding_fallback", False),
                   "uncertain_encoding": (features.get("printable_ratio", 1.0)
                                          < 0.9)},
        "coverage": {"bytes_read": extractor.bytes_read,
                     "read_budget_stop": budget_stop,
                     "source_unstable": unstable,
                     "read_budget_bytes": extractor.cfg.READ_BUDGET_BYTES},
        "errors": extractor.errors[:20],
    }


def _assemble(extractor: _TextExtractor, cfg: TextAdaptiveConfig,
              features: dict, unstable: bool, budget_stop: bool) -> TextResult:
    from . import summarize as _summarize

    total_chars = extractor.counters.decoded_chars
    category = extractor.category
    has_failures = (
        extractor.counters.replaced_chars > 0
        or extractor.stats["redactions"] > 0
        or extractor.events.template_overflow > 0
        or extractor.events.diagnostic_overflow > 0
        or extractor.events.truncated_events > 0
        or extractor.tables.overflow > 0
        or extractor.kv.overflow > 0
        or extractor.blocks.blocks_omitted > 0
        or extractor.blocks.paragraphs_omitted > 0
        or extractor.counters.long_lines > 0
        or extractor.events.stack_overflow > 0
        or budget_stop
        or unstable
        or bool(extractor.errors)
    )
    blocks = [b for b in extractor.blocks.blocks if b.text.strip()]
    mode = extractor.mode
    if not blocks and not extractor.events.templates:
        detail = ("Tệp không có nội dung chữ nào trích xuất được."
                  if not has_failures else "Trích xuất thất bại.")
        chunks = []
        complete = False
    elif extractor.mode == FULL_EXTRACTION and blocks:
        # FULL_EXTRACTION keeps everything verbatim (redaction was applied
        # before retention); failures downgrade completeness, not the mode.
        chunks = _full_chunks(blocks, cfg)
        detail = _full_detail(extractor, cfg, total_chars, features, category)
        complete = not has_failures
    else:
        mode = PROFILE_EXTRACTION
        detail, chunks = _summarize.summarize_profile(
            blocks, extractor, cfg, features, category, total_chars)
        complete = False

    if chunks:
        status = "PARTIAL" if has_failures else "SUCCESS"
    else:
        status = "METADATA_ONLY" if not has_failures else "FAILED"

    requires_review = (status in ("PARTIAL", "FAILED")
                       or mode != FULL_EXTRACTION
                       or not complete
                       or extractor.redactions > 0)
    return TextResult(chunks=chunks, page_count=None, detail=detail,
                      status=status, complete=complete, mode=mode,
                      metadata=_metadata(extractor, features, category, mode,
                                         total_chars, unstable, budget_stop),
                      processing=_processing(cfg), requires_review=requires_review)


def _full_detail(extractor: _TextExtractor, cfg: TextAdaptiveConfig,
                 total_chars: int, features: dict, category: str) -> str:
    label = CATEGORY_LABELS.get(category, "tệp văn bản")
    parts = [f"Tệp {label} — {extractor.counters.physical_lines} dòng, "
             f"{total_chars} ký tự (trích xuất đầy đủ, giữ nguyên thứ tự nguồn)."]
    if extractor.events.events:
        severities = dict(sorted(extractor.events.severity_counts.items()))
        parts.append(f"{extractor.events.events} sự kiện, mức: "
                     + ", ".join(f"{name}={count}" for name, count in severities.items()) + ".")
    if extractor.tables.profiles:
        parts.append(f"{len(extractor.tables.profiles)} bảng, "
                     f"{sum(p.rows for p in extractor.tables.profiles)} dòng dữ liệu.")
    if extractor.kv.pairs:
        parts.append(f"{len(extractor.kv.pairs)} tham số khóa-giá trị.")
    if extractor.redactions:
        parts.append(f"{extractor.redactions} giá trị nhạy cảm đã che (giữ tên trường).")
    return " ".join(parts)[:cfg.MAX_DETAIL_CHARS]


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def extract_text(path, *, config: TextAdaptiveConfig | None = None,
                 progress=None, cancel=None) -> TextResult:
    """Extract one text/log file. Raises only for caller bugs; unreadable
    files return FAILED results (batch-level errors are the caller's
    responsibility, matching registry.extract)."""
    cfg = config or TextAdaptiveConfig()
    path = Path(path)
    suffix = path.suffix.casefold()
    if suffix not in TEXT_EXTS:
        return TextResult(chunks=[], page_count=None,
                          detail=f"Đuôi định dạng văn bản chưa hỗ trợ: {suffix or '(không đuôi)'}",
                          status="UNSUPPORTED", complete=False, mode="NONE",
                          metadata={"file_name": path.name},
                          processing=_processing(cfg), requires_review=True)
    try:
        before = path.stat()
    except OSError as error:
        return TextResult(chunks=[], page_count=None,
                          detail=f"Không đọc được tệp: {type(error).__name__}: {error}",
                          status="FAILED", complete=False, mode="NONE",
                          metadata={"file_name": path.name},
                          processing=_processing(cfg), requires_review=True)

    extractor = _TextExtractor(cfg, cancel)
    extractor.progress = progress
    extractor.file_name = path.name
    try:
        features = _inspect(path, cfg)
    except OSError as error:
        return TextResult(chunks=[], page_count=None,
                          detail=f"Không đọc được tệp: {type(error).__name__}: {error}",
                          status="FAILED", complete=False, mode="NONE",
                          metadata={"file_name": path.name},
                          processing=_processing(cfg), requires_review=True)

    # Binary files disguised as text: refuse to export garbage (spec §4).
    # Two signals: the printable ratio of the decoded sample, and the raw
    # control-byte share (replacement chars are printable and would otherwise
    # mask random binary; ANSI-escape logs stay far below the control share).
    printable = features.get("printable_ratio", 0.0)
    control_ratio = features.get("control_ratio", 0.0)
    if features.get("file_size", 0) >= 8 and (
            printable < cfg.BINARY_PRINTABLE_RATIO
            or control_ratio >= cfg.BINARY_CONTROL_RATIO):
        return TextResult(chunks=[], page_count=None,
                          detail="Tệp có ký tự điều khiển/nhị phân, chưa xác nhận là văn bản.",
                          status="UNSUPPORTED", complete=False, mode="NONE",
                          metadata={"file_name": path.name, "inspection": features},
                          processing=_processing(cfg), requires_review=True)

    encoding = features.get("_encoding")
    extractor.encoding = encoding
    if encoding is None:
        extractor.encoding = "utf-8"
        extractor.encoding_note = ("Không xác định được bảng mã; giải mã UTF-8 "
                                   "có đếm ký tự thay thế.")
    extractor.category = _classify_category(features)

    bytes_read = 0
    budget_stop = False
    try:
        with path.open("rb") as stream:
            decoder = codecs.getincrementaldecoder(
                extractor.encoding if encoding else "utf-8")(errors="replace")
            pending = ""
            line_no = 0
            while True:
                if bytes_read >= cfg.READ_BUDGET_BYTES:
                    budget_stop = True
                    break
                data = stream.read(cfg.READ_CHUNK_BYTES)
                if not data:
                    pending_text = decoder.decode(b"", True)
                    break
                bytes_read += len(data)
                if bytes_read > cfg.READ_BUDGET_BYTES:
                    budget_stop = True
                    pending_text = decoder.decode(data, True)
                    break
                pending_text = decoder.decode(data)
                if pending_text:
                    extractor.counters.replaced_chars += pending_text.count("\ufffd")
                parts = (pending + pending_text).split("\n")
                pending = parts.pop()
                for piece in parts:
                    line_no += 1
                    extractor.handle_line(line_no, piece)
                    extractor._since_cancel += 1
                    if extractor._since_cancel >= cfg.CANCEL_CHECK_LINES:
                        extractor._since_cancel = 0
                        if cancel is not None and cancel():
                            raise PausedText(_partial_result(
                                extractor, "Tạm dừng giữa tệp."))
            tail = decoder.decode(b"", True)
            if tail:
                extractor.counters.replaced_chars += tail.count("\ufffd")
                parts = (pending + tail).split("\n")
                pending = parts.pop()
                for piece in parts:
                    line_no += 1
                    extractor.handle_line(line_no, piece)
            if pending:
                line_no += 1
                extractor.handle_line(line_no, pending)
            extractor.finish()
    except PausedText:
        raise
    except (OSError, MemoryError) as error:
        extractor.errors.append(f"Đọc tệp: {type(error).__name__}: {error}"[:200])
        return _failed_result(extractor, features, cfg, error)
    except Exception as error:  # record-level failures must not kill the batch
        return _failed_result(extractor, features, cfg, error)
    extractor.bytes_read = bytes_read

    after = path.stat() if path.exists() else None
    unstable = (after is None
                or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns)

    # engineering probe for classification (bounded, from retained blocks)
    probe = "\n".join(b.text for b in extractor.blocks.blocks[:50])[:2000]
    features["engineering_probe"] = probe
    if extractor.category in ("UNKNOWN_TEXT", "MIXED_CONTENT"):
        recomputed = _classify_category(features)
        if recomputed not in ("UNKNOWN_TEXT", "MIXED_CONTENT"):
            extractor.category = recomputed

    extractor._progress("inspect", encoding=extractor.encoding,
                        category=extractor.category,
                        lines=extractor.counters.physical_lines)
    extractor._progress("done", mode=extractor.mode,
                        lines=extractor.counters.physical_lines,
                        chars=extractor.counters.decoded_chars)
    return _assemble(extractor, cfg, features, unstable, budget_stop)


def _failed_result(extractor: _TextExtractor, features: dict,
                   cfg: TextAdaptiveConfig, error: BaseException) -> TextResult:
    detail = f"Lỗi trích xuất: {type(error).__name__}: {str(error)[:280]}"
    if extractor.blocks.blocks or extractor.events.templates:
        blocks = [b for b in extractor.blocks.blocks if b.text.strip()]
        chunks = _full_chunks(blocks, cfg)
        if chunks:
            return TextResult(chunks=chunks, page_count=None,
                              detail=f"{detail} Đã giữ một phần nội dung.",
                              status="PARTIAL", complete=False,
                              mode=extractor.mode,
                              metadata={"errors": [detail][:20]},
                              processing=_processing(cfg), requires_review=True)
    return TextResult(chunks=[], page_count=None, detail=detail, status="FAILED",
                      complete=False, mode="NONE",
                      metadata={"errors": [detail][:20]},
                      processing=_processing(cfg), requires_review=True)


def fill_text_record(record: dict, path, *, config: TextAdaptiveConfig | None = None,
                     pause_file=None, progress=None) -> TextResult:
    """Adapter mirroring word_adaptive.fill_word_record: processes one text
    record and enriches the Silver record in place."""
    cancel = None
    if pause_file is not None:
        pause_path = Path(pause_file)
        cancel = lambda: pause_path.is_file()  # noqa: E731
    result = extract_text(path, config=config, progress=progress, cancel=cancel)
    metadata = record.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata["text_adaptive"] = result.metadata
    record["metadata"] = metadata
    record["requires_review"] = bool(result.requires_review) or bool(record.get("requires_review"))
    return result