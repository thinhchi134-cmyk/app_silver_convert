"""Stages 1-8 of the adaptive structured-data/code/markup pipeline.

File inspection (size cap, BOM/encoding detection, binary detection), format
detection (extension map + content sniffing), per-format structure extraction
(JSON/JSONL, XML, YAML, SQL, INI/TOML config, HTML with tables and embedded
script/style literals, CSS/SCSS/LESS, Python via AST, JS/TS, C/C++/C#/Java/
Go/Rust/PHP, shell/batch/PowerShell/VBScript/Lisp/Matlab/Tcl scripts, generic
text fallback), bounded schema/component profiling, credential redaction and
the FULL / SELECTIVE_COMPONENT_PROFILING / HIERARCHICAL_SEMANTIC policy
driver. Semantic compression lives in ``summarize.py``.

Deterministic and offline. Original files are never modified; no content is
ever executed; no external resources (network, DTD, XInclude, remote imports)
are loaded. Heavy third-party imports (PyYAML, lxml) are lazy so importing
this package stays cheap; missing dependencies degrade honestly to the text
fallback with a ``parse_error`` note.
"""
from __future__ import annotations

import ast
import bisect
import configparser
import hashlib
import json
import re
import tokenize
import tomllib
from collections import Counter
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path

from . import StructuredAdaptiveConfig

# Credential redaction vocabulary is shared with text_adaptive (field-name
# preserving, best-effort regex detection).
from ..text_adaptive.extract import (
    REDACTED,
    _detect_encoding,
    _printable_ratio,
    _redact,
)
from .summarize import (
    _dedup,
    _sections,
    assemble_semantic,
    detail_line,
    full_chunks,
    keywords_of,
    score_blocks,
)

FULL_EXTRACTION = "FULL_EXTRACTION"
SELECTIVE_COMPONENT_PROFILING = "SELECTIVE_COMPONENT_PROFILING"
HIERARCHICAL_SEMANTIC = "HIERARCHICAL_SEMANTIC"

# Block types (spec §8).
TEXT = "TEXT"
RECORD = "RECORD"
KEY = "KEY"
TABLE_ROW = "TABLE_ROW"
DEFINITION = "DEFINITION"
COMMENT = "COMMENT"
HEADER = "HEADER"
PROFILE = "PROFILE"

# ---------------------------------------------------------------------------
# Format vocabulary
# ---------------------------------------------------------------------------

STRUCTURED_EXTS = frozenset({
    ".json", ".jsonl", ".ndjson",
    ".xml", ".xsd", ".xsl", ".xslt", ".svg", ".plist",
    ".yaml", ".yml",
    ".sql",
    ".ini", ".cfg", ".conf", ".toml",
    ".html", ".htm", ".xhtml",
    ".css", ".scss", ".less",
    ".py", ".pyw",
    ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx",
    ".cs", ".java", ".go", ".rs", ".php",
    ".sh", ".bash", ".zsh",
    ".bat", ".cmd",
    ".ps1", ".psm1",
    ".vbs",
    ".lisp", ".lsp", ".scm", ".el",
    ".m", ".tcl",
})

FORMAT_LABELS = {
    "json": "JSON", "jsonl": "JSON Lines", "xml": "XML", "yaml": "YAML",
    "sql": "SQL", "ini": "tệp cấu hình INI/CFG", "toml": "TOML",
    "html": "HTML", "css": "CSS/SCSS/LESS", "python": "Python",
    "script": "mã nguồn/script", "text": "văn bản thuần",
}

_EXT_FORMAT = {
    ".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl",
    ".xml": "xml", ".xsd": "xml", ".xsl": "xml", ".xslt": "xml",
    ".svg": "xml", ".plist": "xml",
    ".yaml": "yaml", ".yml": "yaml",
    ".sql": "sql",
    ".ini": "ini", ".cfg": "ini", ".conf": "ini", ".toml": "toml",
    ".html": "html", ".htm": "html", ".xhtml": "html",
    ".css": "css", ".scss": "css", ".less": "css",
    ".py": "python", ".pyw": "python",
    ".js": "script", ".mjs": "script", ".cjs": "script", ".jsx": "script",
    ".ts": "script", ".tsx": "script",
    ".c": "script", ".h": "script", ".cpp": "script", ".hpp": "script",
    ".cc": "script", ".cxx": "script",
    ".cs": "script", ".java": "script", ".go": "script", ".rs": "script",
    ".php": "script",
    ".sh": "script", ".bash": "script", ".zsh": "script",
    ".bat": "script", ".cmd": "script",
    ".ps1": "script", ".psm1": "script",
    ".vbs": "script",
    ".lisp": "script", ".lsp": "script", ".scm": "script", ".el": "script",
    ".m": "script", ".tcl": "script",
}

_EXT_LANG = {
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".go": "go", ".rs": "rust", ".cs": "csharp", ".java": "java",
    ".php": "php",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".bat": "batch", ".cmd": "batch",
    ".ps1": "powershell", ".psm1": "powershell",
    ".vbs": "vbscript",
    ".lisp": "lisp", ".lsp": "lisp", ".scm": "lisp", ".el": "lisp",
    ".m": "matlab", ".tcl": "tcl",
}

_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
    "meta", "param", "source", "track", "wbr",
})

_TEXT_CAPTURE_TAGS = frozenset({
    "p", "li", "pre", "blockquote", "figcaption", "dt", "dd", "option",
    "legend", "caption",
})

_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


# ---------------------------------------------------------------------------
# Redaction (spec §12): PEM private keys, URL-embedded credentials and SQL
# ``IDENTIFIED BY`` literals on top of the shared text_adaptive patterns
# (credential-like assignments, bearer/basic tokens, AWS access keys).
# ---------------------------------------------------------------------------

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL)
_PEM_REPLACEMENT = "[REDACTED: PRIVATE KEY]"
_URL_CRED_RE = re.compile(
    r"(?i)\b((?:https?|ftp|postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?"
    r"|redis|rediss|amqp|amqps|smtp|imap|ldap)(?::?[a-z0-9+.\-]*)?://"
    r"[^\s/:@\"']+):([^\s@\"'`]+)@")
_SQL_CRED_RE = re.compile(r"(?i)\b(identified\s+by|password\s+is)\s+'[^']*'")


def _redact_text(text: str) -> tuple:
    """Redact credential-like values, preserving field names. Returns
    (text, hits). Best-effort: does not guarantee complete secret coverage."""
    hits = 0

    def _pem(_match):
        nonlocal hits
        hits += 1
        return _PEM_REPLACEMENT

    def _url(match):
        nonlocal hits
        hits += 1
        return f"{match.group(1)}:{REDACTED}@"

    def _sql(match):
        nonlocal hits
        hits += 1
        return f"{match.group(1)} '{REDACTED}'"

    new = _PEM_BLOCK_RE.sub(_pem, text)
    new = _URL_CRED_RE.sub(_url, new)
    new = _SQL_CRED_RE.sub(_sql, new)
    out_lines = []
    for line in new.split("\n"):
        redacted, line_hits = _redact(line)
        out_lines.append(redacted)
        hits += line_hits
    return "\n".join(out_lines), hits


# ---------------------------------------------------------------------------
# Core data model
# ---------------------------------------------------------------------------

@dataclass
class ContentBlock:
    """Unified internal representation (spec §8). ``source``/``confidence``
    are only set when the extractor actually reports them, never fabricated.
    Non-paginated formats: no page fields."""

    text: str
    block_type: str = TEXT
    key_path: tuple = ()
    source_location: str | None = None
    source: str = "structured"
    confidence: float | None = None
    role: str | None = None        # title/heading/definition/comment/profile/...
    order: int = 0
    score: float = 0.0
    section: tuple = ()            # semantic grouping path (mode C)
    line: int = 0
    component: int = -1            # index into extractor.components, -1 none


@dataclass
class _Component:
    """A profiled unit: JSON array, JSONL record set, HTML table, SQL
    statement batch, CSS rule set, script definition set."""

    kind: str
    label: str
    section: tuple = ()
    item_count: int = 0
    key_counter: Counter = field(default_factory=Counter)
    type_counter: Counter = field(default_factory=Counter)
    numeric: dict = field(default_factory=dict)   # name -> [n, min, max, sum]
    examples: list = field(default_factory=list)
    extra: list = field(default_factory=list)
    profiled: bool = False
    chars: int = 0
    # Aggregate document-root components (JSON $, TOML, YAML, INI) are never
    # profiling targets: they cover the whole document, so profiling one
    # would replace all content with the summary instead of trimming a part.
    root: bool = False
    # Set when full-coverage observation already ran (JSONL records, example-
    # mode arrays); walking rendered examples then must not re-observe and
    # double-count keys/numeric stats.
    observed: bool = False


_COUNT_PROFILED_KINDS = frozenset({"array", "records", "table", "statements",
                                   "rules", "definitions"})


@dataclass
class StructuredResult:
    chunks: list
    page_count: None               # non-paginated formats (spec §14)
    detail: str
    status: str
    complete: bool
    mode: str
    metadata: dict
    processing: dict
    requires_review: bool = False


class PausedStructured(Exception):
    """Cancellation/pause requested mid-file; carries the partial result."""

    def __init__(self, result: StructuredResult):
        super().__init__("paused")
        self.result = result


def _processing(cfg: StructuredAdaptiveConfig) -> dict:
    blob = json.dumps(asdict(cfg), sort_keys=True, default=str)
    return {"parser_name": "structured-adaptive",
            "parser_version": "structured-adaptive-1.0",
            "config_hash": hashlib.sha256(blob.encode("utf-8")).hexdigest()}


def _fmt_num(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _scalar_text(value, limit: int = 2000) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        rendered = json.dumps(value, ensure_ascii=False)
        if len(rendered) > limit:
            rendered = rendered[:limit] + '…"'
        return rendered
    return repr(value)[:200]


# ---------------------------------------------------------------------------
# Extractor state and per-format extraction
# ---------------------------------------------------------------------------

class _Extractor:
    def __init__(self, path: Path, cfg: StructuredAdaptiveConfig,
                 cancel=None, progress=None):
        self.path = Path(path)
        self.cfg = cfg
        self.cancel = cancel
        self.progress = progress
        self.blocks: list = []
        self.components: list = []
        self.stats = {
            "records": 0, "statements": 0, "elements": 0, "definitions": 0,
            "rules": 0, "tables": 0, "comments": 0, "keys": 0,
            "insert_rows": 0, "links": 0, "alts": 0, "yaml_docs": 0,
            "components_profiled": 0, "components_skipped": 0,
            "render_truncated": False, "read_truncated": False,
            "xml_truncated": False, "html_truncated": False,
            "yaml_truncated": False, "sql_truncated": False,
            "bad_lines": 0, "parse_error": None, "duplicate_keys": 0,
            "replacements": 0, "redactions": 0, "depth_limited": 0,
            "alias_reuse": 0, "duplicates": 0, "entity_defs_skipped": 0,
            "comments_skipped": 0,
        }
        self.doc_info = {"file_name": self.path.name, "title": None,
                         "format": None, "encoding": None, "bom": None,
                         "size_bytes": None, "sniffed": None}
        self.raw = b""
        self._order = 0
        self._cancel_ticks = 0

    # -- cancellation / progress ------------------------------------------

    def _progress(self, name: str, **fields):
        if self.progress:
            try:
                self.progress(event="part", name=name, **fields)
            except Exception:
                pass

    def check_cancel(self):
        self._cancel_ticks += 1
        if self.cancel and self._cancel_ticks % 256 == 0 and self.cancel():
            raise PausedStructured(self._partial())

    def _partial(self) -> StructuredResult:
        blocks = [b for b in self.blocks if b.text.strip()]
        fmt = self.doc_info.get("format") or "text"
        chunks = full_chunks(blocks, self.cfg, fmt)
        total = sum(len(b.text) for b in blocks)
        return StructuredResult(
            chunks=chunks, page_count=None,
            detail=f"Đã giữ {len(blocks)} khối, {total} ký tự.",
            status="PAUSED", complete=False, mode="INTERRUPTED",
            metadata=self._metadata(total, "INTERRUPTED"),
            processing=_processing(self.cfg), requires_review=True)

    # -- blocks / components ------------------------------------------------

    def add_block(self, block: ContentBlock, comp: "_Component | None" = None) -> bool:
        cfg = self.cfg
        if len(self.blocks) >= cfg.GLOBAL_MAX_BLOCKS:
            self.stats["render_truncated"] = True
            return False
        text, hits = _redact_text(block.text)
        if hits:
            self.stats["redactions"] += hits
        if len(text) > cfg.MAX_BLOCK_CHARS:
            marker = "…[cắt]"
            text = text[:cfg.MAX_BLOCK_CHARS - len(marker)] + marker
            self.stats["render_truncated"] = True
        block.text = text
        self._order += 1
        block.order = self._order
        if comp is not None:
            block.component = len(self.components) - 1
        self.blocks.append(block)
        if comp is not None:
            comp.chars += len(text)
        self.check_cancel()
        return True

    def add_component(self, kind: str, label: str, section, item_count: int = 0):
        comp = _Component(kind=kind, label=label, section=tuple(section or ()),
                          item_count=item_count)
        self.components.append(comp)
        return comp

    def _observe_value(self, comp: _Component, name: str, value, depth: int = 0):
        """Online schema/numeric observation (spec §10 schema inference).
        Bounded counters; safe for streaming huge files."""
        if depth > 8:
            return
        if value is None:
            if len(comp.type_counter) < 60:
                comp.type_counter["null"] += 1
            return
        if isinstance(value, bool):
            if len(comp.type_counter) < 60:
                comp.type_counter["bool"] += 1
            return
        if isinstance(value, (int, float)):
            if name and len(comp.numeric) < 60:
                number = float(value)
                entry = comp.numeric.setdefault(name, [0, None, None, 0.0])
                entry[0] += 1
                entry[3] += number
                entry[1] = number if entry[1] is None else min(entry[1], number)
                entry[2] = number if entry[2] is None else max(entry[2], number)
            return
        if isinstance(value, str):
            if len(comp.type_counter) < 60:
                comp.type_counter["str"] += 1
            return
        if isinstance(value, dict):
            if len(comp.type_counter) < 60:
                comp.type_counter["dict"] += 1
            for k, v in value.items():
                if len(comp.key_counter) < 300:
                    comp.key_counter[str(k)] += 1
                self._observe_value(comp, str(k), v, depth + 1)
            return
        if isinstance(value, list):
            if len(comp.type_counter) < 60:
                comp.type_counter["list"] += 1
            for item in value[:25]:
                if isinstance(item, dict):
                    for k, v in item.items():
                        if len(comp.key_counter) < 300:
                            comp.key_counter[str(k)] += 1
                        self._observe_value(comp, k, v, depth + 1)
                else:
                    self._observe_value(comp, name, item, depth + 1)
            return
        type_name = type(value).__name__
        if len(comp.type_counter) < 60:
            comp.type_counter[type_name] += 1

    def _profile_block(self, comp: _Component) -> ContentBlock:
        cfg = self.cfg
        lines = [f"PROFILE {comp.label} ({comp.kind}) — {comp.item_count} phần tử"]
        if comp.key_counter:
            top = ", ".join(f"{k}×{c}" for k, c in comp.key_counter.most_common(30))
            lines.append(f"Mục ({len(comp.key_counter)}): {top}")
        if comp.type_counter:
            lines.append("Kiểu: " + ", ".join(
                f"{t}×{c}" for t, c in comp.type_counter.most_common(15)))
        for name, entry in list(comp.numeric.items())[:15]:
            count, low, high, total = entry
            mean = total / count if count else 0.0
            lines.append(f"Số {name}: n={count} min={_fmt_num(low)} "
                         f"max={_fmt_num(high)} mean={_fmt_num(mean)}")
        for extra_line in comp.extra[:6]:
            lines.append(extra_line)
        if comp.examples:
            lines.append("Ví dụ: " + " | ".join(
                e if len(e) <= 400 else e[:400] + "…"
                for e in comp.examples[:cfg.MAX_UNIQUE_EXAMPLES]))
        return ContentBlock(text="\n".join(lines), block_type=PROFILE,
                            section=comp.section, role="profile")

    def apply_profiling(self):
        """Mode B: replace oversized components with compact profiles."""
        cfg = self.cfg
        for index, comp in enumerate(self.components):
            if comp.profiled or comp.root:
                continue
            count_oversized = (comp.kind in _COUNT_PROFILED_KINDS
                               and comp.item_count > cfg.RECORD_PROFILE_THRESHOLD)
            chars_oversized = comp.chars > cfg.MAX_COMPONENT_CHARS
            if not (count_oversized or chars_oversized):
                continue
            comp.profiled = True
            self.stats["components_profiled"] += 1
            if not comp.examples:
                # keep the already-rendered examples inside the profile so
                # nothing visible is lost when the component is compacted
                for block in self.blocks:
                    if block.component == index and block.text.strip():
                        comp.examples.append(block.text[:400])
                        if len(comp.examples) >= cfg.MAX_UNIQUE_EXAMPLES:
                            break
            profile = self._profile_block(comp)
            new_blocks = []
            inserted = False
            for block in self.blocks:
                if block.component == index:
                    if not inserted:
                        new_blocks.append(profile)
                        inserted = True
                    continue
                new_blocks.append(block)
            if not inserted:
                new_blocks.append(profile)
            self.blocks = new_blocks

    # -- metadata -------------------------------------------------------------

    def _metadata(self, total_chars: int, mode: str) -> dict:
        stats = self.stats
        info = self.doc_info
        meta = {
            "mode": mode,
            "file_name": info.get("file_name"),
            "title": info.get("title"),
            "format": info.get("format"),
            "encoding": info.get("encoding"),
            "bom": info.get("bom"),
            "size_bytes": info.get("size_bytes"),
            "sniffed": info.get("sniffed"),
            "total_chars": total_chars,
            "blocks": len(self.blocks),
            "counts": {k: stats[k] for k in ("records", "statements", "elements",
                                             "definitions", "rules", "tables",
                                             "comments", "keys", "insert_rows",
                                             "yaml_docs") if stats.get(k)},
            "components": [{"kind": c.kind, "label": c.label,
                            "items": c.item_count, "profiled": c.profiled}
                           for c in self.components[:20]],
            "components_profiled": stats["components_profiled"],
            "components_skipped": stats["components_skipped"],
            "render_truncated": stats["render_truncated"],
            "read_truncated": stats["read_truncated"],
            "bad_lines": stats["bad_lines"],
            "parse_error": stats["parse_error"],
            "duplicate_keys": stats["duplicate_keys"],
            "replacements": stats["replacements"],
            "redactions": stats["redactions"],
            "duplicates_removed": stats["duplicates"],
            "depth_limited": stats["depth_limited"],
            "alias_reuse": stats["alias_reuse"],
            "truncation_flags": {k: True for k in ("xml_truncated", "html_truncated",
                                                   "yaml_truncated", "sql_truncated")
                                 if stats.get(k)},
        }
        return {k: v for k, v in meta.items() if v is not None and v != {}}

    # -- generic text fallback -------------------------------------------------

    def _render_text(self, text: str, cfg, section=("văn bản",)):
        """Generic text fallback: lossless line-group blocks with line numbers."""
        lines = text.splitlines()
        for number, line in enumerate(lines, 1):
            if line.strip():
                self.doc_info["title"] = line.strip()[:120]
                self.add_block(ContentBlock(text=line.strip()[:120],
                                            block_type=HEADER, role="title",
                                            section=section, line=number,
                                            source_location=f"dòng {number}"))
                break
        buffer = []
        start_no = 0
        size = 0
        for number, line in enumerate(lines, 1):
            if not buffer:
                start_no = number
            buffer.append(line)
            size += len(line) + 1
            if size >= 1_500 or len(buffer) >= 40:
                body = "\n".join(buffer).strip()
                if body:
                    self.add_block(ContentBlock(
                        text=body, block_type=TEXT,
                        source_location=f"dòng {start_no}–{number}",
                        section=section, line=start_no))
                buffer = []
                size = 0
        tail = "\n".join(buffer).strip()
        if tail:
            self.add_block(ContentBlock(
                text=tail, block_type=TEXT,
                source_location=f"dòng {start_no}–{len(lines)}",
                section=section, line=start_no))

    # -- JSON-family walker (shared by JSON/JSONL/TOML/YAML) ------------------

    def _walk_json(self, value, path, comp, cfg, depth=0, line=None,
                   section=None, seen=None):
        loc = f"dòng {line}" if line else (
            "$." + ".".join(path) if path else "$")
        if section is None:
            section = path[:1] if path else ("$",)
        if depth > cfg.MAX_WALK_DEPTH:
            self.stats["depth_limited"] += 1
            self.add_block(ContentBlock(
                text=f"(bỏ qua: vượt độ sâu {cfg.MAX_WALK_DEPTH} tại {loc})",
                block_type=TEXT, key_path=path, source_location=loc,
                role="limit", section=section), comp)
            return
        if isinstance(value, (dict, list)):
            if seen is not None:
                if id(value) in seen:
                    self.stats["alias_reuse"] += 1
                    return
                seen.add(id(value))
            self.check_cancel()
        if isinstance(value, dict):
            for k, v in value.items():
                if not comp.observed and len(comp.key_counter) < 300:
                    comp.key_counter[str(k)] += 1
                self._walk_json(v, path + (str(k),), comp, cfg,
                                depth + 1, line, section, seen)
            return
        if isinstance(value, list):
            arr = self.add_component("array", loc, section, item_count=len(value))
            item_name = path[-1] if path else "item"
            if len(value) > cfg.RECORD_PROFILE_THRESHOLD:
                self.stats["components_skipped"] += 1
                arr.observed = True
                cap = min(len(value), 200_000)
                for index in range(cap):
                    if index % 4096 == 0:
                        self.check_cancel()
                    self._observe_value(arr, item_name, value[index])
                if len(value) > cap:
                    arr.extra.append(f"(schema quan sát {cap}/{len(value)} phần tử)")
                for index in range(min(len(value), cfg.MAX_UNIQUE_EXAMPLES)):
                    self._walk_json(value[index], path + (f"[{index}]",), arr, cfg,
                                    depth + 1, line, section, seen)
            else:
                for index, item in enumerate(value):
                    self._walk_json(item, path + (f"[{index}]",), arr, cfg,
                                    depth + 1, line, section, seen)
            return
        rendered = _scalar_text(value)
        label = ".".join(path) if path else "$"
        if not comp.observed:
            self._observe_value(comp, path[-1] if path else "value", value)
        self.add_block(ContentBlock(text=f"{label}: {rendered}", block_type=KEY,
                                    key_path=path, source_location=loc,
                                    section=section), comp)

    def _extract_json(self, text, cfg):
        counter = _PairCounter()
        try:
            data = json.loads(text, object_pairs_hook=counter.hook)
        except (ValueError, RecursionError):
            self.stats["parse_error"] = "JSON: không parse được"
            self._render_text(text, cfg)
            return
        self.stats["duplicate_keys"] = counter.duplicates
        if isinstance(data, dict):
            self.stats["keys"] = len(data)
        root = self.add_component("object", "$", ("$",),
                                  item_count=len(data) if isinstance(data, (dict, list)) else 1)
        root.root = True
        self._walk_json(data, (), root, cfg)

    def _extract_jsonl(self, text, cfg):
        lines = [ln for ln in text.splitlines() if ln.strip()]
        total = len(lines)
        self.stats["records"] = total
        comp = self.add_component("records", "JSONL", ("JSONL",), item_count=total)
        # every record is fully observed below; rendered walks must not
        # re-observe and double-count keys/numeric stats
        comp.observed = True
        example_mode = total > cfg.RECORD_PROFILE_THRESHOLD
        if example_mode:
            self.stats["components_skipped"] += 1
        seen_examples = set()
        observed = 0
        cap = 200_000
        for number, raw_line in enumerate(lines, 1):
            if number % 512 == 0:
                self.check_cancel()
            try:
                value = json.loads(raw_line)
            except ValueError:
                self.stats["bad_lines"] += 1
                self.add_block(ContentBlock(
                    text=f"dòng {number}: {raw_line.strip()}",
                    block_type=RECORD, role="bad_line",
                    source_location=f"dòng {number}", line=number))
                continue
            if observed < cap:
                self._observe_value(comp, "record", value)
            observed += 1
            if observed == cap + 1:
                comp.extra.append(f"(schema quan sát {cap}/{total} dòng)")
            if example_mode:
                if len(comp.examples) < cfg.MAX_UNIQUE_EXAMPLES:
                    rendered = json.dumps(value, ensure_ascii=False, default=str)
                    key = rendered[:200]
                    if key not in seen_examples:
                        seen_examples.add(key)
                        comp.examples.append(rendered[:400])
                continue
            if isinstance(value, dict):
                for k, v in value.items():
                    self._walk_json(v, (str(k),), comp, cfg, line=number,
                                    section=(str(k),))
            else:
                self.add_block(ContentBlock(
                    text=f"dòng {number}: {_scalar_text(value)}",
                    block_type=RECORD, source_location=f"dòng {number}",
                    line=number, section=("giá trị",)), comp)

    def _extract_toml(self, text, cfg):
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            self.stats["parse_error"] = "TOML: không parse được"
            self._render_text(text, cfg)
            return
        self.stats["keys"] = len(data)
        root = self.add_component("object", "TOML", ("$",), item_count=len(data))
        root.root = True
        self._walk_json(data, (), root, cfg)

    # -- XML ---------------------------------------------------------------

    def _extract_xml(self, raw, text, cfg):
        try:
            from lxml import etree
        except ImportError:
            self.stats["parse_error"] = "XML: thiếu lxml"
            self._render_text(text, cfg)
            return
        parser = etree.XMLParser(resolve_entities=False, no_network=True,
                                 load_dtd=False, huge_tree=False,
                                 dtd_validation=False, collect_ids=False,
                                 attribute_defaults=False)
        try:
            root = etree.fromstring(raw, parser)
        except Exception as exc:
            self.stats["parse_error"] = f"XML: {type(exc).__name__}"
            self._render_text(text, cfg)
            return
        if re.search(rb"<!ENTITY", raw[:65536]):
            self.stats["entity_defs_skipped"] = 1
        prefix_map = {}
        try:
            for prefix, uri in (root.nsmap or {}).items():
                if prefix:
                    prefix_map[uri] = prefix
        except Exception:
            pass
        root_name = _xml_name(root, prefix_map)
        self.stats["elements"] = 1
        self._xml_element(root, (), cfg, prefix_map, (root_name,), 0)

    def _xml_element(self, el, path, cfg, prefix_map, section, depth):
        if depth > cfg.MAX_WALK_DEPTH:
            self.stats["depth_limited"] += 1
            return
        if self.stats["elements"] >= cfg.MAX_XML_ELEMENTS:
            if not self.stats["xml_truncated"]:
                self.stats["xml_truncated"] = True
                self.add_block(ContentBlock(
                    text="(vượt giới hạn phần tử XML — dừng duyệt)",
                    block_type=TEXT, role="limit"))
            return
        tag = _xml_name(el, prefix_map)
        current = path + (tag,)
        loc = "/" + "/".join(current)
        self.check_cancel()
        for raw_name, value in el.attrib.items():
            name = _xml_attr_name(raw_name, prefix_map)
            v = " ".join(str(value).split())[:500]
            self.stats["keys"] += 1
            self.add_block(ContentBlock(
                text=f"{loc}@{name} = {v}", block_type=KEY,
                key_path=current + (name,), section=section,
                source_location=loc))
        text_content = (el.text or "").strip()
        if text_content:
            self.add_block(ContentBlock(
                text=f"{loc}: {' '.join(text_content.split())[:2000]}",
                block_type=TEXT, key_path=current, section=section,
                source_location=loc, line=el.sourceline or 0))
        self.stats["elements"] += 1
        for child in el:
            if not isinstance(child.tag, str):
                self.stats["comments_skipped"] += 1
                continue
            child_name = _xml_name(child, prefix_map)
            child_section = (child_name,) if depth == 0 else section
            self._xml_element(child, current, cfg, prefix_map, child_section,
                              depth + 1)
            tail = (child.tail or "").strip()
            if len(tail) > 2:
                self.add_block(ContentBlock(
                    text=" ".join(tail.split())[:2000], block_type=TEXT,
                    section=section, source_location=loc))

    # -- YAML ----------------------------------------------------------------

    def _extract_yaml(self, text, cfg):
        try:
            import yaml
        except ImportError:
            self.stats["parse_error"] = "YAML: thiếu PyYAML"
            self._render_text(text, cfg)
            return
        try:
            docs = list(yaml.safe_load_all(text))
        except Exception as exc:
            self.stats["parse_error"] = f"YAML: {type(exc).__name__}"
            self._render_text(text, cfg)
            return
        if len(docs) > cfg.MAX_YAML_DOCS:
            self.stats["yaml_truncated"] = True
            docs = docs[:cfg.MAX_YAML_DOCS]
        self.stats["yaml_docs"] = len(docs)
        comp = self.add_component("object", "YAML", ("$",), item_count=1)
        comp.root = True
        for doc in docs:
            self._walk_json(doc, (), comp, cfg, seen=set())

    # -- SQL -------------------------------------------------------------------

    def _extract_sql(self, text, cfg):
        statements, comments = _scan_sql(text)
        if len(statements) > cfg.MAX_SQL_STATEMENTS:
            self.stats["sql_truncated"] = True
            statements = statements[:cfg.MAX_SQL_STATEMENTS]
        comp = self.add_component("statements", "SQL", ("câu lệnh",),
                                  item_count=len(statements))
        self.stats["statements"] = len(statements)
        example_mode = len(statements) > cfg.RECORD_PROFILE_THRESHOLD
        if example_mode:
            self.stats["components_skipped"] += 1
        for number, statement in enumerate(statements, 1):
            if number % 256 == 0:
                self.check_cancel()
            flat = " ".join(statement.split())
            if not flat:
                continue
            kind, target = _sql_classify(flat)
            if kind == "INSERT":
                rows = _insert_rows(flat)
                if rows:
                    self.stats["insert_rows"] += rows
                    if len(comp.extra) < 20:
                        comp.extra.append(f"câu lệnh {number}: ~{rows} dòng dữ liệu")
            if example_mode and number > cfg.MAX_UNIQUE_EXAMPLES:
                if kind and len(comp.key_counter) < 300:
                    comp.key_counter[kind] += 1
                if target and len(comp.type_counter) < 300:
                    comp.type_counter[target[:60]] += 1
                continue
            block_text = f"câu lệnh {number} — {kind}"
            if target:
                block_text += f" {target}"
            block_text += f": {flat[:cfg.MAX_BLOCK_CHARS]}"
            self.add_block(ContentBlock(
                text=block_text, block_type=RECORD, section=(kind or "khác",),
                source_location=f"câu lệnh {number}"), comp)
        shown = 0
        if cfg.ENABLE_STATIC_ANALYSIS:
            for line_no, body in comments:
                if shown >= 500:
                    break
                if len(body) < 4:
                    continue
                self.add_block(ContentBlock(
                    text=body, block_type=COMMENT, role="comment",
                    section=("bình luận",), source_location=f"dòng {line_no}",
                    line=line_no))
                shown += 1
        self.stats["comments"] = shown
        if not statements and not comments:
            self._render_text(text, cfg)

    # -- INI / CFG / CONF --------------------------------------------------------

    def _extract_ini(self, text, cfg):
        parser = configparser.ConfigParser(interpolation=None, strict=False,
                                           delimiters=("=", ":"),
                                           comment_prefixes=("#", ";"))
        parser.optionxform = str
        try:
            parser.read_string(text)
        except configparser.Error:
            self.stats["parse_error"] = "INI: không parse được"
            self._render_text(text, cfg)
            return
        comp = self.add_component("object", "INI", (), item_count=1)
        comp.root = True
        for section in parser.sections():
            for key in parser.options(section):
                value = str(parser.get(section, key))
                if len(value) > 1000:
                    value = value[:1000] + "…"
                self.stats["keys"] += 1
                self.add_block(ContentBlock(
                    text=f"[{section}] {key} = {value}", block_type=KEY,
                    key_path=(section, key), section=(section,),
                    source_location=f"mục [{section}]"), comp)
        shown = 0
        for line in text.splitlines():
            if shown >= 500:
                break
            stripped = line.strip()
            if stripped[:1] in ("#", ";") and len(stripped) > 2:
                self.add_block(ContentBlock(
                    text=stripped, block_type=COMMENT, role="comment",
                    section=("bình luận",)))
                shown += 1
        self.stats["comments"] = shown
        if not self.blocks:
            self._render_text(text, cfg)

    # -- CSS / SCSS / LESS ---------------------------------------------------------

    def _extract_css(self, text, cfg):
        cleaned_chars = []
        comments = []
        line = 1
        i = 0
        n = len(text)
        while i < n:
            if text.startswith("/*", i):
                close = text.find("*/", i + 2)
                if close == -1:
                    segment = text[i:]
                    body = segment[2:].strip()
                    i = n
                else:
                    segment = text[i:close + 2]
                    body = segment[2:-2].strip()
                    i = close + 2
                if body:
                    comments.append((line, body))
                line += segment.count("\n")
                cleaned_chars.append(" ")
                continue
            cleaned_chars.append(text[i])
            if text[i] == "\n":
                line += 1
            i += 1
        cleaned = "".join(cleaned_chars)
        rules = []

        def parse(body, prefix, depth, out):
            pos = 0
            sel = []
            while pos < len(body):
                ch = body[pos]
                if ch == "{":
                    selector = " ".join("".join(sel).split())
                    sel = []
                    level = 1
                    j = pos + 1
                    while j < len(body) and level:
                        if body[j] == "{":
                            level += 1
                        elif body[j] == "}":
                            level -= 1
                        j += 1
                    inner = body[pos + 1:j - 1]
                    if selector.startswith("@") and depth < 6 and "{" in inner:
                        parse(inner, prefix + selector + " ", depth + 1, out)
                    else:
                        out.append((" ".join((prefix + " " + selector).split()),
                                    " ".join(inner.split())))
                    pos = j
                    continue
                if ch == ";":
                    stmt = " ".join("".join(sel).split())
                    sel = []
                    if stmt:
                        out.append((prefix.rstrip(), stmt))
                    pos += 1
                    continue
                sel.append(ch)
                pos += 1
            tail = " ".join("".join(sel).split())
            if tail:
                out.append((" ".join((prefix + " " + tail).split()), ""))

        parse(cleaned, "", 0, rules)
        comp = self.add_component("rules", "CSS", ("css",), item_count=len(rules))
        self.stats["rules"] = len(rules)
        for selector, decls in rules:
            for decl in decls.split(";"):
                prop = decl.split(":", 1)[0].strip()
                if prop and len(comp.key_counter) < 300:
                    comp.key_counter[prop] += 1
            if len(comp.examples) < cfg.MAX_UNIQUE_EXAMPLES:
                comp.examples.append((selector + " { " + decls + " }")[:160]
                                     if decls else selector[:160])
        start = len(self.blocks)
        for selector, decls in rules:
            if selector:
                block_text = (f"{selector} {{ {decls} }}" if decls
                              else selector)
            else:
                block_text = decls
            block_text = block_text.strip()
            section = ("css",)
            head = selector.split()
            if head and head[0].startswith("@"):
                section = (head[0],)
            self.add_block(ContentBlock(
                text=block_text[:cfg.MAX_BLOCK_CHARS], block_type=DEFINITION,
                role="definition", section=section, source_location="css"), comp)
        shown = 0
        if cfg.ENABLE_STATIC_ANALYSIS:
            for line_no, body in comments:
                if shown >= 500:
                    break
                if len(body) < 4:
                    continue
                self.add_block(ContentBlock(
                    text=body, block_type=COMMENT, role="comment",
                    section=("bình luận",), source_location=f"dòng {line_no}",
                    line=line_no))
                shown += 1
        self.stats["comments"] = shown
        if not rules and not comments and len(self.blocks) == start:
            self._render_text(text, cfg)

    # -- script languages (tokenizer-based) --------------------------------------

    def _extract_script(self, text, cfg, lang, ext):
        if ext == ".m" and lang == "matlab":
            head = text[:4000]
            if not (re.search(r"(?m)^\s*%", head)
                    and not re.search(r"#import|@interface|#include", head)):
                lang = "c"
                self.doc_info["sniffed"] = ".m → c (Objective-C)"
        conf = _LANGS.get(lang, _LANGS["c"])
        if ext in _CPP_EXTS and lang == "c":
            conf = _LANGS["cpp"]
        cleaned, comments = _scan_code(text, conf["line"], conf["block"],
                                       conf["quotes"], conf.get("multi_quotes", ()))
        if lang == "batch":
            starts = _line_starts(text)
            for match in re.finditer(r"(?mi)^[ \t]*rem\b.*$", text):
                comments.append((_line_at(starts, match.start()),
                                 match.group(0).strip()))
        defs = _find_defs(cleaned, conf["defs"], cfg.MAX_SCRIPT_DEFS)
        self.stats["definitions"] = len(defs)
        comp = self.add_component("definitions", lang, ("định nghĩa",),
                                  item_count=len(defs))
        start = len(self.blocks)
        for line_no, segment, name in defs:
            if name and len(comp.key_counter) < 300:
                comp.key_counter[name] += 1
            if len(comp.examples) < cfg.MAX_UNIQUE_EXAMPLES:
                comp.examples.append(segment[:160])
            self.add_block(ContentBlock(
                text=segment, block_type=DEFINITION, role="definition",
                section=("định nghĩa",), source_location=f"dòng {line_no}",
                line=line_no), comp)
        shown = 0
        if cfg.ENABLE_STATIC_ANALYSIS:
            for line_no, body in comments:
                if shown >= cfg.MAX_COMMENTS_PER_FILE:
                    break
                if len(body) < 4:
                    continue
                self.add_block(ContentBlock(
                    text=body, block_type=COMMENT, role="comment",
                    section=("bình luận",), source_location=f"dòng {line_no}",
                    line=line_no))
                shown += 1
        self.stats["comments"] = shown
        if not defs and not comments and len(self.blocks) == start:
            self._render_text(text, cfg)

    # -- Python (AST + tokenize) ----------------------------------------------------

    def _extract_python(self, text, cfg):
        tree = None
        if cfg.ENABLE_AST_PARSING:
            try:
                tree = ast.parse(text)
            except SyntaxError:
                self.stats["parse_error"] = "Python: SyntaxError"
            except (ValueError, RecursionError, MemoryError):
                tree = None
        if tree is not None:
            doc = ast.get_docstring(tree)
            if doc:
                first = doc.strip().splitlines()[0][:200]
                self.doc_info["title"] = first
                self.add_block(ContentBlock(text=first, block_type=HEADER,
                                            role="title", section=("tài liệu",)))
            comp = self.add_component("definitions", "python", ("định nghĩa",))
            self._walk_python(tree, text, cfg, comp, prefix=(), depth=0)
            comp.item_count = self.stats["definitions"]
            shown = 0
            if cfg.ENABLE_STATIC_ANALYSIS:
                try:
                    for tok in tokenize.generate_tokens(StringIO(text).readline):
                        if tok[0] == tokenize.COMMENT:
                            body = tok[1].lstrip("#").strip()
                            if len(body) >= 4 and shown < cfg.MAX_COMMENTS_PER_FILE:
                                self.add_block(ContentBlock(
                                    text=tok[1], block_type=COMMENT,
                                    role="comment", section=("bình luận",),
                                    source_location=f"dòng {tok[2][0]}",
                                    line=tok[2][0]))
                                shown += 1
                except (tokenize.TokenError, IndentationError, SyntaxError,
                        ValueError):
                    pass
            self.stats["comments"] = shown
            if not self.blocks:
                self._render_text(text, cfg)
            return
        # AST failed: regex fallback for definitions + comments.
        defs = _find_defs(text, [
            (r"(?m)^[ \t]*(?:async\s+)?def\s+(\w+)", 1),
            (r"(?m)^[ \t]*class\s+(\w+)", 1),
        ], cfg.MAX_SCRIPT_DEFS)
        self.stats["definitions"] = len(defs)
        comp = self.add_component("definitions", "python", ("định nghĩa",),
                                  item_count=len(defs))
        starts = _line_starts(text)
        for line_no, segment, name in defs:
            if name and len(comp.key_counter) < 300:
                comp.key_counter[name] += 1
            self.add_block(ContentBlock(
                text=segment, block_type=DEFINITION, role="definition",
                section=("định nghĩa",), source_location=f"dòng {line_no}",
                line=line_no), comp)
        shown = 0
        for match in re.finditer(r"(?m)^[ \t]*#[^\n]*$", text):
            body = match.group(0).lstrip("#").strip()
            if len(body) >= 4 and shown < cfg.MAX_COMMENTS_PER_FILE:
                shown += 1
                self.add_block(ContentBlock(
                    text=match.group(0).strip(), block_type=COMMENT,
                    role="comment", section=("bình luận",),
                    source_location=f"dòng {_line_at(starts, match.start())}"))
        self.stats["comments"] = shown
        if not defs and not self.blocks:
            self._render_text(text, cfg)

    def _walk_python(self, node, text, cfg, comp, prefix=(), depth=0):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)):
                if depth >= 10:
                    self.stats["depth_limited"] += 1
                    continue
                is_class = isinstance(child, ast.ClassDef)
                name = child.name
                section = prefix + (name,)
                segment = ast.get_source_segment(text, child) or ""
                first_line = ""
                for line in segment.splitlines():
                    if line.strip():
                        first_line = line.strip()[:300]
                        break
                if not first_line:
                    first_line = f"{'class' if is_class else 'def'} {name}"
                deco = ""
                if not is_class and child.decorator_list:
                    parts = []
                    for dec in child.decorator_list[:3]:
                        dec_seg = ast.get_source_segment(text, dec) or ""
                        if dec_seg:
                            parts.append("@" + dec_seg[:120])
                    deco = " ".join(parts) + " "
                doc = ast.get_docstring(child)
                block_text = deco + first_line
                if doc:
                    block_text += f" — {doc.strip().splitlines()[0][:200]}"
                self.stats["definitions"] += 1
                if len(comp.examples) < cfg.MAX_UNIQUE_EXAMPLES:
                    comp.examples.append(block_text[:160])
                self.add_block(ContentBlock(
                    text=block_text, block_type=DEFINITION, role="definition",
                    section=section[:2], source_location=f"dòng {child.lineno}",
                    line=child.lineno), comp)
                self._walk_python(child, text, cfg, comp, section, depth + 1)
            elif depth == 0 and isinstance(child, (ast.Import, ast.ImportFrom)):
                if self.stats["keys"] < 500:
                    segment = (ast.get_source_segment(text, child) or "")[:300]
                    if segment:
                        self.stats["keys"] += 1
                        self.add_block(ContentBlock(
                            text=segment, block_type=KEY, role="import",
                            section=("import",)))
            elif depth == 0 and isinstance(child, (ast.Assign, ast.AnnAssign)):
                if self.stats["keys"] < 500:
                    segment = (ast.get_source_segment(text, child) or "")[:300]
                    if segment:
                        self.stats["keys"] += 1
                        self.add_block(ContentBlock(
                            text=segment, block_type=KEY, section=("khai báo",)))


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _line_starts(text: str) -> list:
    return [0] + [m.end() for m in re.finditer(r"\n", text)]


def _line_at(starts: list, pos: int) -> int:
    return bisect.bisect_right(starts, pos)


class _PairCounter:
    """json object_pairs_hook that counts duplicate keys (last one wins)."""

    def __init__(self):
        self.duplicates = 0

    def hook(self, pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                self.duplicates += 1
            result[key] = value
        return result


def _scan_code(text, line_comments, block_pairs, quotes, multi_quotes=()):
    """String-aware comment stripper shared by the script languages. Returns
    (cleaned_code, comments): cleaned_code keeps every newline so line
    numbers stay aligned with the source; comments is [(line, text)].
    Unterminated single-line strings end at the newline."""
    out = []
    comments = []
    i = 0
    n = len(text)
    line = 1
    while i < n:
        ch = text[i]
        if ch == "\n":
            out.append(ch)
            line += 1
            i += 1
            continue
        consumed = False
        for open_token, close_token in block_pairs:
            if text.startswith(open_token, i):
                close = text.find(close_token, i + len(open_token))
                if close == -1:
                    segment = text[i:]
                    body = segment[len(open_token):].strip()
                    i = n
                else:
                    segment = text[i:close + len(close_token)]
                    body = segment[len(open_token):-len(close_token)].strip()
                    i = close + len(close_token)
                if body:
                    comments.append((line, body))
                line += segment.count("\n")
                out.append("    ")
                consumed = True
                break
        if consumed:
            continue
        consumed = False
        for token in line_comments:
            if text.startswith(token, i):
                end = text.find("\n", i)
                if end == -1:
                    end = n
                body = text[i + len(token):end].strip()
                if body:
                    comments.append((line, body))
                i = end
                consumed = True
                break
        if consumed:
            continue
        if ch in quotes:
            j = i + 1
            terminated = False
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == ch:
                    terminated = True
                    break
                if text[j] == "\n" and ch not in multi_quotes:
                    break
                j += 1
            if terminated:
                end = min(j + 1, n)
            elif j < n and text[j] == "\n":
                end = j
            else:
                end = n
            out.append(text[i:end])
            line += text[i:end].count("\n")
            i = end
            continue
        out.append(ch)
        i += 1
    return "".join(out), comments


def _find_defs(cleaned, patterns, cap):
    """Apply per-language definition patterns to cleaned code. Returns
    [(line, segment, name)] deduplicated by source line, capped."""
    starts = _line_starts(cleaned)
    found = {}
    for regex, name_group in patterns:
        try:
            compiled = re.compile(regex)
        except re.error:
            continue
        for match in compiled.finditer(cleaned):
            try:
                name = match.group(name_group) or ""
            except (IndexError, re.error):
                name = ""
            line = _line_at(starts, match.start())
            if line in found:
                continue
            begin = cleaned.rfind("\n", 0, match.start()) + 1
            end = cleaned.find("\n", match.end())
            if end == -1:
                end = len(cleaned)
            segment = cleaned[begin:end].strip()
            if len(segment) > 300:
                segment = segment[:300] + "…"
            found[line] = (line, segment, name)
            if len(found) >= cap:
                return list(found.values())
    return list(found.values())


# ---------------------------------------------------------------------------
# Language definition patterns
# ---------------------------------------------------------------------------

_C_DEFS = [
    (r"(?m)^[ \t]*(?:struct|union|enum)[ \t]+(\w+)", 1),
    (r"(?m)^[ \t]*#[ \t]*define[ \t]+(\w+)", 1),
    (r"(?m)^[A-Za-z_][\w\s\*&\(\)]*?\b(\w+)[ \t]*\([^;]*\)[^;{]*\{", 1),
]
_CPP_DEFS = _C_DEFS + [
    (r"(?m)^[ \t]*(?:class|namespace)[ \t]+(\w+)", 1),
    (r"(?m)^[ \t]*(?:template[ \t]*<[^>]*>[ \t]*)?(?:(?:virtual|static|inline|constexpr|explicit)[ \t]+)*[\w:<>,\s\*&]*?\b(\w+)[ \t]*\([^;]*\)[^;{]*\{", 1),
]
_CSHARP_DEFS = [
    (r"(?m)^[ \t]*(?:(?:public|private|protected|internal|static|virtual|override|abstract|sealed|partial|async|new|unsafe|extern)[ \t]+)*[\w<>\[\],.\s?]+?[ \t](\w+)[ \t]*\([^)]*\)[ \t]*\{", 1),
    (r"(?m)^[ \t]*(?:(?:public|private|internal|sealed|abstract|partial|static)[ \t])*(?:class|interface|struct|record|enum)[ \t]+(\w+)", 1),
]
_JAVA_DEFS = [
    (r"(?m)^[ \t]*(?:(?:public|private|protected|static|final|abstract|native|synchronized|strictfp|default)[ \t]+)*[\w<>\[\],.\s?]+?[ \t](\w+)[ \t]*\([^)]*\)[ \t]*(?:throws [\w.,\s]+)?\{", 1),
    (r"(?m)^[ \t]*(?:(?:public|private|protected|abstract|final|static)[ \t])*(?:class|interface|enum|record)[ \t]+(\w+)", 1),
]
_GO_DEFS = [
    (r"(?m)^[ \t]*func[ \t]+(?:\([^)]*\)[ \t]*)?(\w+)[ \t]*\(", 1),
    (r"(?m)^[ \t]*type[ \t]+(\w+)[ \t]+", 1),
]
_RUST_DEFS = [
    (r"(?m)^[ \t]*(?:pub[ \t]+)?(?:async[ \t]+)?(?:unsafe[ \t]+|extern[ \t]+)?fn[ \t]+(\w+)", 1),
    (r"(?m)^[ \t]*(?:pub[ \t]+)?(?:struct|enum|trait|mod|union)[ \t]+(\w+)", 1),
    (r"(?m)^[ \t]*impl(?:[ \t]*<[^>]*>)?[ \t]+([\w:]+)", 1),
]
_JS_DEFS = [
    (r"(?m)^[ \t]*(?:export[ \t]+)?(?:default[ \t]+)?(?:async[ \t]+)?function[ \t]*\*?[ \t]*(\w+)", 1),
    (r"(?m)^[ \t]*(?:export[ \t]+)?(?:default[ \t]+)?class[ \t]+(\w+)", 1),
    (r"(?m)^[ \t]*(?:export[ \t]+)?(?:const|let|var)[ \t]+(\w+)[ \t]*=[ \t]*(?:async[ \t]+)?(?:function\b|\(|async)", 1),
    (r"(?m)^[ \t]*(?:export[ \t]+)?(?:declare[ \t]+)?(?:interface|type)[ \t]+(\w+)", 1),
    (r"(?m)^[ \t]*(?:module|namespace)[ \t]+(\w+)", 1),
]
_PHP_DEFS = [
    (r"(?m)^[ \t]*(?:abstract[ \t]+|final[ \t]+)?(?:class|interface|trait)[ \t]+(\w+)", 1),
    (r"(?m)^[ \t]*(?:(?:public|private|protected|static|abstract|final)[ \t]+)*function[ \t]+(\w+)", 1),
]
_SHELL_DEFS = [
    (r"(?m)^[ \t]*(?:function[ \t]+)?([A-Za-z_][\w@:\-]*)[ \t]*\([ \t]*\)[ \t]*\{?", 1),
    (r"(?m)^[ \t]*function[ \t]+(\w+)[ \t]*\(", 1),
]
_BATCH_DEFS = [
    (r"(?m)^[ \t]*:[ \t]*(\w+)", 1),
    (r"(?m)^[ \t]*::[ \t]*(\w+)", 1),
]
_PS_DEFS = [
    (r"(?m)^[ \t]*function[ \t]+([\w\-:]+)", 1),
    (r"(?m)^[ \t]*(?:filter|configuration|task)[ \t]+([\w\-:]+)", 1),
]
_VBS_DEFS = [
    (r"(?m)^[ \t]*(?:Public[ \t]+|Private[ \t]+)?(?:Sub|Function|Property[ \t]+(?:Get|Let|Set)|Property|Enum|Class)[ \t]+(\w+)", 1),
]
_LISP_DEFS = [
    (r"\((defun|defvar|defparameter|defconstant|defmacro|defstruct|defmethod|define[^()\s]*)[ \t]+([^\s()]+)", 2),
]
_MATLAB_DEFS = [
    (r"(?m)^[ \t]*function[ \t]+(?:varargout|varargout)?[ \t]*(?:\[[^\]]*\][ \t]*=[ \t]*)?(\w+)", 1),
    (r"(?m)^[ \t]*function[ \t]+(?:\[[^\]]*\][ \t]*=[ \t]*)?([\w.]+)", 1),
]
_TCL_DEFS = [
    (r"(?m)^[ \t]*proc[ \t]+(\w+)", 1),
]

_LANGS = {
    "c": {"line": ["//"], "block": [("/*", "*/")], "quotes": {'"', "'"},
          "defs": _C_DEFS},
    "cpp": {"line": ["//"], "block": [("/*", "*/")], "quotes": {'"', "'"},
            "defs": _CPP_DEFS},
    "csharp": {"line": ["//"], "block": [("/*", "*/")], "quotes": {'"', "'"},
               "defs": _CSHARP_DEFS},
    "java": {"line": ["//"], "block": [("/*", "*/")], "quotes": {'"', "'"},
             "defs": _JAVA_DEFS},
    "go": {"line": ["//"], "block": [("/*", "*/")], "quotes": {'"', "'", "`"},
           "defs": _GO_DEFS},
    "rust": {"line": ["//"], "block": [("/*", "*/")], "quotes": {'"', "'"},
             "defs": _RUST_DEFS},
    "javascript": {"line": ["//"], "block": [("/*", "*/")],
                   "quotes": {'"', "'", "`"}, "multi_quotes": ("`",),
                   "defs": _JS_DEFS},
    "typescript": {"line": ["//"], "block": [("/*", "*/")],
                   "quotes": {'"', "'", "`"}, "multi_quotes": ("`",),
                   "defs": _JS_DEFS},
    "php": {"line": ["//", "#"], "block": [("/*", "*/")], "quotes": {'"', "'"},
            "defs": _PHP_DEFS},
    "shell": {"line": ["#"], "block": [], "quotes": {'"', "'"},
              "defs": _SHELL_DEFS},
    "batch": {"line": ["::"], "block": [], "quotes": {'"', "'"},
              "defs": _BATCH_DEFS},
    "powershell": {"line": ["#"], "block": [("<#", "#>")], "quotes": {'"', "'"},
                   "defs": _PS_DEFS},
    "vbscript": {"line": ["'"], "block": [], "quotes": {'"'},
                 "defs": _VBS_DEFS},
    "lisp": {"line": [";"], "block": [], "quotes": {'"'}, "defs": _LISP_DEFS},
    "matlab": {"line": ["%"], "block": [("%{", "%}")], "quotes": {'"', "'"},
               "defs": _MATLAB_DEFS},
    "tcl": {"line": ["#"], "block": [], "quotes": {'"'}, "defs": _TCL_DEFS},
}

# C++-definition extensions when the language defaults to plain C.
_CPP_EXTS = {".cpp", ".hpp", ".cc", ".cxx"}


# ---------------------------------------------------------------------------
# SQL scanning (quote/comment-aware statement splitting)
# ---------------------------------------------------------------------------

_SQL_TARGET_PATTERNS = [
    (re.compile(r"(?i)^INSERT\s+(?:IGNORE\s+)?INTO\s+([^\s(;]+)"), "INSERT"),
    (re.compile(r"(?i)^REPLACE\s+INTO\s+([^\s(;]+)"), "INSERT"),
    (re.compile(r"(?i)^UPDATE\s+([^\s(;]+)"), "UPDATE"),
    (re.compile(r"(?i)^DELETE\s+FROM\s+([^\s(;]+)"), "DELETE"),
    (re.compile(r"(?i)^MERGE\s+INTO\s+([^\s(;]+)"), "MERGE"),
    (re.compile(r"(?i)^TRUNCATE\s+(?:TABLE\s+)?([^\s(;]+)"), "TRUNCATE"),
    (re.compile(r"(?i)^ALTER\s+TABLE\s+([^\s(;]+)"), "ALTER"),
    (re.compile(r"(?i)^DROP\s+(?:TABLE|VIEW|INDEX|PROCEDURE|FUNCTION|TRIGGER|SCHEMA|DATABASE)(?:\s+IF\s+EXISTS)?\s+([^\s(;]+)"), "DROP"),
    (re.compile(r"(?i)^CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMPORARY|TEMP|UNIQUE|FOREIGN)?\s*(?:TABLE|VIEW|INDEX|PROCEDURE|FUNCTION|TRIGGER|SCHEMA|DATABASE|USER)(?:\s+IF\s+NOT\s+EXISTS)?\s*([^\s(;]*)"), "CREATE"),
    (re.compile(r"(?i)^GRANT\b"), "GRANT"),
    (re.compile(r"(?i)^REVOKE\b"), "REVOKE"),
    (re.compile(r"(?i)^SELECT\b"), "SELECT"),
    (re.compile(r"(?i)^WITH\b"), "WITH"),
    (re.compile(r"(?i)^BEGIN\b|^START\s+TRAN"), "BEGIN"),
    (re.compile(r"(?i)^COMMIT\b"), "COMMIT"),
    (re.compile(r"(?i)^ROLLBACK\b"), "ROLLBACK"),
    (re.compile(r"(?i)^SET\b"), "SET"),
    (re.compile(r"(?i)^USE\b"), "USE"),
]


def _scan_sql(text):
    """Quote/comment-aware SQL statement splitter. Returns (statements,
    comments): strings are kept inside statements, comments are removed."""
    statements = []
    comments = []
    current = []
    i = 0
    n = len(text)
    line = 1
    while i < n:
        ch = text[i]
        if text.startswith("--", i):
            end = text.find("\n", i)
            if end == -1:
                end = n
            body = text[i + 2:end].strip()
            if body:
                comments.append((line, body))
            i = end
            continue
        if text.startswith("/*", i):
            close = text.find("*/", i + 2)
            if close == -1:
                segment = text[i:]
                body = segment[2:].strip()
                i = n
            else:
                segment = text[i:close + 2]
                body = segment[2:-2].strip()
                i = close + 2
            if body:
                comments.append((line, body))
            line += segment.count("\n")
            current.append(" ")
            continue
        if ch in "'\"`[":
            close_ch = {"'": "'", '"': '"', "`": "`", "[": "]"}[ch]
            j = i + 1
            while j < n:
                if text[j] == "\\" and ch != "[":
                    j += 2
                    continue
                if text[j] == close_ch:
                    if close_ch in "'\"" and text.startswith(close_ch * 2, j):
                        j += 2
                        continue
                    break
                j += 1
            end = min(j + 1, n)
            segment = text[i:end]
            current.append(segment)
            line += segment.count("\n")
            i = end
            continue
        if ch == ";":
            statements.append("".join(current))
            current = []
            i += 1
            continue
        if ch == "\n":
            line += 1
            current.append(ch)
            i += 1
            continue
        current.append(ch)
        i += 1
    tail = "".join(current)
    if tail.strip():
        statements.append(tail)
    return statements, comments


def _sql_classify(flat):
    for pattern, kind in _SQL_TARGET_PATTERNS:
        match = pattern.match(flat)
        if match:
            target = ""
            if match.lastindex:
                target = (match.group(1) or "").strip("`\"[]'")
            return kind, target
    head = flat.split()
    return (head[0].upper()[:20] if head else "?"), ""


def _insert_rows(flat):
    if not re.search(r"(?i)\bVALUES\s*\(", flat):
        return 0
    return flat.count("),(") + 1


# ---------------------------------------------------------------------------
# XML name helpers
# ---------------------------------------------------------------------------

def _xml_qualified(name, prefix_map):
    if name.startswith("{"):
        uri, _, local = name[1:].partition("}")
        prefix = prefix_map.get(uri)
        return f"{prefix}:{local}" if prefix else local
    return name


def _xml_name(el, prefix_map):
    tag = el.tag
    if not isinstance(tag, str):
        return "#non-element"
    return _xml_qualified(tag, prefix_map)


def _xml_attr_name(name, prefix_map):
    return _xml_qualified(name, prefix_map)


# ---------------------------------------------------------------------------
# HTML capture (tolerant, structure-aware)
# ---------------------------------------------------------------------------

_BLOCK_FLUSH_TAGS = frozenset({
    "div", "section", "article", "aside", "header", "footer", "main", "nav",
    "ul", "ol", "body", "html", "head", "form", "fieldset", "figure",
})


class _HtmlCapture(HTMLParser):
    """Tolerant HTML structure capture: title, headings, loose text, list/
    paragraph text, tables (bounded rowspan/colspan grid expansion), links,
    image alts, comments, and embedded <script>/<style> literals routed to
    the JSON/JavaScript/CSS extractors."""

    def __init__(self, extractor, cfg):
        super().__init__(convert_charrefs=True)
        self.ex = extractor
        self.cfg = cfg
        self.pending = []
        self.capture = None            # {"kind": heading/text/title, "parts": []}
        self.table = None
        self.table_stack = []
        self.tables_done = 0
        self.script = None
        self.script_count = 0
        self.in_style = False
        self.style_parts = []
        self.nodes = 0
        self.links = 0
        self.alts = 0

    # -- helpers -----------------------------------------------------------

    def _flush_pending(self):
        text = " ".join("".join(self.pending).split())
        self.pending = []
        if len(text) >= 3:
            self.ex.add_block(ContentBlock(text=text, block_type=TEXT,
                                           section=("nội dung",)))

    def _flush_script(self):
        script = self.script
        self.script = None
        content = "".join(script["parts"]).strip()
        if not content:
            return
        idx = script["n"]
        if "json" in script["type"] or content[:1] in ("{", "["):
            try:
                value = json.loads(content)
            except ValueError:
                value = None
            if value is not None:
                comp = self.ex.add_component("object", f"script {idx} (JSON)",
                                             ("script", idx))
                self.ex._walk_json(value, (), comp, self.ex.cfg,
                                   section=("script", str(idx)))
                return
        self.ex._extract_script(content, self.ex.cfg, "javascript", ".js")

    def _flush_style(self):
        content = "".join(self.style_parts).strip()
        self.in_style = False
        self.style_parts = []
        if content:
            self.ex._extract_css(content, self.ex.cfg)

    def _flush_table(self, rows, number):
        if not rows:
            return
        cfg = self.cfg
        grid = {}
        max_row = -1
        max_col = -1
        for r, row in enumerate(rows):
            c = 0
            for cell_text, attrs in row:
                while (r, c) in grid:
                    c += 1
                try:
                    rowspan = max(1, min(int(attrs.get("rowspan") or 1), 50))
                except (TypeError, ValueError):
                    rowspan = 1
                try:
                    colspan = max(1, min(int(attrs.get("colspan") or 1), 30))
                except (TypeError, ValueError):
                    colspan = 1
                for dr in range(rowspan):
                    for dc in range(colspan):
                        grid[(r + dr, c + dc)] = cell_text
                max_row = max(max_row, r + rowspan - 1)
                max_col = max(max_col, c + colspan - 1)
                c += colspan
        section = ("bảng", number)
        comp = self.ex.add_component("table", f"bảng {number}", section,
                                     item_count=len(rows))
        self.ex.stats["tables"] += 1
        example_mode = len(rows) > cfg.RECORD_PROFILE_THRESHOLD
        if example_mode:
            self.ex.stats["components_skipped"] += 1
            comp.extra.append(f"{len(rows)} dòng × {max_col + 1} cột")
        render_limit = min(max_row + 1, cfg.MAX_TABLE_ROWS_SCAN)
        for r in range(render_limit):
            cells = [grid.get((r, c), "") for c in range(max_col + 1)]
            if not any(cells):
                continue
            for c, cell in enumerate(cells):
                cleaned = cell.strip().replace(",", "")
                try:
                    number_value = float(cleaned)
                except ValueError:
                    continue
                if len(comp.numeric) < 60:
                    entry = comp.numeric.setdefault(f"c{c}", [0, None, None, 0.0])
                    entry[0] += 1
                    entry[3] += number_value
                    entry[1] = (number_value if entry[1] is None
                                else min(entry[1], number_value))
                    entry[2] = (number_value if entry[2] is None
                                else max(entry[2], number_value))
            if example_mode and r >= cfg.MAX_UNIQUE_EXAMPLES:
                continue
            line_text = " | ".join(cells)
            self.ex.add_block(ContentBlock(
                text=line_text[:cfg.MAX_BLOCK_CHARS], block_type=TABLE_ROW,
                section=section, source_location=f"bảng {number}, dòng {r + 1}",
                line=r + 1), comp)
        if max_row + 1 > render_limit:
            self.ex.stats["html_truncated"] = True

    # -- HTMLParser hooks ----------------------------------------------------

    def handle_starttag(self, tag, attrs):
        self.nodes += 1
        if self.nodes > self.cfg.MAX_HTML_NODES:
            self.ex.stats["html_truncated"] = True
            return
        attrd = dict(attrs)
        if tag == "script":
            self.script_count += 1
            self.script = {"parts": [], "type": (attrd.get("type") or "").lower(),
                           "n": self.script_count}
            return
        if tag == "style":
            self.in_style = True
            self.style_parts = []
            return
        if self.script is not None or self.in_style:
            return
        if tag == "img":
            self.ex.stats["alts"] += 1
            alt = (attrd.get("alt") or "").strip()
            if alt and self.alts < 300:
                self.alts += 1
                self.ex.add_block(ContentBlock(
                    text=f"alt: {alt[:300]}", block_type=KEY, section=("ảnh",)))
            return
        if tag == "a":
            self.ex.stats["links"] += 1
            href = (attrd.get("href") or "").strip()
            if href and not href.startswith(("javascript:", "#")) and self.links < 300:
                self.links += 1
                self.ex.add_block(ContentBlock(
                    text=f"liên kết: {href[:300]}", block_type=KEY,
                    section=("liên kết",)))
            return
        if tag == "table":
            self._flush_pending()
            self.table_stack.append({"rows": [], "row": None, "cell": None,
                                     "attrs": None, "n": self.tables_done + 1})
            self.table = self.table_stack[-1]
            self.tables_done += 1
            return
        if self.table is not None:
            if tag == "tr":
                self.table["row"] = []
            elif tag in ("td", "th"):
                self.table["cell"] = []
                self.table["attrs"] = {"rowspan": attrd.get("rowspan"),
                                       "colspan": attrd.get("colspan")}
            return
        if tag in _VOID_TAGS:
            if tag == "br":
                self.pending.append("\n")
            return
        if tag in _HEADING_TAGS:
            self._flush_pending()
            self.capture = {"kind": "heading", "parts": []}
            return
        if tag in _TEXT_CAPTURE_TAGS or tag == "title":
            self._flush_pending()
            self.capture = {"kind": "title" if tag == "title" else "text",
                            "parts": []}
            return

    def handle_endtag(self, tag):
        if tag == "script" and self.script is not None:
            self._flush_script()
            return
        if tag == "style" and self.in_style:
            self._flush_style()
            return
        if self.script is not None or self.in_style:
            return
        if self.table is not None:
            if tag in ("td", "th") and self.table["cell"] is not None:
                cell_text = " ".join("".join(self.table["cell"]).split())
                if self.table["row"] is None:
                    self.table["row"] = []
                self.table["row"].append((cell_text, self.table["attrs"] or {}))
                self.table["cell"] = None
                self.table["attrs"] = None
                return
            if tag == "tr":
                if self.table["row"]:
                    self.table["rows"].append(self.table["row"])
                self.table["row"] = None
                return
            if tag == "table":
                rows = self.table["rows"]
                number = self.table["n"]
                self.table_stack.pop()
                self.table = self.table_stack[-1] if self.table_stack else None
                self._flush_table(rows, number)
                return
        if self.capture is not None:
            kind = self.capture["kind"]
            text = " ".join("".join(self.capture["parts"]).split())
            self.capture = None
            if not text:
                return
            if kind == "title":
                self.ex.doc_info["title"] = text[:200]
                self.ex.add_block(ContentBlock(
                    text=text, block_type=HEADER, role="title",
                    section=("tiêu đề",)))
            elif kind == "heading":
                self.ex.add_block(ContentBlock(
                    text=text[:500], block_type=HEADER, role="heading",
                    section=("nội dung",)))
            else:
                self.ex.add_block(ContentBlock(
                    text=text, block_type=TEXT, section=("nội dung",)))
            return
        if tag in _BLOCK_FLUSH_TAGS:
            self._flush_pending()

    def handle_data(self, data):
        if self.nodes > self.cfg.MAX_HTML_NODES:
            return
        if self.script is not None:
            self.script["parts"].append(data)
            return
        if self.in_style:
            self.style_parts.append(data)
            return
        if self.table is not None and self.table["cell"] is not None:
            self.table["cell"].append(data)
            return
        if self.capture is not None:
            self.capture["parts"].append(data)
            return
        if data.strip():
            self.pending.append(data)

    def handle_comment(self, data):
        body = data.strip()
        if 0 < len(body) <= 500:
            self.ex.add_block(ContentBlock(
                text=body, block_type=COMMENT, role="comment",
                section=("bình luận",)))

    def close(self):
        super().close()
        self._flush_pending()
        if self.script is not None:
            self._flush_script()
        if self.in_style:
            self._flush_style()
        if self.table is not None:
            rows = self.table["rows"]
            if self.table["row"]:
                rows.append(self.table["row"])
            self._flush_table(rows, self.table["n"])
            self.table = None
            self.table_stack = []


def _extract_html(ex, text, cfg):
    if "<" not in text:
        ex._render_text(text, cfg)
        return
    parser = _HtmlCapture(ex, cfg)
    try:
        parser.feed(text)
    except Exception:
        ex.stats["parse_error"] = "HTML: lỗi parse"
    try:
        parser.close()
    except Exception:
        pass
    if not ex.blocks:
        ex._render_text(text, cfg)


# ---------------------------------------------------------------------------
# Policy driver and public entry points
# ---------------------------------------------------------------------------

def extract_structured(path, ocr=None, *, config: StructuredAdaptiveConfig | None = None,
                       progress=None, cancel=None) -> StructuredResult:
    """Extract one structured/code/markup/config file. Raises only for
    unreadable files (batch-level errors are the caller's responsibility,
    matching registry.extract). ``ocr`` is accepted for signature symmetry
    with the other adaptive extractors and unused: these formats carry no
    raster images."""
    cfg = config or StructuredAdaptiveConfig()
    path = Path(path)
    suffix = path.suffix.casefold()
    if suffix not in STRUCTURED_EXTS:
        return StructuredResult(chunks=[], page_count=None,
                                detail=f"Đuôi định dạng chưa hỗ trợ: {suffix or '(không đuôi)'}",
                                status="UNSUPPORTED", complete=False, mode="NONE",
                                metadata={"file_name": path.name},
                                processing=_processing(cfg), requires_review=True)
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            raw = stream.read(cfg.MAX_FILE_BYTES)
    except OSError as error:
        return StructuredResult(chunks=[], page_count=None,
                                detail=f"Không đọc được tệp: {type(error).__name__}: {error}",
                                status="FAILED", complete=False, mode="NONE",
                                metadata={"file_name": path.name},
                                processing=_processing(cfg), requires_review=True)

    ex = _Extractor(path, cfg, cancel=cancel, progress=progress)
    ex.raw = raw
    ex.doc_info["size_bytes"] = size
    if size > cfg.MAX_FILE_BYTES:
        ex.stats["read_truncated"] = True

    try:
        encoding, features = _detect_encoding(raw[:65536])
    except Exception:
        encoding, features = None, {"bom": None}
    if encoding is None:
        text = raw.decode("utf-8", errors="replace")
    else:
        text = raw.decode(encoding, errors="replace")
        ex.doc_info["encoding"] = encoding
    ex.doc_info["bom"] = (features or {}).get("bom")
    ex.stats["replacements"] = text.count("\ufffd")
    if text.startswith("\ufeff"):
        text = text[1:]

    if not text.strip():
        return StructuredResult(chunks=[], page_count=None,
                                detail="Tệp rỗng hoặc chỉ có khoảng trắng.",
                                status="SUCCESS", complete=True, mode="NONE",
                                metadata=ex._metadata(0, "NONE"),
                                processing=_processing(cfg), requires_review=False)

    if _printable_ratio(text[:20000]) < 0.75:
        return StructuredResult(chunks=[], page_count=None,
                                detail="Tệp không phải văn bản (tỷ lệ ký tự in được "
                                       "thấp) — có thể là nhị phân hoặc giải mã sai bảng mã.",
                                status="FAILED", complete=False, mode="NONE",
                                metadata=ex._metadata(0, "NONE"),
                                processing=_processing(cfg), requires_review=True)

    # Format detection with content sniffing (mislabeled extensions).
    fmt = _EXT_FORMAT.get(suffix, "text")
    head = text.lstrip()[:512]
    sniffed = None
    if fmt in ("json", "jsonl") and head.startswith("<"):
        sniffed = f"{fmt}→xml"
        fmt = "xml"
    elif fmt == "xml" and head[:1] in ("{", "["):
        sniffed = "xml→json"
        fmt = "json"
    elif fmt == "css" and head.startswith("<"):
        sniffed = "css→html"
        fmt = "html"
    elif fmt == "html" and "<" not in text:
        sniffed = "html→text"
        fmt = "text"
    elif fmt == "sql" and not re.search(r"[A-Za-z]", text[:5000]):
        sniffed = "sql→text"
        fmt = "text"
    ex.doc_info["format"] = fmt
    ex.doc_info["sniffed"] = sniffed
    ex._progress("format", format=fmt)

    try:
        if fmt == "json":
            ex._extract_json(text, cfg)
        elif fmt == "jsonl":
            ex._extract_jsonl(text, cfg)
        elif fmt == "xml":
            ex._extract_xml(raw, text, cfg)
        elif fmt == "yaml":
            ex._extract_yaml(text, cfg)
        elif fmt == "sql":
            ex._extract_sql(text, cfg)
        elif fmt == "ini":
            ex._extract_ini(text, cfg)
        elif fmt == "toml":
            ex._extract_toml(text, cfg)
        elif fmt == "html":
            _extract_html(ex, text, cfg)
        elif fmt == "css":
            ex._extract_css(text, cfg)
        elif fmt == "python":
            ex._extract_python(text, cfg)
        elif fmt == "script":
            ex._extract_script(text, cfg, _EXT_LANG.get(suffix, "c"), suffix)
        else:
            ex._render_text(text, cfg)
    except PausedStructured:
        raise
    except Exception as error:  # document-level failures must not kill the batch
        return StructuredResult(
            chunks=[], page_count=None,
            detail=f"Lỗi không mong đợi: {type(error).__name__}: {str(error)[:280]}",
            status="FAILED", complete=False, mode="NONE",
            metadata=ex._metadata(0, "NONE"),
            processing=_processing(cfg), requires_review=True)

    blocks = [b for b in ex.blocks if b.text.strip()]
    kept, dup_stats = _dedup(blocks)
    ex.stats["duplicates"] = dup_stats.get("duplicate", 0)
    total = sum(len(b.text) for b in kept)
    omitted = []

    # FULL / SELECTIVE_COMPONENT_PROFILING / HIERARCHICAL_SEMANTIC (spec §10).
    if (not ex.stats["components_skipped"] and not ex.stats["render_truncated"]
            and total <= cfg.FULL_EXTRACT_MAX_CHARS):
        mode = FULL_EXTRACTION
        complete = True
        chunks = full_chunks(kept, cfg, fmt)
    else:
        if cfg.ENABLE_COMPONENT_PROFILING:
            ex.apply_profiling()
            kept = [b for b in ex.blocks if b.text.strip()]
            total = sum(len(b.text) for b in kept)
        if ex.stats["components_profiled"] and total <= cfg.FULL_EXTRACT_MAX_CHARS:
            mode = SELECTIVE_COMPONENT_PROFILING
            complete = False
            chunks = full_chunks(kept, cfg, fmt)
        else:
            mode = HIERARCHICAL_SEMANTIC
            complete = False
            sections = _sections(kept)
            score_blocks(kept, sections)
            chunks, omitted = assemble_semantic(sections, kept, cfg, fmt, total)

    # Honest completeness flags (spec §14): anything that omitted, replaced
    # or failed to decode content forces content_complete=false.
    if (ex.stats["redactions"] or ex.stats["bad_lines"] or ex.stats["parse_error"]
            or ex.stats["read_truncated"] or ex.stats["replacements"]
            or ex.stats["render_truncated"] or ex.stats["depth_limited"]
            or ex.stats["xml_truncated"] or ex.stats["html_truncated"]
            or ex.stats["yaml_truncated"] or ex.stats["sql_truncated"]
            or ex.stats["entity_defs_skipped"] or ex.stats["duplicate_keys"]):
        complete = False

    status = "SUCCESS"
    if ex.stats["parse_error"] or ex.stats["read_truncated"] or ex.stats["bad_lines"]:
        status = "PARTIAL"

    fmt_label = FORMAT_LABELS.get(fmt, fmt)
    detail = detail_line(ex.doc_info, cfg, mode, ex.stats, total, omitted,
                         fmt_label, chunks)
    metadata = ex._metadata(total, mode)
    metadata["keywords"] = keywords_of(kept, cfg)
    requires_review = (not complete or mode == HIERARCHICAL_SEMANTIC
                       or status != "SUCCESS")
    ex._progress("done", blocks=len(kept), mode=mode)
    return StructuredResult(chunks=chunks, page_count=None, detail=detail,
                            status=status, complete=complete, mode=mode,
                            metadata=metadata, processing=_processing(cfg),
                            requires_review=requires_review)


def fill_structured_record(record: dict, path, ocr=None, *,
                           config: StructuredAdaptiveConfig | None = None,
                           pause_file=None, progress=None) -> StructuredResult:
    """Adapter mirroring pptx_adaptive.fill_ppt_record: processes one
    structured/code record and enriches the Silver record in place."""
    cancel = None
    if pause_file is not None:
        pause_path = Path(pause_file)
        cancel = lambda: pause_path.is_file()  # noqa: E731
    result = extract_structured(path, ocr, config=config, progress=progress,
                                cancel=cancel)
    metadata = record.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata["structured_adaptive"] = result.metadata
    record["metadata"] = metadata
    record["requires_review"] = bool(result.requires_review) or bool(record.get("requires_review"))
    return result