"""Lightweight adaptive extraction and extractive summarization for
structured data, source code, markup and configuration files.

Deterministic, offline, structure-aware pipeline mirroring pptx_adaptive:

    inspect -> format detection (extension + content sniffing) -> per-format
    structure extraction (JSON/JSONL, XML, YAML, SQL, INI/TOML config, HTML,
    CSS/SCSS/LESS, Python AST, JS/TS, C/C++/C#/Java/Go/Rust/PHP, shell/batch/
    PowerShell/VBScript/Lisp/Matlab/Tcl scripts, generic text fallback)
    -> unified content blocks -> credential redaction -> FULL /
    SELECTIVE_COMPONENT_PROFILING / HIERARCHICAL_SEMANTIC policy
    -> scoring/dedup/chunking -> existing Silver JSONL record

Standard library plus already-installed dependencies only (PyYAML, lxml);
sqlglot/ijson/tree-sitter are NOT required — SQL, CSS and the script
languages use bounded custom tokenizers. No code or SQL is ever executed,
no external resources are loaded (no network, DTD, XInclude or remote
imports), no LLM/embeddings. Credential-like values (passwords, API keys,
tokens, bearer/basic auth, AWS keys, connection strings, PEM private keys,
SQL ``IDENTIFIED BY`` literals) are redacted before retention with field
names preserved; regex-based detection is best-effort and does not guarantee
complete secret coverage.

Non-paginated formats: ``page_count`` is always None. File size and record
counts are signals, never automatic removal reasons — the FULL/SEMANTIC
policy keys on extracted character volume plus component profiling
thresholds (arrays/records/tables/statements with more than
RECORD_PROFILE_THRESHOLD items are profiled, never silently dropped).
"""
from __future__ import annotations

from dataclasses import dataclass

VERSION = "structured-adaptive-1.0"


@dataclass(frozen=True)
class StructuredAdaptiveConfig:
    """Centralized tuning values (spec §10; initial values, not validated
    production thresholds). Frozen and deterministic like pptx_adaptive's."""

    # Extraction policy (spec §10 — exact values)
    FULL_EXTRACT_MAX_CHARS: int = 30_000
    RECORD_PROFILE_THRESHOLD: int = 100     # items > threshold => profile
    MAX_DETAIL_CHARS: int = 1_500
    MAX_CHUNK_CHARS: int = 1_000
    TARGET_SEMANTIC_CHUNKS: int = 30
    MAX_UNIQUE_EXAMPLES: int = 20
    MAX_KEYWORDS: int = 50
    ENABLE_STREAMING: bool = True
    ENABLE_SCHEMA_INFERENCE: bool = True
    ENABLE_STATIC_ANALYSIS: bool = True
    ENABLE_AST_PARSING: bool = True
    ENABLE_COMPONENT_PROFILING: bool = True
    ENABLE_CODE_EXECUTION: bool = False    # never enabled by this module
    ENABLE_SQL_EXECUTION: bool = False     # never enabled by this module
    ENABLE_EXTERNAL_RESOURCE_LOADING: bool = False  # never (no network/DTD/XInclude)
    ENABLE_LLM: bool = False               # never enabled by this module

    # Semantic chunk ladder (medium step is TARGET_SEMANTIC_CHUNKS)
    TARGET_CHUNKS_SMALL: int = 10
    TARGET_CHUNKS_LARGE: int = 50
    TARGET_CHUNKS_VERY_LARGE: int = 80

    # Structural limits (bounded resources; spec §12/§16)
    MAX_FILE_BYTES: int = 64 * 1024 * 1024
    MAX_BLOCK_CHARS: int = 4_000
    MAX_COMPONENT_CHARS: int = 6_000
    GLOBAL_MAX_BLOCKS: int = 20_000
    MAX_RENDERED_CHARS: int = 8_000_000
    MAX_WALK_DEPTH: int = 64
    MAX_XML_ELEMENTS: int = 20_000
    MAX_YAML_DOCS: int = 100
    MAX_SQL_STATEMENTS: int = 20_000
    MAX_TABLE_ROWS_SCAN: int = 5_000
    MAX_HTML_NODES: int = 30_000
    MAX_SCRIPT_DEFS: int = 500
    MAX_COMMENTS_PER_FILE: int = 2_000

    # Safety valves ENABLE_CODE_EXECUTION / ENABLE_SQL_EXECUTION /
    # ENABLE_EXTERNAL_RESOURCE_LOADING / ENABLE_LLM must never be enabled
    # (spec §12); __post_init__ enforces them.

    def __post_init__(self):
        # Spec §12 is absolute: never execute content, never load externals.
        object.__setattr__(self, "ENABLE_CODE_EXECUTION", False)
        object.__setattr__(self, "ENABLE_SQL_EXECUTION", False)
        object.__setattr__(self, "ENABLE_EXTERNAL_RESOURCE_LOADING", False)
        object.__setattr__(self, "ENABLE_LLM", False)

    def target_chunks_for_chars(self, chars: int) -> int:
        """Soft semantic chunk budget ladder (medium step per spec §10)."""
        if chars <= 30_000:
            return self.TARGET_CHUNKS_SMALL
        if chars <= 100_000:
            return self.TARGET_SEMANTIC_CHUNKS
        if chars <= 300_000:
            return self.TARGET_CHUNKS_LARGE
        return self.TARGET_CHUNKS_VERY_LARGE


from .extract import (  # noqa: E402  (config must exist before submodule imports)
    STRUCTURED_EXTS,
    ContentBlock,
    PausedStructured,
    StructuredResult,
    extract_structured,
    fill_structured_record,
)

__all__ = [
    "VERSION",
    "StructuredAdaptiveConfig",
    "STRUCTURED_EXTS",
    "ContentBlock",
    "PausedStructured",
    "StructuredResult",
    "extract_structured",
    "fill_structured_record",
]