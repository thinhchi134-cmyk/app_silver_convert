"""Lightweight adaptive text & diagnostic extraction for document search.

Deterministic, offline, streaming extractor for the seven text-based
extensions (.txt .log .slog .tlog .err .wrn .lst), mirroring the
pdf_adaptive/word_adaptive design:

    inspect -> encoding detection -> advisory classification
            -> single-pass streaming FULL/PROFILE extraction
            -> event/diagnostic/table/KV profiling (bounded)
            -> sensitive-data redaction
            -> existing Silver JSONL record

Small files keep all readable content (FULL_EXTRACTION); large files produce
compact, representative, searchable profiles (PROFILE_EXTRACTION) without
exporting thousands of repetitive lines. No OCR, no LLM/embeddings, no
network, no script execution. All selection is deterministic.
"""
from dataclasses import dataclass

VERSION = "text-adaptive-1.0"


@dataclass(frozen=True)
class TextAdaptiveConfig:
    """Centralized tuning values (spec §17 plus the §14 resource limits).
    Frozen and deterministic; all values are starting points, not validated
    production thresholds. Semantic chunk targets are soft limits."""

    # Target extensions (spec §17; routing hints, not content truth)
    SUPPORTED_EXTENSIONS: frozenset = frozenset(
        {".txt", ".log", ".slog", ".tlog", ".err", ".wrn", ".lst"})

    # Extraction policy
    INSPECTION_SAMPLE_BYTES: int = 65536   # bounded inspection sample (§4)
    FULL_EXTRACT_MAX_CHARS: int = 30000    # FULL mode budget (§6)
    MAX_DETAIL_CHARS: int = 1500
    MAX_CHUNK_CHARS: int = 1000
    TARGET_SEMANTIC_CHUNKS: int = 20       # soft target for PROFILE mode
    MAX_REPRESENTATIVE_EXAMPLES: int = 20
    MAX_KEYWORDS: int = 50

    # Feature switches
    ENABLE_STREAMING: bool = True
    ENABLE_CONTENT_CLASSIFICATION: bool = True
    ENABLE_EVENT_PROFILING: bool = True
    ENABLE_TABLE_PROFILING: bool = True
    ENABLE_DEDUPLICATION: bool = True
    ENABLE_OCR: bool = False               # never enabled by this module
    ENABLE_LLM: bool = False               # never enabled by this module
    ENABLE_SCRIPT_EXECUTION: bool = False  # never enabled by this module
    # Configurable sensitive-data policy (spec §15): no approved
    # application-wide policy exists yet, so redaction is module-local,
    # on by default, field-name preserving. Not a completeness guarantee.
    ENABLE_REDACTION: bool = True

    # Resource limits (§14/§17) — bounded memory on arbitrarily large files
    READ_CHUNK_BYTES: int = 65536              # binary read granularity
    READ_BUDGET_BYTES: int = 512 * 1024 * 1024  # stop reading beyond this (§14)
    MAX_LINE_CHARS: int = 20000                # decoded line cap (§14)
    MAX_EVENT_CHARS: int = 20000               # multiline event buffer cap (§14)
    MAX_TEMPLATES: int = 5000                  # retained event templates (§14)
    MAX_IDENTIFIERS_PER_TEMPLATE: int = 20     # affected ids kept per template
    MAX_DISTINCT_CRITICAL: int = 300           # distinct FATAL/CRITICAL/ERROR msgs
    MAX_DISTINCT_WARNING: int = 100            # distinct WARNING msgs
    MAX_STATUS_LINES: int = 100                # explicit status/termination lines
    MAX_STACK_TRACES: int = 10                 # representative stack traces
    MAX_TABLES: int = 200                      # retained table profiles
    MAX_TABLE_ROWS_SCAN: int = 200000          # rows scanned per table
    MAX_TABLE_SAMPLES_PER_COLUMN: int = 2      # representative values per column
    MAX_KV_KEYS: int = 2000                    # distinct parameter names
    MAX_KV_VALUES_PER_KEY: int = 10            # distinct values per parameter
    MAX_SECTIONS: int = 200                    # retained section records
    MAX_CANDIDATE_BLOCKS: int = 20000          # retained candidate blocks (§14)
    MAX_PARAGRAPH_BLOCKS: int = 1500           # generic paragraphs retained
    CANCEL_CHECK_LINES: int = 256              # cancellation granularity
    BINARY_PRINTABLE_RATIO: float = 0.70       # below => binary, not text
    BINARY_CONTROL_RATIO: float = 0.08         # forbidden-control share of raw
                                              # bytes at/above => binary even
                                              # when replacement chars mask it
    DECODE_UNCERTAIN_RATIO: float = 0.05       # replacement-char ratio alarm

    def target_chunks(self) -> int:
        """Soft semantic chunk budget (spec §17: single soft target)."""
        return self.TARGET_SEMANTIC_CHUNKS


from .extract import (  # noqa: E402  (config must exist before submodule imports)
    ContentBlock,
    PausedText,
    TextResult,
    extract_text,
    fill_text_record,
)

__all__ = [
    "VERSION",
    "TextAdaptiveConfig",
    "ContentBlock",
    "PausedText",
    "TextResult",
    "extract_text",
    "fill_text_record",
]