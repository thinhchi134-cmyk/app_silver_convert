"""Lightweight adaptive Word (.docx/.docm/.doc) extraction and extractive
summarization for document search.

Deterministic, offline, structure-aware pipeline mirroring pdf_adaptive:

    inspect -> ordered structure extraction (paragraphs, tables, images/OCR,
    textboxes, headers/footers, notes, formulas) -> unified content blocks
            -> FULL/SEMANTIC policy -> scoring/dedup/chunking
            -> existing Silver JSONL record

python-docx + targeted Open XML (lxml) only; reuses the existing Tesseract/AERO
OCR stack for embedded images and the pdf_adaptive semantic utilities
(TF-IDF scoring, DOC_TYPES heuristics, selection). No VLM/LLM, no new OCR
engine, no Microsoft Word or mandatory LibreOffice requirement (legacy .doc
conversion uses LibreOffice only when it is already installed).
"""
from __future__ import annotations

from dataclasses import dataclass

VERSION = "word-adaptive-1.0"


@dataclass(frozen=True)
class WordAdaptiveConfig:
    """Centralized tuning values (spec §19; initial values, not validated
    production thresholds). Frozen and deterministic like pdf_adaptive's."""

    # Extraction policy (spec §12/§19)
    FULL_EXTRACT_MAX_PAGES: int = 10
    FULL_EXTRACT_MAX_CHARS: int = 30000
    FULL_EXTRACT_MAX_TABLE_ROWS: int = 100
    MAX_DETAIL_CHARS: int = 1500
    MAX_CHUNK_CHARS: int = 1000
    TARGET_CHUNKS_SMALL: int = 10
    TARGET_CHUNKS_MEDIUM: int = 30
    TARGET_CHUNKS_LARGE: int = 50
    TARGET_CHUNKS_VERY_LARGE: int = 80
    MAX_KEYWORDS: int = 50
    MAX_UNIQUE_EXAMPLES: int = 20
    ENABLE_IMAGE_OCR: bool = True
    ENABLE_DEDUPLICATION: bool = True
    ENABLE_LLM: bool = False  # never enabled by this module

    # Embedded image limits (spec §9/§21)
    MAX_IMAGE_PIXELS: int = 40_000_000
    MAX_IMAGE_BYTES: int = 32 * 1024 * 1024
    MIN_OCR_IMAGE_SIDE: int = 40        # smaller => reliably decorative
    MIN_OCR_IMAGE_AREA: int = 2_500
    MAX_OCR_IMAGES: int = 200           # unique OCR calls per document
    MAX_EMF_BYTES: int = 8 * 1024 * 1024  # same cap as core.ocr.emf_text

    # Structure limits (spec §8/§10/§21)
    MAX_TABLE_DEPTH: int = 3
    MAX_TABLES: int = 500
    MAX_TABLE_ROWS_SCAN: int = 5_000    # per-table streaming scan cap
    GLOBAL_MAX_BLOCKS: int = 60_000
    MAX_RECURSION_DEPTH: int = 6

    # Archive safety (spec §10/§22)
    MAX_ZIP_ENTRIES: int = 4_096
    MAX_PART_BYTES: int = 64 * 1024 * 1024
    MAX_TOTAL_PART_BYTES: int = 256 * 1024 * 1024

    def target_chunks(self, pages: int | None) -> int:
        """Soft semantic chunk budget (spec §19 table)."""
        if pages is None:
            return self.TARGET_CHUNKS_VERY_LARGE
        if pages <= 10:
            return self.TARGET_CHUNKS_SMALL
        if pages <= 50:
            return 20
        if pages <= 100:
            return self.TARGET_CHUNKS_MEDIUM
        if pages <= 300:
            return self.TARGET_CHUNKS_LARGE
        return self.TARGET_CHUNKS_VERY_LARGE

    def target_chunks_for_chars(self, chars: int) -> int:
        """Same ladder keyed by extracted size when page count is unknown."""
        if chars <= 30_000:
            return self.TARGET_CHUNKS_SMALL
        if chars <= 100_000:
            return self.TARGET_CHUNKS_MEDIUM
        if chars <= 300_000:
            return self.TARGET_CHUNKS_LARGE
        return self.TARGET_CHUNKS_VERY_LARGE


from .extract import (  # noqa: E402  (config must exist before submodule imports)
    ContentBlock,
    PausedWord,
    TableProfile,
    WordResult,
    extract_word,
    fill_word_record,
)

__all__ = [
    "VERSION",
    "WordAdaptiveConfig",
    "ContentBlock",
    "PausedWord",
    "TableProfile",
    "WordResult",
    "extract_word",
    "fill_word_record",
]