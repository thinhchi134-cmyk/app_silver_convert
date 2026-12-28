"""Lightweight adaptive PDF extraction and extractive summarization.

Deterministic, offline, structure-aware pipeline for document search:

    inspect -> per-page routing -> unified text blocks
            -> FULL/SEMANTIC policy -> scoring/dedup/chunking
            -> existing Silver JSONL record

No VLM/LLM, no new OCR engine: reuses PyMuPDF plus the existing Tesseract/AERO
OCR stack (core.ocr / core.aero.compat) and the legacy PDF reader helpers.
"""
from __future__ import annotations

from dataclasses import dataclass

VERSION = "pdf-adaptive-1.0"


@dataclass(frozen=True)
class AdaptiveConfig:
    """Centralized tuning values (initial values, not production-calibrated).

    Follows the pdf_semantic.config idiom: frozen dataclass, deterministic.
    """

    # Extraction policy (spec §14)
    FULL_EXTRACT_MAX_PAGES: int = 10
    FULL_EXTRACT_MAX_CHARS: int = 30000
    MAX_DETAIL_CHARS: int = 1500
    MAX_CHUNK_CHARS: int = 1000
    TARGET_CHUNKS_SMALL: int = 10
    TARGET_CHUNKS_MEDIUM: int = 30
    TARGET_CHUNKS_LARGE: int = 50
    TARGET_CHUNKS_VERY_LARGE: int = 80
    MAX_KEYWORDS: int = 50
    ENABLE_PAGE_ROUTING: bool = True
    ENABLE_REGION_OCR: bool = True
    ENABLE_DEDUPLICATION: bool = True
    ENABLE_LLM: bool = False  # never enabled by this module

    # Page routing / extraction internals
    NATIVE_MIN_CHARS: int = 40          # aligns with fill_silver._pdf_all_native_text
    DAMAGED_RATIO: float = 0.02         # replacement/control char ratio marking a bad layer
    SCAN_IMAGE_COVERAGE: float = 0.55   # full-page raster coverage => IMAGE_SCAN/OCR_LAYER
    MIXED_IMAGE_COVERAGE: float = 0.02  # visible raster on a text page => MIXED_CONTENT
    VECTOR_MIN_DRAWINGS: int = 30       # path-heavy page => VECTOR_DRAWING
    OCR_MIN_CHARS: int = 24             # legacy minimum quality gate (pdf_reader._ocr_candidate)
    OCR_MIN_ALPHA: int = 10
    MAX_REGION_OCR_PER_PAGE: int = 40   # same cap as pdf_reader._hybrid_images

    # Bounded memory for long documents (semantic mode)
    GLOBAL_MAX_BLOCKS: int = 60000
    BLOCKS_PER_PAGE_MIN: int = 20
    BLOCKS_PER_PAGE_MAX: int = 150

    def target_chunks(self, page_count: int) -> int:
        """Soft semantic chunk budget by page count (spec §14 table)."""
        if page_count <= 10:
            return self.TARGET_CHUNKS_SMALL
        if page_count <= 50:
            return 20
        if page_count <= 100:
            return self.TARGET_CHUNKS_MEDIUM
        if page_count <= 300:
            return self.TARGET_CHUNKS_LARGE
        if page_count <= 500:
            return self.TARGET_CHUNKS_VERY_LARGE
        return self.TARGET_CHUNKS_VERY_LARGE  # >500 pages: adaptive, still soft-capped

    def blocks_per_page(self, page_count: int) -> int:
        if page_count <= 0:
            return self.BLOCKS_PER_PAGE_MAX
        cap = self.GLOBAL_MAX_BLOCKS // page_count
        return max(self.BLOCKS_PER_PAGE_MIN, min(self.BLOCKS_PER_PAGE_MAX, cap))


from .extract import (  # noqa: E402  (config must exist before submodules import it)
    AdaptiveResult,
    PausedAdaptive,
    PageProfile,
    TextBlock,
    extract_pdf,
    fill_pdf_record,
)

__all__ = [
    "VERSION",
    "AdaptiveConfig",
    "AdaptiveResult",
    "PausedAdaptive",
    "PageProfile",
    "TextBlock",
    "extract_pdf",
    "fill_pdf_record",
]