"""Lightweight adaptive PowerPoint (.pptx/.pptm/.ppsx/.ppt) extraction and
extractive summarization for document search.

Deterministic, offline, structure-aware pipeline mirroring word_adaptive:

    inspect -> per-slide ordered structure extraction (titles, text, tables,
    charts, grouped diagrams, pictures/OCR, SmartArt, speaker notes, OLE/
    media placeholders, AlternateContent orphans) -> unified content blocks
            -> FULL / SELECTIVE_COMPONENT_PROFILING / HIERARCHICAL_SEMANTIC
            policy -> scoring/dedup/chunking -> existing Silver JSONL record

python-pptx + targeted OOXML (lxml) only; reuses the shared Excel table
profiler regexes, the word_adaptive TableProfile machinery, the existing
Tesseract/AERO OCR stack for embedded images and the pdf_adaptive semantic
utilities. No VLM/LLM, no new OCR engine, no embeddings; legacy binary .ppt
conversion uses LibreOffice only when it is already installed.

Per spec, slides are NEVER sampled: every slide of every deck is fully
inspected (INSPECT_ALL_SLIDES is enforced, SAMPLE_SLIDES is rejected), and
slide count alone never forces compression — the FULL/SEMANTIC policy keys
on extracted character volume plus the component profiling thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass

VERSION = "pptx-adaptive-1.0"


@dataclass(frozen=True)
class PptxAdaptiveConfig:
    """Centralized tuning values (spec §6; initial values, not validated
    production thresholds). Frozen and deterministic like word_adaptive's."""

    # Extraction policy (spec §6)
    FULL_EXTRACT_MAX_CHARS: int = 30_000
    TABLE_PROFILE_THRESHOLD_ROWS: int = 100     # rows > threshold => profile
    CHART_PROFILE_THRESHOLD_POINTS: int = 200   # points > threshold => profile
    SLIDE_GROUPING_THRESHOLD: int = 30          # semantic mode group size
    MAX_DETAIL_CHARS: int = 1_500
    MAX_CHUNK_CHARS: int = 1_000
    TARGET_SEMANTIC_CHUNKS: int = 30
    INSPECT_ALL_SLIDES: bool = True             # spec §3: never sample
    SAMPLE_SLIDES: bool = False                 # spec §3: never sample
    ENABLE_COMPONENT_PROFILING: bool = True
    ENABLE_IMAGE_OCR: bool = True
    ENABLE_IMAGE_DEDUPLICATION: bool = True
    ENABLE_LLM: bool = False                    # never enabled by this module

    # Semantic chunk ladder (medium step is TARGET_SEMANTIC_CHUNKS)
    TARGET_CHUNKS_SMALL: int = 10
    TARGET_CHUNKS_LARGE: int = 50
    TARGET_CHUNKS_VERY_LARGE: int = 80
    MAX_KEYWORDS: int = 50
    MAX_UNIQUE_EXAMPLES: int = 20

    # Embedded image limits (spec §9/§10)
    MAX_IMAGE_PIXELS: int = 40_000_000
    MAX_IMAGE_BYTES: int = 32 * 1024 * 1024
    MIN_OCR_IMAGE_SIDE: int = 40        # smaller => reliably decorative
    MIN_OCR_IMAGE_AREA: int = 2_500
    MAX_OCR_IMAGES: int = 200           # unique OCR calls per deck
    MAX_EMF_BYTES: int = 8 * 1024 * 1024  # same cap as core.ocr.emf_text

    # Structure limits
    MAX_TABLES: int = 500
    MAX_TABLE_ROWS_SCAN: int = 5_000    # per-table streaming scan cap
    MAX_CHART_POINTS_SCAN: int = 20_000  # per-chart streaming scan cap
    MAX_CHART_ROWS_RENDER: int = 260    # full chart render row cap
    GLOBAL_MAX_BLOCKS: int = 60_000
    MAX_RECURSION_DEPTH: int = 6

    # Archive safety
    MAX_ZIP_ENTRIES: int = 4_096
    MAX_PART_BYTES: int = 64 * 1024 * 1024
    MAX_TOTAL_PART_BYTES: int = 256 * 1024 * 1024

    def __post_init__(self):
        # Spec §3 is absolute: full inspection of every slide, never sampling.
        object.__setattr__(self, "INSPECT_ALL_SLIDES", True)
        object.__setattr__(self, "SAMPLE_SLIDES", False)

    def target_chunks_for_chars(self, chars: int) -> int:
        """Soft semantic chunk budget ladder (medium step per spec §6)."""
        if chars <= 30_000:
            return self.TARGET_CHUNKS_SMALL
        if chars <= 100_000:
            return self.TARGET_SEMANTIC_CHUNKS
        if chars <= 300_000:
            return self.TARGET_CHUNKS_LARGE
        return self.TARGET_CHUNKS_VERY_LARGE


from .extract import (  # noqa: E402  (config must exist before submodule imports)
    ChartData,
    ContentBlock,
    PausedPpt,
    PptResult,
    extract_pptx,
    fill_ppt_record,
)

__all__ = [
    "VERSION",
    "PptxAdaptiveConfig",
    "ChartData",
    "ContentBlock",
    "PausedPpt",
    "PptResult",
    "extract_pptx",
    "fill_ppt_record",
]