"""Central configuration for the scanned-PDF semantic extraction pipeline.

Every threshold, model name and render setting lives here so behaviour can be
tuned without touching pipeline logic. Versions feed the VLM response cache
key: changing a prompt or template automatically invalidates cached answers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

PROMPT_VERSION = "pdfp-1"
TEMPLATE_VERSION = "pdft-1"
MEMORY_VERSION = "mem-1"

PRIMARY_MODEL = os.environ.get("SILVER_PDF_VLM", "qwen3.5:4b")
VERIFIER_MODEL = os.environ.get("SILVER_PDF_VERIFIER", "qwen3.5:9b")
IMAGE_EMBEDDING_MODEL = "google/siglip2-base-patch16-224"
TEXT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
OLLAMA_URL = os.environ.get("SILVER_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")

# Page states required by the acceptance criteria (spec section 22).
PENDING = "PENDING"
PROCESSING = "PROCESSING"
EXTRACTED = "EXTRACTED"
VERIFIED = "VERIFIED"
PARTIAL = "PARTIAL"
FAILED = "FAILED"
SKIPPED_BLANK = "SKIPPED_BLANK"
REQUIRES_REVIEW = "REQUIRES_REVIEW"
PAGE_STATES = (PENDING, PROCESSING, EXTRACTED, VERIFIED, PARTIAL, FAILED,
               SKIPPED_BLANK, REQUIRES_REVIEW)

# Page types produced by the algorithmic classifier (spec section 4).
NATIVE_TEXT = "native_text"
SCANNED = "scanned"
SCANNED_WITH_TEXT_LAYER = "scanned_with_text_layer"
VECTOR_DRAWING = "vector_drawing"
HYBRID = "hybrid"
IMAGE_BASED = "image_based"
BLANK = "blank"
UNREADABLE = "unreadable"
PAGE_TYPES = (NATIVE_TEXT, SCANNED, SCANNED_WITH_TEXT_LAYER, VECTOR_DRAWING,
              HYBRID, IMAGE_BASED, BLANK, UNREADABLE)

# Page types routed to VLM semantic extraction (see page_router.route).
SEMANTIC_TYPES = (SCANNED, SCANNED_WITH_TEXT_LAYER, HYBRID, IMAGE_BASED)


@dataclass(frozen=True)
class Thresholds:
    """Algorithmic page-classification thresholds; all configurable."""
    min_text_chars: int = 40            # below this a page has no usable text layer
    replacement_ratio: float = 0.01     # U+FFFD share above this marks damaged text
    control_ratio: float = 0.002        # Cc/Cn/Co share above this marks junk text
    alpha_ratio: float = 0.50           # letters+digits share of non-space chars
    text_density_min: float = 0.8       # usable chars per 1000 pt^2 to count as text page
                                        # (A4 dense text ~3-6; a real text page clears 0.8)
    image_coverage_scanned: float = 0.55  # image bbox coverage >= -> scan-like page
    image_coverage_hybrid: float = 0.22   # coverage in [hybrid, scanned) with text -> hybrid
    vector_drawings_dense: int = 120     # drawing paths above this -> vector_drawing candidate
    blank_drawings: int = 12            # fewer drawings + no text + no images -> blank
    blank_coverage: float = 0.02
    legacy_font_min_chars: int = 80     # text length under which legacy fonts alone do not flag


@dataclass
class ModeSettings:
    thumbnail_dpi: int = 72
    page_dpi: int = 144
    crop_dpi: int = 216
    verify_critical: bool = True        # re-check critical fields with crops
    vlm_page_type: bool = True          # VLM confirmation for ambiguous pages
    max_image_side: int = 1400          # long edge sent to the VLM
    num_predict: int = 1600
    # NOTE: a former `max_pages_batch` knob was removed dead: every extraction
    # call is per-page on purpose — batching pages into one call would blur
    # per-page evidence, bbox provenance and cache keys (prompt #1/#4).


MODES = {
    "FAST": ModeSettings(thumbnail_dpi=60, page_dpi=110, crop_dpi=160,
                         verify_critical=False, vlm_page_type=False,
                         max_image_side=1024, num_predict=1000),
    "BALANCED": ModeSettings(),
    "HIGH_ACCURACY": ModeSettings(page_dpi=200, crop_dpi=300, max_image_side=1600,
                                 num_predict=2200),
}


@dataclass
class PdfSemanticConfig:
    mode: str = "BALANCED"
    primary_model: str = PRIMARY_MODEL
    verifier_model: str = VERIFIER_MODEL
    use_embeddings: bool = False        # internal grouping/retrieval aid only
    verify_critical: bool | None = None  # None = follow mode; GUI/CLI can override
    photo_captions: bool = True         # reuse v11 image pipeline for photo regions
    cache_dir: Path = field(default_factory=lambda: Path("data/cache/pdf-semantic"))
    work_dir: Path | None = None        # checkpoint location; defaults to cache_dir/work/<doc>
    pause_file: Path | None = None
    resume: bool = False
    retry_failed: bool = False
    thresholds: Thresholds = field(default_factory=Thresholds)
    timeout: tuple = (10, 420)          # connect, read seconds
    max_retries: int = 2
    progress: object = None             # callable(**event) for GUI/CLI progress

    @property
    def settings(self) -> ModeSettings:
        base = MODES[self.mode]
        if self.verify_critical is not None and \
                self.verify_critical != base.verify_critical:
            return replace(base, verify_critical=self.verify_critical)
        return base

    def cache_key(self, file_sha: str, page: int, region, render, model: str,
                  prompt: str, template: str, context: str = "") -> str:
        import hashlib
        import json
        payload = json.dumps([file_sha, page, region, render, model, prompt,
                              template, context, PROMPT_VERSION, TEMPLATE_VERSION],
                             ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def as_dict(self) -> dict:
        data = asdict(self)
        for key in ("cache_dir", "work_dir", "pause_file", "thresholds"):
            value = data.get(key)
            if isinstance(value, dict):
                continue
            data[key] = str(value) if value is not None else None
        data["timeout"] = list(self.timeout)
        data["progress"] = None
        return data