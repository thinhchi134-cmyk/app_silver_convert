"""Scanned-PDF semantic extraction package.

Vision-language reading of scanned PDF pages with hierarchical document
memory, evidence-gated extraction and Silver JSONL output. See pipeline.py
for the four-pass orchestration and config.py for all tunables.
"""
from .config import PdfSemanticConfig, MODES  # noqa: F401
from .pipeline import process_pdf, ProcessResult, main  # noqa: F401