"""Adapter connecting the Silver fill loop to the pdf_semantic pipeline.

Keeps fill_silver's contract: returns (chunks, pages, detail, status,
complete) exactly like core.readers.registry.extract, while also enriching
the Silver record with description, tools and merged metadata.
"""
from __future__ import annotations

from pathlib import Path

from . import config as cfg
from .pipeline import process_pdf, PausedSignal


def fill_pdf_record(record: dict, path: Path, config: cfg.PdfSemanticConfig, *,
                    root: Path | None = None, folder_hint: str = "",
                    manifest: dict | None = None):
    """Process one PDF record; returns extract()-compatible tuple."""
    result = process_pdf(path, config, root=root, folder_hint=folder_hint,
                         manifest=manifest)
    # Description and review flags go straight onto the Silver record.
    record["description"] = result.description
    record["requires_review"] = result.requires_review
    tools = dict(result.tools)
    prior_tools = record.get("tools")
    if isinstance(prior_tools, dict):
        tools = {**prior_tools, **{k: v for k, v in tools.items() if v is not None}}
    record["tools"] = tools
    semantic_meta = result.metadata.get("pdf_semantic", {})
    prior_meta = record.get("metadata")
    metadata = dict(prior_meta) if isinstance(prior_meta, dict) else {}
    context = {k: v for k, v in result.metadata.items()
               if k in ("project_name", "project_code", "work_item", "zone", "floor")
               and v and not metadata.get(k)}
    metadata.update(context)
    metadata["pdf_semantic"] = semantic_meta
    metadata["pdf_metadata"] = result.metadata.get("pdf_metadata", {})
    record["metadata"] = metadata
    return result.chunks, result.page_count, result.detail, result.status, \
        result.complete