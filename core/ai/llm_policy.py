"""Shared Ollama permission for GUI jobs and standalone Python processes."""

import os

LLM_ENV = "SILVER_LLM_ENABLED"


def llm_enabled():
    # Existing CLI jobs opt out explicitly. Unknown values fail closed.
    return os.environ.get(LLM_ENV, "1").strip().lower() in {"1", "true", "yes", "on"}


def require_llm():
    if not llm_enabled():
        raise ValueError("LLM/VLM đang tắt (SILVER_LLM_ENABLED=0).")


def apply_batch_policy(options):
    if llm_enabled():
        return
    for flag in ("vlm", "llm_diacritic", "pdf_semantic", "aero", "font_agents",
                 "file_describe", "semantic_review"):
        setattr(options, flag, False)
    options.agents = None
    os.environ["SILVER_OCR_LLM_DIACRITIC"] = "0"
    os.environ["SILVER_AERO_ENABLED"] = "0"
