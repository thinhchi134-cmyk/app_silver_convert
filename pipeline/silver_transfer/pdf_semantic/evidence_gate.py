"""Evidence gate between extraction and JSONL output (prompt #4).

Nothing assertive reaches the Data Lake without passing this gate:

* Critical fields (money, quantities, unit prices, contract numbers, dates,
  organization/project names, drawing codes, revisions, dimensions,
  standards) only enter description/chunks when their fact status is
  ``verified`` — i.e. an independent re-read confirmed the value with quoted
  evidence. VLM self-reported certainty is NOT verification.
* ``pending``/``uncertain``/``conflicting`` critical facts go to the review
  queue and are reported in metrics; they never appear as asserted values.
* Generated free text (page/section/document summaries, chunk text) is scanned
  for number tokens that no verified fact backs. Hits are flagged for review;
  the assertive document description is then rebuilt from verified facts only.

The gate never deletes or rewrites stored facts — facts keep their original
value, page, evidence and status forever (prompt #1: original detail stays
retrievable even when the description is conservative).
"""
from __future__ import annotations

import json
import re

# Number-like tokens used to audit generated text.
NUMBER_TOKEN_RE = re.compile(
    r"\b\d[\d.,]*\s?(?:%|đồng|USD|VND|m³|m2|tấn|kg)?\b")

# Page references ("trang 12", "(trang 12)") are navigation, not document data.
PAGE_REF_RE = re.compile(r"\(?trang\s+\d{1,5}\)?", re.I)

# Structural ordinals ("Điều 3", "Phụ lục 2b", "Hạng mục 12") are document
# structure, not data values: they never need fact backing.
STRUCTURAL_RE = re.compile(
    r"\b(?:điều|phần|chương|mục|khoản|hạng\s*mục|bảng|phụ\s*lục|mẫu\s*số|tập)\s+"
    r"\d{1,4}[a-z]?\b", re.I)

# Critical-value fields per prompt #4 (superset of every template's
# critical_fields; templates may add field names on top).
CRITICAL_FIELD_DEFAULTS = {
    "unit_price", "unit_prices", "total_price", "amount", "amounts",
    "contract_value", "contract_number", "quotation_number", "total",
    "subtotal", "quantity", "quantities", "progress", "progress_percent",
    "completion_date", "signing_date", "issue_date", "effective_date",
    "party_a", "party_b", "supplier", "customer", "manufacturer",
    "project_name", "drawing_number", "drawing_code", "revision",
    "dimensions", "standard",
}

ASSERTIVE_STATUSES = ("verified",)
REVIEW_STATUSES = ("pending", "uncertain", "conflicting")


def critical_fields_for(templates: dict | list, extra: set | None = None) -> set:
    """Union of every template's critical_fields plus defaults."""
    fields = set(CRITICAL_FIELD_DEFAULTS)
    items = templates.values() if isinstance(templates, dict) else (templates or [])
    for template in items:
        fields.update(template.get("critical_fields") or [])
    if extra:
        fields.update(extra)
    return fields


def _numbers(text: str) -> set[str]:
    tokens = set()
    for match in NUMBER_TOKEN_RE.findall(text or ""):
        raw = match.strip().lower().replace(" ", "")
        if not raw:
            continue
        digits = re.sub(r"[^\d]", "", raw)
        if digits:
            tokens.add(digits.lstrip("0") or "0")
    return tokens


def verified_number_tokens(facts: list[dict]) -> set[str]:
    tokens: set[str] = set()
    for fact in facts:
        if fact.get("verification_status") != "verified" or fact.get("value") is None:
            continue
        tokens |= _numbers(str(fact["value"]))
        evidence = fact.get("evidence") or ""
        tokens |= _numbers(evidence) if len(evidence) < 80 else set()
    return tokens


def backed_number_tokens(facts: list[dict]) -> set[str]:
    """Number tokens backed by ANY stored fact (value or short evidence).

    Used to audit generated free text (page summaries, section titles): a
    number that appears in no accepted fact — verified or pending-with-
    evidence — is unbacked and must not reach searchable output. Callers
    pass the gate-approved fact list, so rejected/conflicting/uncertain
    values never back text either.
    """
    tokens: set[str] = set()
    for fact in facts:
        if fact.get("value") is None:
            continue
        tokens |= _numbers(str(fact["value"]))
        evidence = fact.get("evidence") or ""
        if evidence and len(evidence) < 80:
            tokens |= _numbers(evidence)
    return tokens


def scan_for_unverified(text: str, verified_tokens: set[str]) -> list[str]:
    """Number tokens in generated text that no verified fact backs."""
    hits = []
    scrubbed = PAGE_REF_RE.sub(" ", text or "")
    scrubbed = STRUCTURAL_RE.sub(" ", scrubbed)
    for token in _numbers(scrubbed):
        if token not in verified_tokens:
            hits.append(token)
    return sorted(hits)


# Public alias: tokens extracted from an arbitrary string (metadata values,
# structural labels) — used to whitelist non-VLM numbers in audits.
number_tokens = _numbers


def gate_facts(facts: list[dict], critical: set[str]) -> tuple[list[dict], list[dict]]:
    """Split facts into (assertive, review).

    Assertive: verified facts (any field), plus non-critical facts whose
    status is verified or pending — they carry page evidence and are quoted
    with provenance in chunks. Everything critical that is not verified, and
    everything uncertain/conflicting/rejected, lands in review.
    """
    assertive, review = [], []
    for fact in facts:
        if fact.get("value") is None:
            continue
        status = fact.get("verification_status") or "pending"
        field = fact.get("field")
        if field in critical:
            if status == "verified":
                assertive.append(fact)
            else:
                review.append({**fact, "gate_reason": status})
        elif status in ASSERTIVE_STATUSES or status == "pending":
            assertive.append(fact)
        else:
            review.append({**fact, "gate_reason": status})
    return assertive, review


def fact_line(fact: dict) -> str:
    """One audit line for a fact that did not pass the gate."""
    bbox = fact.get("bbox")
    if isinstance(bbox, str):
        try:
            bbox = json.loads(bbox)
        except ValueError:
            bbox = None
    return (f"p{fact.get('source_page')} {fact.get('field')}="
            f"{fact.get('value')!r} [{fact.get('gate_reason') or 'pending'}]"
            f"{' bbox=' + str(bbox) if bbox else ''}")


def gate_report(review: list[dict], limit: int = 50) -> dict:
    return {"unverified_critical_facts": len(review),
            "examples": [fact_line(f) for f in review[:limit]]}