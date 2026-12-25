"""Memory retrieval used while reading a page (spec section 13, prompt #3).

Relevance-scored retrieval instead of "first N facts": candidates are ranked by
section/sub-document scope isolation, entity and reference mentions, field
criticality, page proximity, verification status and (optional) text-embedding
similarity. Retrieval only ADDS context for the VLM; it never fabricates or
verifies values (see embedding.py for what embeddings may not do).

Facts in uncertain/conflicting/rejected status are never handed to the VLM as
assertive context — they belong to the review queue and the evidence gate.
"""
from __future__ import annotations

import re

REFERENCE_PATTERNS = (
    (re.compile(r"Điều\s+(\d+(?:\.\d+)*)", re.I), "dieu"),
    (re.compile(r"Khoản\s+(\d+(?:\.\d+)*)", re.I), "khoan"),
    (re.compile(r"Chương\s+(?:II+XL?|\d+|[IVXLCDM]+)", re.I), "chuong"),
    (re.compile(r"Mục\s+(\d+(?:\.\d+)*)", re.I), "muc"),
    (re.compile(r"Phụ\s+lục\s+([0-9A-ZĐa-đà-ỹ./-]{1,12})", re.I), "phuluc"),
    (re.compile(r"Bảng\s+(\d+(?:\.\d+)*)", re.I), "bang"),
    (re.compile(r"Hình\s+(\d+(?:\.\d+)*)", re.I), "hinh"),
    (re.compile(r"[Xx]em\s+trang\s+(\d{1,5})", re.I), "trang"),
)

# Fields whose value materially affects downstream decisions (prompt #4 list).
CRITICAL_FIELDS = {
    "unit_price", "unit_prices", "total_price", "amount", "amounts",
    "contract_value", "contract_number", "quotation_number", "total",
    "subtotal", "quantity", "quantities", "progress", "progress_percent",
    "completion_date", "signing_date", "issue_date", "effective_date",
    "party_a", "party_b", "supplier", "customer", "manufacturer",
    "contractor", "design_company", "project_name", "project_code",
    "drawing_number", "drawing_code", "drawing_title", "revision",
    "dimensions", "standard", "specification", "material",
    "conclusion", "acceptance_result", "inspection_result", "test_results",
}

MEDIUM_FIELDS = {
    "title", "work_item", "subject", "discipline", "category", "document_type",
    "floor", "zone", "location", "table_kind", "note", "currency", "unit",
    "report_number", "record_number", "letter_number", "certificate_number",
    "sender", "recipient", "organization",
}

# Statuses that must never appear as assertive context.
EXCLUDED_STATUSES = {"rejected", "conflicting", "uncertain"}

NUMBER_RE = (r"\b[A-Z]{2,}[-/]?\d{2,}\b"
             r"|\b\d[\d.,]*\s?(?:%|đồng|USD|VND|m³|m2|tấn|kg)\b")


class ContextRetriever:
    def __init__(self, memory, embedder=None):
        self.memory = memory
        self.embedder = embedder  # optional; None keeps everything local-keyword
        self._query_cache: dict[str, object] = {}

    # -- scoring ----------------------------------------------------------------
    @staticmethod
    def _terms(page_text: str) -> set[str]:
        terms = set()
        for pattern, _kind in REFERENCE_PATTERNS:
            for match in pattern.finditer(page_text or ""):
                terms.add(match.group(0).strip().casefold())
        for token in re.findall(NUMBER_RE, page_text or ""):
            terms.add(token.strip().casefold())
        return {t for t in terms if t}

    @staticmethod
    def _carrier(chain: list):
        """Innermost section/sub_document scope id of the current chain.

        Page scope ids are skipped: facts are recorded under the section or
        sub-document carrier, never under the page number.
        """
        for kind, sid in reversed(chain or []):
            if kind in ("section", "sub_document", "contract") and sid:
                return sid
        return None

    def page_context(self, page_number: int, page_text: str, chain: list | None = None,
                     limit: int = 10) -> list[dict]:
        """Relevant facts for the current page, ranked by a transparent score.

        Score components (see module docstring): scope isolation, section match,
        entity mention, reference/number mention, field criticality, page
        proximity, verification status. Embedding similarity is added when an
        embedder is available; it only ranks, never verifies.
        """
        carrier = self._carrier(chain or [])
        terms = self._terms(page_text)
        entities = {(row["name"] or "").casefold()
                    for row in self.memory.entities() if row.get("name")}
        entities = {e for e in entities if len(e) >= 3}
        scored: list[tuple[float, dict]] = []
        # Scoped SQL retrieval (prompt #6): only facts visible to the current
        # carrier — never the whole table per page. The Python filters below
        # stay as a safety net for stores without context_facts().
        try:
            candidates = self.memory.context_facts(carrier)
        except AttributeError:
            candidates = self.memory.facts(limit=None)
        for fact in candidates:
            if fact["value"] is None:
                continue
            status = fact["verification_status"]
            if status in EXCLUDED_STATUSES:
                continue
            scope, scope_id = fact["scope"], fact["scope_id"]
            # Scope isolation: a fact tied to another section/sub-document
            # carrier never leaks into the current one (two contracts in one
            # PDF must not share amounts).
            if scope in ("section", "sub_document", "contract") and scope_id:
                if carrier is None or scope_id != carrier:
                    continue
            score = 0.0
            if status == "verified":
                score += 2.0
            elif status == "pending":
                score += 0.5
            if scope_id and carrier and scope_id == carrier:
                score += 6.0
            source_page = fact["source_page"] or 0
            if source_page == page_number:
                score += 3.0
            else:
                distance = abs(page_number - source_page)
                if distance <= 5:
                    score += 2.0
                elif distance <= 20:
                    score += 1.0
            field = fact["field"]
            if field in CRITICAL_FIELDS:
                score += 3.0
            elif field in MEDIUM_FIELDS:
                score += 1.5
            blob = f"{field} {fact['value']} {fact.get('evidence') or ''}".casefold()
            if terms and any(t in blob for t in terms):
                score += 5.0
            if entities and any(e in blob for e in entities):
                score += 4.0
            scored.append((score, fact))
        scored.sort(key=lambda item: (-item[0], item[1]["fact_id"]))
        results: list[dict] = []
        seen: set[int] = set()
        for _score, fact in scored:
            if fact["fact_id"] in seen:
                continue
            seen.add(fact["fact_id"])
            results.append(fact)
            if len(results) >= limit:
                return results
        # Embedding pass: add high-similarity facts the keyword score missed.
        if self.embedder is not None and page_text:
            try:
                extra = self._semantic(page_text, seen, limit - len(results))
            except Exception:
                extra = []  # embeddings are an aid; keyword results stand alone
            results.extend(extra)
        return results

    def relevant_facts(self, page_text: str, chain: list, limit: int = 8) -> list[dict]:
        """Keyword-only lookup; kept for the reference resolver and tests."""
        terms = self._terms(page_text)
        seen, results = set(), []
        for term in list(terms)[:12]:
            for fact in self.memory.search_facts(term, limit=5):
                key = fact["fact_id"]
                if key in seen or fact["value"] is None:
                    continue
                if fact["verification_status"] in EXCLUDED_STATUSES:
                    continue
                seen.add(key)
                results.append(fact)
        if self.embedder is not None and page_text:
            try:
                results.extend(self._semantic(page_text, seen, limit))
            except Exception:
                pass
        return results[:limit]

    def _semantic(self, page_text: str, seen: set, limit: int) -> list[dict]:
        key = page_text[:400]
        if key not in self._query_cache:
            self._query_cache[key] = self.embedder.text(key)
        query = self._query_cache[key]
        scored = []
        for fact in self.memory.facts(limit=None):
            if fact["fact_id"] in seen or not fact["value"]:
                continue
            if fact["verification_status"] in EXCLUDED_STATUSES:
                continue
            try:
                vector = self.embedder.text(f"{fact['field']}: {fact['value']}")
            except Exception:
                continue
            score = float(query @ vector)
            if score > 0.55:
                scored.append((score, fact))
        scored.sort(key=lambda item: -item[0])
        return [fact for _, fact in scored[:limit]]

    # -- context elements for the prompt (#3) ------------------------------------
    def incomplete_tables(self, limit: int = 4) -> list[dict]:
        """Tables whose continuation has not been finalised yet."""
        out = []
        for table in self.memory.tables():
            if table.get("status") in (None, "", "open", "continuing", "pending"):
                out.append({"table_id": table["table_id"],
                            "section_id": table.get("section_id"),
                            "start_page": table.get("start_page"),
                            "end_page": table.get("end_page"),
                            "table_kind": table.get("table_kind"),
                            "status": table.get("status") or "open"})
            if len(out) >= limit:
                break
        return out

    def open_references(self, limit: int = 6) -> list[dict]:
        """Unresolved cross-references the current page may close."""
        rows = [r for r in self.memory.references(status="pending")
                if r.get("status") == "pending"]
        return rows[:limit]

    def find_section_for_reference(self, pattern: str, target: str) -> dict | None:
        """Locate the section/fact a cross-reference points at, if present."""
        needle = f"{pattern} {target}".strip()
        for section in self.memory.sections():
            if target.casefold() in (section["title"] or "").casefold():
                return section
        for fact in self.memory.search_facts(needle, limit=5):
            if fact["value"]:
                return {"section_id": fact.get("source_section"),
                        "title": needle, "start_page": fact["source_page"],
                        "end_page": fact["source_page"], "kind": "fact"}
        return None