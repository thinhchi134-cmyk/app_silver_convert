"""Context inheritance engine (spec section 11).

A fact recorded in one scope is only reused in another scope when the field's
inheritance rule allows it. The engine is stateless: it reads the Document
Memory and decides visibility from the current scope chain, so pause/resume
and multi-document PDFs behave identically without extra bookkeeping.

Scope chain example for page 98 of a contract:
    [("document", "doc1"), ("section", "s3-thanh-toan"), ("page", 98)]

Recorded fact scopes (see InheritanceEngine.scope_for):
    document       — project identity, visible everywhere in the file
    sub_document   — contract/appendix identity, visible inside its carrier
                     section only; a new independent document resets it
    section        — clause/section data, visible until a new section starts
    page           — evidence-only values (money, dates, results)
"""
from __future__ import annotations

RANK = {"document": 0, "sub_document": 1, "contract": 1, "section": 2,
        "table": 3, "drawing": 3, "page": 4, "region": 5, "evidence_only": 6}

DEFAULT_RULE = "section"

# Fields whose value must come with direct evidence on the current page/region.
EVIDENCE_ONLY = {
    "contract_value", "amount", "total", "subtotal", "unit_price", "quantity",
    "progress_percent", "progress", "inspection_result", "conclusion",
    "acceptance_result", "penalties", "contract_value_adjusted", "payment_amount",
    "test_results", "important_figures",
}

# Fields that never inherit, even inside the same section.
NON_INHERITABLE = {
    "signatures", "stamps", "signature", "stamp", "has_signature", "has_stamp",
    "signing_date", "issue_date", "effective_date", "expiry_date",
    "manufacturing_date", "test_date", "quotation_date", "meeting_date",
    "inspection_date", "commencement_date", "completion_date", "drawing_date",
    "report_period", "validity_period", "floor", "zone", "location",
    "revision", "next_meeting", "duration",
}

# field -> rule; rule maps to a boundary scope kind (see scope_for).
FIELD_RULES = {
    "project_name": "document", "project_code": "document",
    "document_subject": "document", "organizations": "document",
    "party_a": "contract", "party_b": "contract", "contract_number": "contract",
    "contract_title": "contract", "contract_type": "contract",
    "representatives": "contract", "other_parties": "contract",
    "currency": "table_or_explicit", "units": "table", "unit": "table",
    "table_header": "table", "columns": "table",
    "drawing_number": "drawing", "drawing_code": "drawing", "drawing_title": "drawing",
    "drawing_stage": "drawing", "scale": "drawing",
    "work_item": "sub_document", "discipline": "sub_document",
    "report_number": "sub_document", "record_number": "sub_document",
    "letter_number": "sub_document", "certificate_number": "sub_document",
    "quotation_number": "sub_document", "supplier": "sub_document",
    "customer": "sub_document", "manufacturer": "sub_document",
    "subject": "sub_document", "sender": "sub_document", "recipient": "sub_document",
}


def rule_for(field: str) -> str:
    if field in EVIDENCE_ONLY:
        return "evidence_only"
    if field in NON_INHERITABLE:
        return "never"
    return FIELD_RULES.get(field, DEFAULT_RULE)


class InheritanceEngine:
    def __init__(self, memory):
        self.memory = memory

    @staticmethod
    def carrier(chain: list):
        """Innermost non-page scope id: the current section/sub-document."""
        for kind, sid in reversed(chain):
            if kind in ("sub_document", "section", "contract"):
                return sid
        return None

    def scope_for(self, field: str, chain: list) -> tuple[str, str | None]:
        """Where a fact about `field` extracted under `chain` is recorded."""
        rule = rule_for(field)
        if rule in ("evidence_only", "never", "table_or_explicit", "table", "drawing"):
            return "page", None
        if rule == "document":
            return "document", None
        if rule in ("contract", "sub_document"):
            return "sub_document", self.carrier(chain)
        return "section", self.carrier(chain)

    def resolve(self, field: str, chain: list, current_page: int | None = None):
        """Best inherited value for `field` under the current scope chain.

        Returns (value, fact) or (None, None).
        """
        rule = rule_for(field)
        if rule in ("never", "evidence_only"):
            return None, None
        if rule in ("table_or_explicit", "table", "drawing"):
            # Only when the same table/drawing continues, or stated on this page.
            for kind, sid in chain:
                if kind in ("table", "drawing"):
                    facts = [f for f in self.memory.facts(field=field, scope=kind,
                                                          scope_id=sid)
                             if f["value"] is not None]
                    if facts:
                        return facts[-1]["value"], facts[-1]
            if current_page is not None:
                for fact in self.memory.facts(field=field, scope="page"):
                    if fact["source_page"] == current_page and fact["value"] is not None:
                        return fact["value"], fact
            return None, None
        scope, scope_id = self.scope_for(field, chain)
        if scope == "document":
            fact = self.memory.latest_fact(field, scope="document")
            if fact and fact["value"] is not None:
                return fact["value"], fact
            return None, None
        if scope_id is None:
            return None, None
        facts = [f for f in self.memory.facts(field=field, scope=scope, scope_id=scope_id)
                 if f["value"] is not None]
        if facts:
            best = facts[-1]
            return best["value"], best
        return None, None

    def reset_notice(self, new_scope_kind: str) -> list[str]:
        """Fields whose inherited context is stale after a new independent
        document/appendix starts (spec section 11)."""
        rank = RANK.get(new_scope_kind, 1)
        stale = []
        for field, rule in FIELD_RULES.items():
            boundary = {"document": 0, "contract": 1, "sub_document": 1,
                        "section": 2}.get(rule)
            if boundary is not None and boundary < rank:
                stale.append(field)
        return stale