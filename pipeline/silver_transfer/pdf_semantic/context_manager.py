"""Context Budget Manager (spec section 16).

Assembles the prompt context for one VLM call in strict priority order and
trims the least relevant blocks when the budget is exceeded. Evidence already
stored in the Document Memory is never deleted by trimming.
"""
from __future__ import annotations

import json

# Priority order, lowest first when trimming (spec section 16).
PRIORITY = (
    "extraction_instructions",   # 1 (highest)
    "schema",                    # 2
    "document_identity",         # 3
    "section_context",           # 4
    "continuation_context",      # 5
    "incomplete_tables",         # 6
    "open_references",           # 7
    "relevant_facts",            # 8
    "previous_pages",            # 9
    "related_evidence",          # 10
    "global_context",            # 11 (lowest)
)


class ContextBudget:
    def __init__(self, max_chars: int = 6000):
        self.max_chars = max_chars

    def assemble(self, blocks: dict[str, str | None], *, image_budget_note: str = "") -> tuple[str, list[str]]:
        """Return (assembled_context, dropped_block_names).

        Blocks are rendered as labelled sections. When the total exceeds the
        budget we drop from the lowest priority upwards, never touching the
        first five blocks unless they alone exceed the budget.
        """
        rendered = {name: text for name, text in blocks.items() if text}
        order = [p for p in PRIORITY if p in rendered]
        extras = [k for k in rendered if k not in PRIORITY]
        total = sum(len(v) + len(k) + 4 for k, v in rendered.items())
        dropped = []
        # Protected core: instructions, schema, identity, section, continuation.
        protected = [p for p in order[:5]]
        while total > self.max_chars:
            droppable = [p for p in order if p not in protected]
            if not droppable:
                break
            victim = droppable[-1]
            total -= len(rendered[victim]) + len(victim) + 4
            del rendered[victim]
            dropped.append(victim)
        parts = [f"### {name}\n{rendered[name]}" for name in order if name in rendered]
        parts += [f"### {name}\n{rendered[name]}" for name in extras if name in rendered]
        if image_budget_note:
            parts.append(image_budget_note)
        return "\n\n".join(parts), dropped

    @staticmethod
    def json_block(value, limit: int = 1500) -> str:
        text = json.dumps(value, ensure_ascii=False, default=str)
        if len(text) > limit:
            text = text[:limit] + "…(cắt theo ngân sách context)"
        return text