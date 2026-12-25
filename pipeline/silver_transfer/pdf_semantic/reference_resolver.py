"""Cross-reference detection and resolution (spec section 13).

Detects references to Điều/Khoản/Chương/Mục/Phụ lục/Bảng/Hình and drawing or
document codes in page text. Resolved references add the target's location to
the reading context; references to not-yet-processed pages are stored as
pending and resolved after the full pass. The resolver never invents the
content of a reference target that was not found.
"""
from __future__ import annotations

from .context_retriever import REFERENCE_PATTERNS

CODE = r"[A-Z][A-Z0-9]{1,5}(?:[-/][A-Z0-9]{2,8})+"


def scan_references(text: str) -> list[tuple[str, str]]:
    """Return [(pattern, target)] found in a page text."""
    found = []
    if not text:
        return found
    for pattern, kind in REFERENCE_PATTERNS:
        for match in pattern.finditer(text):
            found.append((kind, match.group(1).strip()))
    import re
    for match in re.finditer(rf"\b{CODE}\b", text):
        found.append(("ma_ban_ve", match.group(0)))
    # De-duplicate while keeping order.
    seen, unique = set(), []
    for item in found:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


class ReferenceResolver:
    def __init__(self, memory, retriever):
        self.memory = memory
        self.retriever = retriever

    def _direct_page_target(self, pattern: str, target: str):
        """"Xem trang 125" style references resolve to the page itself."""
        if pattern != "trang" or not str(target).isdigit():
            return None
        page = int(target)
        limit = self.memory.doc_page_count()
        if 1 <= page <= limit:
            return page
        return None

    def process_page(self, page_number: int, text: str,
                     extraction: dict | None = None):
        """Record references seen on a page; attach resolved context."""
        results = []
        source = text or (extraction or {}).get("page_summary", "")
        for pattern, target in scan_references(source)[:10]:
            direct = self._direct_page_target(pattern, target)
            if direct is not None:
                ref_id = self.memory.add_reference(pattern, target, page_number,
                                                   resolved_page=direct,
                                                   status="resolved",
                                                   note="tham chiếu trang trực tiếp")
                results.append({"pattern": pattern, "target": target,
                                "status": "resolved", "page": direct})
                continue
            ref_id = self.memory.add_reference(pattern, target, page_number)
            hit = self.retriever.find_section_for_reference(pattern, target)
            if hit:
                page = hit.get("start_page") or hit.get("source_page")
                self.memory.resolve_reference(ref_id, page or page_number,
                                              status="resolved",
                                              note=hit.get("title", "")[:120])
                results.append({"pattern": pattern, "target": target,
                                "status": "resolved", "page": page})
            else:
                results.append({"pattern": pattern, "target": target,
                                "status": "pending"})
        return results

    def resolve_pending(self):
        """After all pages: try again for pending references (2nd resolution)."""
        resolved = 0
        for ref in self.memory.references(status="pending"):
            direct = self._direct_page_target(ref["pattern"], ref["target"])
            if direct is not None:
                self.memory.resolve_reference(ref["ref_id"], direct,
                                              note="tham chiếu trang trực tiếp")
                resolved += 1
                continue
            hit = self.retriever.find_section_for_reference(ref["pattern"], ref["target"])
            if hit:
                page = hit.get("start_page") or hit.get("source_page")
                self.memory.resolve_reference(ref["ref_id"], page or ref["source_page"])
                resolved += 1
        return resolved