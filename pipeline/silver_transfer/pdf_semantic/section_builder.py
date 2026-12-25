"""LEVEL 2 — section classification and grouping (spec section 5).

Sections are derived from cheap, verifiable signals: explicit new-document
starts reported by the layout pass, table-of-contents pages, clause-like
section titles, and category shifts. A document may contain several sections
of different kinds; each section owns a scope id used by the inheritance
engine, so a new appendix resets the local context automatically.
"""
from __future__ import annotations

import re

CLAUSE_TITLE = re.compile(
    r"^\s*(?:điều|program|article|chương|mục|phụ\s*lục|appendix|part|section|"
    r"khoản|hạng\s+mục|phần)\b", re.I)
NEW_DOCUMENT = re.compile(
    r"^\s*(?:phụ\s*lục|appendix|bản\s+vẽ|drawing|hợp\s*đồng|contract|biên\s*bản|"
    r"báo\s*cáo|công\s*văn|giấy\s*phép|boss?|boq)\b", re.I)

# Section-level category heuristics (prompt #2): the title/first lines of a
# section pick the extraction template; mixed documents keep per-section types.
CATEGORY_HINTS = (
    (re.compile(r"\b(bản\s+vẽ|drawing|kc|thi\s+công\s+hình|shop\s*drawing|as\s+build)\b", re.I),
     "technical_drawing"),
    (re.compile(r"\b(hợp\s+đồng|contract|hđ\s+thi\s+công|hđ\s+khối)\b", re.I), "contract"),
    (re.compile(r"\b(bao\s+giá|báo\s+giá|boq|dự\s+toán|quyết\s+toán|khối\s+lượng\s+và\s+giá)\b", re.I),
     "quotation_boq"),
    (re.compile(r"\b(nghiệm\s+thu|acceptance|biên\s+bản\s+nghiệm|bb\s+nt)\b", re.I),
     "acceptance_record"),
    (re.compile(r"\b(biên\s+bản\s+họp|minutes|biên\s+bản\s+làm\s+việc)\b", re.I),
     "meeting_minutes"),
    (re.compile(r"\b(công\s+văn|official\s+letter|v/v|about)\b", re.I), "official_letter"),
    (re.compile(r"\b(giấy\s+phép|license|phép\s+xây\s+dựng|giấy\s+txcn)\b", re.I),
     "legal_document"),
    (re.compile(r"\b(chứng\s+chỉ|certificate|co\s|c/q|epd|material|vật\s+tư)\b", re.I),
     "material_certificate"),
    (re.compile(r"\b(báo\s+cáo|report|thuyết\s+minh)\b", re.I), "report"),
    (re.compile(r"\b(hình\s+ảnh|hiện\s+trường|photo|progress\s+photo)\b", re.I),
     "photo_report"),
    (re.compile(r"\b(hồ\s+sơ|hsxc|construction|giải\s+chấp|nhật\s+ký\s+thi\s+công)\b", re.I),
     "construction_document"),
)


def detect_category(title: str, page_type: str = "") -> str:
    """Best-guess section category from a title; '' when nothing matches."""
    text = title or ""
    for pattern, category in CATEGORY_HINTS:
        if pattern.search(text):
            return category
    if page_type == "cover" and text:
        return ""
    return ""


class SectionBuilder:
    def __init__(self, memory):
        self.memory = memory
        self.current = None       # dict: section_id, kind, title, start_page
        self.counter = 0
        self.events = []          # scope-reset notifications for the engine

    def _next_id(self) -> str:
        self.counter += 1
        return f"sec-{self.counter:03d}"

    def open_initial(self, page_number: int) -> dict | None:
        """Open the document's first section BEFORE extraction (review #4).

        Contract-scope facts extracted while no section is open would carry a
        NULL scope_id — visible to EVERY later carrier. In a multi-contract
        PDF that leaks contract A's values into contract B's prompts. Opening
        the initial section up front gives those facts their carrier id.
        """
        if self.current is not None:
            return self.current
        self._open("section", "Trang đầu", page_number)
        return self.current

    def pre_boundary(self, page_number: int, layout: dict | None) -> dict | None:
        """Scope detection BEFORE extraction (review fix, prompt #4).

        The layout pass reports ``is_new_document_start``. When it fires, the
        new section must be opened NOW so this page's extraction context is
        built under the new scope — the previous contract's values can never
        leak into the first page of the next document. Returns the section
        the caller must build its chain/context from.
        """
        if not (layout or {}).get("is_new_document_start"):
            return self.current
        if self.current is None or self.current["start_page"] == page_number:
            return self.current  # first page: observe opens it; already open: keep
        self._close()
        kind = ("sub_document"
                if (layout or {}).get("page_type") in ("cover", "table_of_contents")
                else "section")
        self._open(kind, f"Tài liệu mới (trang {page_number})", page_number)
        self._reset_fields(kind)
        return self.current

    def observe(self, page_number: int, page_type: str, layout: dict | None,
                extraction: dict | None) -> tuple[dict, list[str]]:
        """Return (current_section, reset_fields) after observing one page."""
        resets: list[str] = []
        title = (extraction or {}).get("section_title") or ""
        new_document = bool((layout or {}).get("is_new_document_start"))
        toc = page_type in ("table_of_contents",)
        clause_break = bool(title) and bool(CLAUSE_TITLE.match(title))
        appendix_break = bool(title) and bool(NEW_DOCUMENT.match(title))

        if self.current is None:
            self._open("section", title or "Trang đầu", page_number, title)
        elif new_document or toc or clause_break or appendix_break:
            kind = "sub_document" if (new_document and (appendix_break or toc
                                                        or page_type == "cover")) else "section"
            preopened = (self.current["start_page"] == page_number
                         and new_document
                         and bool((layout or {}).get("is_new_document_start")))
            if preopened:
                # pre_boundary() đã mở đúng scope cho trang này TRƯỚC extraction:
                # chỉ tinh chỉnh tiêu đề/loại/danh mục, không mở lại section
                # (đổi carrier giữa chừng sẽ mất context đã dùng).
                if title and len(title) > 3:
                    self.current["title"] = title
                    self.memory.db.execute(
                        "UPDATE sections SET title=? WHERE section_id=?",
                        (title, self.current["section_id"]))
                if kind != self.current["kind"]:
                    self.current["kind"] = kind
                    self.memory.db.execute(
                        "UPDATE sections SET kind=? WHERE section_id=?",
                        (kind, self.current["section_id"]))
                if not self.current.get("category"):
                    guessed = detect_category(title or self.current["title"], page_type)
                    if guessed:
                        self.current["category"] = guessed
                        self.memory.set_section_category(self.current["section_id"],
                                                         guessed)
                self.memory.db.commit()
            else:
                self._close()
                self._open(kind, title or ("Tài liệu/phụ lục mới" if new_document else title),
                           page_number, title)
                resets = self._reset_fields(kind)
        else:
            if title and len(title) > 3 and title != self.current["title"]:
                # Keep the same section but refresh its display title.
                self.current["title"] = title
                self.memory.db.execute(
                    "UPDATE sections SET title=? WHERE section_id=?",
                    (title, self.current["section_id"]))
                self.memory.db.commit()
            if not self.current.get("category"):
                guessed = detect_category(title or self.current["title"], page_type)
                if guessed:
                    self.current["category"] = guessed
                    self.memory.set_section_category(self.current["section_id"], guessed)
        return self.current, resets

    def _open(self, kind: str, title: str, page_number: int, hint: str = ""):
        self.counter += 1
        section_id = f"sec-{self.counter:03d}"
        category = detect_category(hint or title, "")
        self.current = {"section_id": section_id, "kind": kind, "title": title,
                        "start_page": page_number, "end_page": page_number,
                        "category": category}
        self.memory.add_section(section_id, kind, title, page_number, category=category)

    def restore(self) -> None:
        """Rebuild section state from memory after pause/resume (prompt #11).

        Without this, a resumed run would open a fresh section id and lose the
        section/contract scope of everything processed before the pause.
        """
        rows = self.memory.sections()
        if not rows:
            return
        for row in rows:
            sid = row.get("section_id") or ""
            if sid.startswith("sec-"):
                try:
                    self.counter = max(self.counter, int(sid[4:]))
                except ValueError:
                    pass
        last = self.memory.db.execute(
            "SELECT page_number, section_id FROM pages WHERE section_id IS NOT NULL "
            "ORDER BY page_number DESC LIMIT 1").fetchone()
        if not last:
            return
        current = next((r for r in rows if r["section_id"] == last["section_id"]), None)
        if current is None or current.get("status") != "open":
            return
        self.current = {"section_id": current["section_id"], "kind": current["kind"],
                        "title": current["title"], "start_page": current["start_page"],
                        "end_page": current["end_page"] or current["start_page"],
                        "category": current.get("category") or "",
                        "last_page": last["page_number"]}

    def _close(self):
        if self.current:
            self.current["end_page"] = self.current.get("last_page",
                                                      self.current["start_page"])
            self.memory.close_section(self.current["section_id"])

    def touch(self, page_number: int):
        if self.current:
            self.current["last_page"] = page_number
            self.memory.db.execute(
                "UPDATE sections SET end_page=? WHERE section_id=?",
                (page_number, self.current["section_id"]))
            self.memory.db.commit()

    def _reset_fields(self, kind: str) -> list[str]:
        from .inheritance import RANK
        rank = RANK.get(kind, 1)
        stale = []
        for field, rule in (("contract_number", "contract"), ("party_a", "contract"),
                            ("party_b", "contract"), ("contract_title", "contract"),
                            ("work_item", "sub_document"), ("document_code", "sub_document"),
                            ("report_number", "sub_document"), ("letter_number", "sub_document"),
                            ("record_number", "sub_document"),
                            ("quotation_number", "sub_document"),
                            ("certificate_number", "sub_document"),
                            ("drawing_number", "drawing"), ("revision", "drawing")):
            boundary = {"contract": 1, "sub_document": 1, "section": 2,
                        "drawing": 3, "table": 3}.get(rule, 2)
            if boundary < rank or (boundary == rank and kind != rule):
                stale.append(field)
        self.events.append({"page": None, "reset": stale})
        return stale

    def finish(self):
        self._close()
        return self.memory.sections()