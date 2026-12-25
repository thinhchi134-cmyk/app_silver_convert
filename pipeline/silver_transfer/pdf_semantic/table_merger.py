"""Multi-page table merging with evidence-based joining (spec section 14, prompt #5).

Tables are only joined when there is a basis: compatible column structure,
related titles, continuation marks, serial-number (STT) continuity, same
document/section scope and no sign of a new table. Row-to-column relations are
preserved; repeated headers are stripped; every row keeps the page it was read
from; subtotals and grand totals are tagged, never recomputed.

Arithmetic checks (qty × unit-price ≈ amount, data sum ≈ total row) are
computed algorithmically and reported as review flags ONLY — values are never
auto-corrected. Tables with fewer than 3 rows are kept like any other table.
"""
from __future__ import annotations

import json
import re

TOTAL_WORDS = re.compile(r"\b(cộng|cộng\s+dồn|tổng|tổng\s+cộng|subtotal|total|grand\s+total|"
                         r"thành\s+tiền\s+.{0,12}tổng)\b", re.I)
HEADER_WORDS = re.compile(r"\b(stt|số\s+tt|no\.?|mã|code|tên|name|hạng\s+mục|khối\s+lượng|"
                          r"đơn\s+vị|đơn\s-giá|thành\s+tiền|amount|unit|qty|quantity|"
                          r"price|ngày|date|ghi\s+chú|note)\b", re.I)
SERIAL_RE = re.compile(r"^\s*(\d{1,4})\s*$")


def _normalize(cell: str) -> str:
    return re.sub(r"\s+", " ", str(cell)).strip().casefold()


def columns_compatible(a: list, b: list, min_overlap: float = 0.6) -> bool:
    if not a or not b:
        return False
    norm_a = {_normalize(c) for c in a if str(c).strip()}
    norm_b = {_normalize(c) for c in b if str(c).strip()}
    if not norm_a or not norm_b:
        return False
    overlap = len(norm_a & norm_b) / min(len(norm_a), len(norm_b))
    return overlap >= min_overlap or norm_a == norm_b


def looks_like_header(row: list) -> bool:
    text = " ".join(str(cell) for cell in row)
    return bool(HEADER_WORDS.search(text)) and sum(
        len(str(c).strip()) <= 24 for c in row) >= max(2, len(row) - 1)


def classify_row(row: list) -> str:
    text = " ".join(str(cell) for cell in row)
    if TOTAL_WORDS.search(text):
        return "total" if re.search(r"\b(tổng|grand|total\s+total)\b", text, re.I) else "subtotal"
    return "data"


def _row_cells(row) -> list:
    """Rows may be plain lists (per-page) or dicts with page provenance (memory)."""
    return list(row["cells"]) if isinstance(row, dict) else list(row)


def _row_kind(row) -> str:
    return row.get("kind", "data") if isinstance(row, dict) else "data"


def _row_page(row, default: int = 0) -> int:
    return row.get("page", default) if isinstance(row, dict) else default


def _serial(row) -> int | None:
    if not row:
        return None
    match = SERIAL_RE.match(str(row[0]))
    return int(match.group(1)) if match else None


def parse_number(text) -> float | None:
    """Conservative VN/EN number parsing; ambiguous or dirty input → None."""
    s = re.sub(r"[^\d.,-]", "", str(text))
    if not s or s.count("-") > 1:
        return None
    # Uniform thousands separators only (VN "1.234.567", EN "15,000,000,000"):
    # same separator repeated, 3-digit groups, no decimal part. Mixed or
    # irregular separators stay with the conservative branches below.
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s) or \
            re.fullmatch(r"\d{1,3}(?:,\d{3})+", s):
        return float(re.sub(r"[.,]", "", s))
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")   # 1.234,56
        else:
            s = s.replace(",", "")                     # 1,234.56
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3:
            s = s.replace(",", "")                     # 1,234 → thousands
        else:
            s = s.replace(",", ".")                    # 12,5 → decimal
    elif "." in s and s.count(".") == 1:
        whole, frac = s.split(".")
        if len(frac) == 3 and len(whole) <= 3:
            s = s.replace(".", "")                     # 1.234 → thousands (VN)
    try:
        return float(s)
    except ValueError:
        return None


def check_arithmetic(table: dict) -> list[str]:
    """Flag numeric inconsistencies; NEVER correct values (prompt #5)."""
    cells_of = _row_cells
    columns = table.get("columns") or table.get("header") or []
    norm_cols = [_normalize(c) for c in columns]

    def col_index(*needles) -> int | None:
        for i, c in enumerate(norm_cols):
            if any(n in c for n in needles):
                return i
        return None

    qty_i = col_index("khối lượng", "khối", "số lượng", "s luợng", "qty", "quantity", "kl ")
    price_i = col_index("đơn giá", "don gia", "unit price", "price")
    amount_i = col_index("thành tiền", "thanh tien", "amount", "tổng tiền", "tong tien",
                         "total")
    rows = table.get("rows") or []
    issues: list[str] = []
    data_amounts: list[tuple[int, float]] = []
    for row in rows:
        cells = cells_of(row)
        kind = _row_kind(row)
        page = _row_page(row)
        qty = parse_number(cells[qty_i]) if qty_i is not None and qty_i < len(cells) else None
        price = parse_number(cells[price_i]) if price_i is not None and price_i < len(cells) else None
        amount = parse_number(cells[amount_i]) if amount_i is not None and amount_i < len(cells) else None
        if kind == "data" and amount is not None:
            data_amounts.append((page, amount))
        if kind in ("data",) and qty is not None and price is not None and amount is not None:
            expected = qty * price
            tolerance = max(1.0, abs(expected) * 0.01)
            if abs(expected - amount) > tolerance:
                issues.append(f"p{page}: KL×ĐG ≠ thành tiền "
                              f"({qty:g}×{price:g}={expected:g}, ghi {amount:g})")
    totals = [r for r in rows if _row_kind(r) == "total"]
    if totals and data_amounts:
        total_amount = None
        for row in totals:
            cells = cells_of(row)
            if amount_i is not None and amount_i < len(cells):
                total_amount = parse_number(cells[amount_i])
                if total_amount is not None:
                    break
        if total_amount is not None:
            computed = sum(a for _, a in data_amounts)
            tolerance = max(1.0, abs(computed) * 0.01)
            if abs(computed - total_amount) > tolerance:
                issues.append(f"tổng cộng: các hàng cộng lại {computed:g}, "
                              f"trang ghi {total_amount:g}")
    return issues


class TableMerger:
    """Accumulates per-page tables into merged table records.

    The section id is resolved PER TABLE: `observe()` takes the section the
    page currently belongs to, and a table never merges across sections (a
    second contract's BOQ must not absorb the first contract's rows).
    """

    def __init__(self, memory, section_id: str):
        self.memory = memory
        self.section_id = section_id
        self.open_tables = {}   # key -> merged table dict
        self.counter = 0

    def observe(self, page_number: int, tables: list[dict], section_id: str | None = None):
        """Merge the tables detected on one page; returns every open table."""
        section_id = section_id or self.section_id
        for table in tables:
            first_row = (table.get("rows") or [None])[0]
            serial_hint = _serial(first_row) if first_row else None
            target = self._find_target(table, page_number, section_id, serial_hint)
            if target is None:
                self.counter += 1
                target = {
                    "table_id": f"tbl-{self.counter:03d}", "section_id": section_id,
                    "start_page": page_number, "end_page": page_number,
                    "columns": list(table.get("columns", [])),
                    "header": list(table.get("header", [])),
                    "rows": [], "table_kind": table.get("table_kind", ""),
                    "notes": [],
                }
                self.open_tables[target["table_id"]] = target
            target["end_page"] = page_number
            if not target["header"] and table.get("header"):
                target["header"] = list(table["header"])
            if not target["columns"] and table.get("columns"):
                target["columns"] = list(table["columns"])
            rows = [list(row) for row in table.get("rows", [])]
            rows = self._join_fragment(target, rows, page_number)
            header_norm = {_normalize(c) for c in target["header"]}
            for row in rows:
                if header_norm and {_normalize(c) for c in row} == header_norm:
                    continue  # repeated header on continuation page
                target["rows"].append({"page": page_number, "cells": [str(c) for c in row],
                                       "kind": classify_row(row)})
            if table.get("note"):
                target["notes"].append(f"p{page_number}: {table['note']}")
        return list(self.open_tables.values())

    @staticmethod
    def _join_fragment(target: dict, rows: list, page_number: int) -> list:
        """Join a row split across a page break, conservatively.

        Only when the previous page ended with trailing empty cells AND the
        continuation starts with leading empty cells that complete the row to
        the known column count. Anything else is left untouched.
        """
        if not rows or not target["rows"]:
            return rows
        prev = target["rows"][-1]
        if _row_kind(prev) != "data":
            return rows
        prev_cells = prev["cells"]
        trail = 0
        for cell in reversed(prev_cells):
            if str(cell).strip():
                break
            trail += 1
        if trail == 0:
            return rows
        first = [str(c) for c in rows[0]]
        lead = 0
        for cell in first:
            if cell.strip():
                break
            lead += 1
        ncols = len(target["columns"]) or len(target["header"]) or 0
        if not lead or not ncols:
            return rows
        body_prev = prev_cells[:len(prev_cells) - trail]
        body_first = first[lead:]
        if len(body_prev) + len(body_first) == ncols and \
                any(str(c).strip() for c in body_first):
            prev["cells"] = [str(c) for c in body_prev + body_first]
            prev["fragment_merged"] = True
            return rows[1:]
        return rows

    def _cross_section_ok(self, target: dict, table: dict, page_number: int,
                          section_id: str) -> bool:
        """Tables never merge across a document/contract boundary.

        Within one carrier document a BOQ can legitimately run over a clause
        heading, so an explicit continuation mark + adjacent page + compatible
        columns is accepted as join evidence; anything else stays separate.
        """
        if not table.get("is_continuation"):
            return False
        if page_number != target["end_page"] + 1:
            return False
        if not columns_compatible(target["columns"], table.get("columns", [])):
            return False
        for sid in (target["section_id"], section_id):
            section = self.memory.open_section(sid) if sid else None
            if (section or {}).get("kind") == "sub_document":
                return False  # new contract/appendix: hard boundary
        return True

    def _find_target(self, table: dict, page_number: int, section_id: str,
                     serial_hint: int | None = None):
        for target in reversed(list(self.open_tables.values())):
            if page_number - target["end_page"] > 2:
                continue  # continuation must be adjacent
            if target["table_kind"] and table.get("table_kind") and \
                    target["table_kind"].casefold() != table["table_kind"].casefold():
                continue  # different table kind: do not merge
            compatible = columns_compatible(target["columns"], table.get("columns", []))
            if not compatible and target["columns"]:
                continue
            if target["section_id"] != section_id:
                if not self._cross_section_ok(target, table, page_number, section_id):
                    continue
            if serial_hint is not None and target["rows"]:
                last_serial = _serial(target["rows"][-1]["cells"])
                if last_serial is not None and serial_hint == last_serial + 1:
                    return target  # STT continues exactly where the table left off
            explicit = table.get("is_continuation")
            if explicit and compatible:
                return target
            if compatible and not table.get("is_continuation"):
                # Same structure on the very next page with no new title is a
                # continuation; a fresh table normally re-states its header.
                if page_number == target["end_page"] + 1:
                    return target
        return None

    def persist(self):
        for target in self.open_tables.values():
            self.memory.save_table(
                target["table_id"], section_id=target["section_id"],
                start_page=target["start_page"], end_page=target["end_page"],
                columns=target["columns"], header=target["header"],
                rows=[{"page": r["page"], "cells": r["cells"], "kind": r["kind"],
                       **({"fragment_merged": True} if r.get("fragment_merged") else {})}
                      for r in target["rows"]],
                table_kind=target["table_kind"],
                notes="; ".join(target["notes"])[:300],
                status="complete" if target["end_page"] >= target["start_page"] else "partial")
        return list(self.open_tables.values())


def _json_list(value) -> list:
    """Tables read back from memory store lists as JSON strings."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return value if isinstance(value, list) else []


def table_to_text(table: dict, max_rows: int | None = None) -> str:
    """Render a merged table as searchable text preserving row relations.

    No truncation by default (prompt #5: never cut a 150-row table); callers
    may pass max_rows for display-only previews, which then say how many rows
    remain in memory.
    """
    lines = []
    header = _json_list(table.get("header"))
    columns = _json_list(table.get("columns"))
    rows = _json_list(table.get("rows"))
    if header:
        lines.append(" | ".join(str(c) for c in header))
    if columns and not header:
        lines.append(" | ".join(str(c) for c in columns))
    shown = rows if max_rows is None else rows[:max_rows]
    for row in shown:
        cells = _row_cells(row)
        if any(str(c).strip() for c in cells):
            lines.append(" | ".join(str(c) for c in cells))
    if max_rows is not None and len(rows) > max_rows:
        lines.append(f"(còn {len(rows) - max_rows} hàng trong memory)")
    return "\n".join(lines)