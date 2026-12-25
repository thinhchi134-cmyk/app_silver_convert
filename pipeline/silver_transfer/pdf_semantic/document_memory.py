"""Structured Document Memory backed by SQLite.

The VLM never holds the whole document in its context window: every fact,
section, table, entity and cross-reference is persisted here (spec section
10). Facts keep their evidence, source page and verification status forever;
summarisation reads from this store but never deletes from it.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .config import MEMORY_VERSION

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, file_sha TEXT NOT NULL, file_path TEXT NOT NULL,
    page_count INTEGER NOT NULL, version TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS facts (
    fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
    field TEXT NOT NULL, value TEXT, normalized_value TEXT, unit TEXT, currency TEXT,
    source_page INTEGER, source_section TEXT, source_region TEXT, evidence TEXT,
    source_type TEXT DEFAULT 'visual_extraction',
    verification_status TEXT DEFAULT 'pending',
    scope TEXT DEFAULT 'document', scope_id TEXT,
    bbox TEXT,
    related_fact_ids TEXT DEFAULT '[]', created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS facts_field ON facts(field);
CREATE INDEX IF NOT EXISTS facts_scope ON facts(scope, scope_id);
CREATE INDEX IF NOT EXISTS facts_page ON facts(source_page);
CREATE TABLE IF NOT EXISTS pages (
    page_number INTEGER PRIMARY KEY, page_type TEXT, confidence TEXT,
    state TEXT NOT NULL DEFAULT 'PENDING', section_id TEXT,
    summary TEXT, facts_added INTEGER DEFAULT 0, error TEXT, updated REAL);
CREATE TABLE IF NOT EXISTS sections (
    section_id TEXT PRIMARY KEY, kind TEXT, title TEXT,
    start_page INTEGER, end_page INTEGER, category TEXT,
    summary TEXT, status TEXT DEFAULT 'open');
CREATE TABLE IF NOT EXISTS entities (
    entity_id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL, name TEXT NOT NULL, first_seen_page INTEGER,
    UNIQUE(kind, name));
CREATE TABLE IF NOT EXISTS doc_tables (
    table_id TEXT PRIMARY KEY, section_id TEXT, start_page INTEGER, end_page INTEGER,
    columns TEXT, header TEXT, rows TEXT, table_kind TEXT, notes TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS references_ (
    ref_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pattern TEXT NOT NULL, target TEXT NOT NULL, source_page INTEGER,
    resolved_page INTEGER, status TEXT DEFAULT 'pending', note TEXT);
CREATE TABLE IF NOT EXISTS conflicts (
    conflict_id INTEGER PRIMARY KEY AUTOINCREMENT,
    field TEXT, page_a INTEGER, page_b INTEGER, values_json TEXT, status TEXT DEFAULT 'open');
CREATE TABLE IF NOT EXISTS review_queue (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
    page INTEGER, field TEXT, reason TEXT, status TEXT DEFAULT 'open');
"""


class DocumentMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.execute("PRAGMA user_version=" + MEMORY_VERSION.replace("mem-", ""))
        self.doc_id: str | None = None

    def _migrate(self):
        """Add columns introduced after mem-1 without breaking old work dirs."""
        have = {row[1] for row in self.db.execute("PRAGMA table_info(facts)")}
        if "bbox" not in have:
            self.db.execute("ALTER TABLE facts ADD COLUMN bbox TEXT")

    # -- identity -----------------------------------------------------------
    def open_document(self, doc_id: str, file_sha: str, file_path: str, page_count: int):
        row = self.db.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        if row is None:
            self.db.execute("INSERT INTO documents VALUES (?,?,?,?,?)",
                            (doc_id, file_sha, str(file_path), page_count, MEMORY_VERSION))
            self.db.commit()
        elif row["file_sha"] != file_sha:
            # Never mix results from two different versions of a file (spec 22).
            raise ValueError(f"Memory của {file_path} thuộc nội dung khác (sha mismatch); "
                             "dùng thư mục work mới để tránh trộn kết quả.")
        self.doc_id = doc_id

    # -- facts ----------------------------------------------------------------
    def add_fact(self, field: str, value, *, source_page: int, evidence: str = "",
                 source_section: str = "", source_region=None, unit=None, currency=None,
                 normalized_value=None, source_type="visual_extraction",
                 verification_status="pending", scope="document", scope_id=None,
                 related_fact_ids=(), bbox=None) -> int:
        cursor = self.db.execute(
            "INSERT INTO facts (field, value, normalized_value, unit, currency,"
            " source_page, source_section, source_region, evidence, source_type,"
            " verification_status, scope, scope_id, bbox, related_fact_ids, created)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,strftime('%s','now'))",
            (field, None if value is None else str(value), normalized_value, unit,
             currency, source_page, source_section or None,
             json.dumps(source_region) if source_region else None, evidence or None,
             source_type, verification_status, scope, scope_id,
             json.dumps([float(v) for v in bbox]) if bbox else None,
             json.dumps(list(related_fact_ids))))
        self.db.commit()
        return cursor.lastrowid

    def mark_verified(self, fact_id: int, status: str = "verified",
                      verifier: str = ""):
        self.db.execute(
            "UPDATE facts SET verification_status=? WHERE fact_id=?",
            (status if verifier else status, fact_id))
        if verifier:
            self.db.execute(
                "UPDATE facts SET evidence=COALESCE(evidence,'') || ? WHERE fact_id=?",
                (f" [verified_by:{verifier}]", fact_id))
        self.db.commit()

    def facts(self, field: str = None, scope: str = None, scope_id: str = None,
              limit: int | None = 200, verification_status: str = None) -> list[dict]:
        query = "SELECT * FROM facts WHERE 1=1"
        params = []
        if field:
            query += " AND field=?"
            params.append(field)
        if scope:
            query += " AND scope=?"
            params.append(scope)
        if scope_id is not None:
            query += " AND scope_id=?"
            params.append(scope_id)
        if verification_status:
            query += " AND verification_status=?"
            params.append(verification_status)
        query += " ORDER BY fact_id"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        rows = self.db.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    # -- scoped retrieval (prompt #6: never scan the whole fact table per page) --
    CARRIER_SCOPES = ("section", "sub_document", "contract")

    def context_facts(self, carrier: str | None = None,
                      exclude_statuses: tuple = ("rejected", "conflicting",
                                                 "uncertain")) -> list[dict]:
        """Facts visible to the current scope, filtered in SQL.

        Visible = document/page scope (or NULL scope_id, i.e. no carrier yet)
        plus carrier-scoped facts of the CURRENT carrier only. Excluded
        statuses never reach context. This keeps per-page retrieval O(visible
        facts) instead of O(all facts).
        """
        placeholders = ",".join("?" for _ in exclude_statuses)
        query = (f"SELECT * FROM facts WHERE verification_status NOT IN ({placeholders})")
        params = list(exclude_statuses)
        if carrier:
            query += (" AND (scope NOT IN ('section','sub_document','contract')"
                      " OR scope_id IS NULL OR scope_id=?)")
            params.append(carrier)
        else:
            query += (" AND (scope NOT IN ('section','sub_document','contract')"
                      " OR scope_id IS NULL)")
        query += " ORDER BY fact_id"
        return [dict(row) for row in self.db.execute(query, params).fetchall()]

    def facts_near(self, page_number: int, radius: int = 10, limit: int = 10,
                   carrier: str | None = None) -> list[dict]:
        """Most recent facts within ±radius pages, scope-aware (SQL BETWEEN)."""
        query = ("SELECT * FROM facts WHERE source_page BETWEEN ? AND ?")
        params = [page_number - radius, page_number + radius]
        if carrier:
            query += (" AND (scope NOT IN ('section','sub_document','contract')"
                      " OR scope_id IS NULL OR scope_id=?)")
            params.append(carrier)
        else:
            query += (" AND (scope NOT IN ('section','sub_document','contract')"
                      " OR scope_id IS NULL)")
        query += " ORDER BY fact_id DESC LIMIT ?"
        params.append(limit)
        rows = self.db.execute(query, params).fetchall()
        return [dict(row) for row in reversed(rows)]

    def iter_facts(self, field: str = None, scope: str = None, scope_id: str = None,
                   verification_status: str = None):
        """Stream facts in fact_id order without materialising everything at once."""
        query = "SELECT * FROM facts WHERE 1=1"
        params = []
        if field:
            query += " AND field=?"
            params.append(field)
        if scope:
            query += " AND scope=?"
            params.append(scope)
        if scope_id is not None:
            query += " AND scope_id=?"
            params.append(scope_id)
        if verification_status:
            query += " AND verification_status=?"
            params.append(verification_status)
        query += " ORDER BY fact_id"
        cursor = self.db.execute(query, params)
        while True:
            rows = cursor.fetchmany(500)
            if not rows:
                break
            for row in rows:
                yield dict(row)

    def count_facts(self, field: str = None, scope: str = None, scope_id: str = None,
                    verification_status: str = None) -> int:
        query = "SELECT COUNT(*) FROM facts WHERE 1=1"
        params = []
        if field:
            query += " AND field=?"
            params.append(field)
        if scope:
            query += " AND scope=?"
            params.append(scope)
        if scope_id is not None:
            query += " AND scope_id=?"
            params.append(scope_id)
        if verification_status:
            query += " AND verification_status=?"
            params.append(verification_status)
        return self.db.execute(query, params).fetchone()[0]

    def update_fact_status(self, fact_id: int, status: str, *, note: str = ""):
        """Re-state a fact: verified / pending / uncertain / conflicting / rejected."""
        self.db.execute("UPDATE facts SET verification_status=? WHERE fact_id=?",
                        (status, fact_id))
        if note:
            self.db.execute(
                "UPDATE facts SET evidence=COALESCE(evidence,'') || ? WHERE fact_id=?",
                (f" [{note}]", fact_id))
        self.db.commit()

    def latest_fact(self, field: str, scope: str = "document", scope_id: str = None):
        rows = self.facts(field=field, scope=scope, scope_id=scope_id, limit=1)
        if not rows:
            return None
        row = self.db.execute(
            "SELECT * FROM facts WHERE field=? AND scope=? AND scope_id IS ?"
            " ORDER BY fact_id DESC LIMIT 1",
            (field, scope, scope_id)).fetchone()
        return dict(row) if row else rows[0]

    def search_facts(self, needle: str, limit: int = 20) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM facts WHERE field LIKE ? OR value LIKE ? OR evidence LIKE ?"
            " ORDER BY fact_id DESC LIMIT ?",
            (f"%{needle}%", f"%{needle}%", f"%{needle}%", limit)).fetchall()
        return [dict(row) for row in rows]

    def pending_facts_for_page(self, page_number: int, fields: list[str]) -> list[dict]:
        if not fields:
            return []
        marks = ",".join("?" for _ in fields)
        rows = self.db.execute(
            f"SELECT * FROM facts WHERE source_page=? AND verification_status='pending'"
            f" AND field IN ({marks}) ORDER BY fact_id",
            (page_number, *fields)).fetchall()
        return [dict(row) for row in rows]

    def numerical_facts(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM facts WHERE normalized_value GLOB '*[0-9]*'"
            " OR unit IS NOT NULL OR currency IS NOT NULL ORDER BY fact_id").fetchall()
        return [dict(row) for row in rows]

    # -- pages ------------------------------------------------------------------
    def set_page(self, page_number: int, **fields):
        allowed = {k: v for k, v in fields.items()
                   if k in ("page_type", "confidence", "state", "section_id",
                            "summary", "facts_added", "error")}
        self.db.execute("INSERT OR IGNORE INTO pages (page_number) VALUES (?)",
                        (page_number,))
        if allowed:
            assignments = ", ".join(f"{k}=?" for k in allowed)
            self.db.execute(
                f"UPDATE pages SET {assignments}, updated=strftime('%s','now')"
                " WHERE page_number=?",
                (*allowed.values(), page_number))
        self.db.commit()

    def page(self, page_number: int) -> dict | None:
        row = self.db.execute("SELECT * FROM pages WHERE page_number=?",
                              (page_number,)).fetchone()
        return dict(row) if row else None

    def doc_page_count(self) -> int:
        row = self.db.execute("SELECT page_count FROM documents ORDER BY rowid DESC "
                              "LIMIT 1").fetchone()
        return int(row[0]) if row else 0

    def page_coverage(self) -> dict:
        total = self.db.execute("SELECT MAX(page_number) FROM pages").fetchone()[0] or 0
        by_state = dict(self.db.execute(
            "SELECT state, COUNT(*) FROM pages GROUP BY state").fetchall())
        accounted = sum(by_state.values())
        return {"pages_seen": total, "accounted": accounted,
                "unaccounted": max(total - accounted, 0), "by_state": by_state}

    # -- sections ----------------------------------------------------------------
    def add_section(self, section_id: str, kind: str, title: str, start_page: int,
                    end_page: int | None = None, category: str = "", summary: str = ""):
        end_page = start_page if end_page is None else end_page
        self.db.execute(
            "INSERT OR REPLACE INTO sections VALUES (?,?,?,?,?,?,?,?)",
            (section_id, kind, title, start_page, end_page, category, summary, "open"))
        self.db.commit()

    def sections(self) -> list[dict]:
        return [dict(row) for row in self.db.execute(
            "SELECT * FROM sections ORDER BY start_page, section_id")]

    def set_section_category(self, section_id: str, category: str):
        if not category:
            return
        self.db.execute("UPDATE sections SET category=? WHERE section_id=?",
                        (category, section_id))
        self.db.commit()

    def open_section(self, section_id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM sections WHERE section_id=?",
                              (section_id,)).fetchone()
        return dict(row) if row else None

    def close_section(self, section_id: str, summary: str = "", category: str = ""):
        if summary:
            self.db.execute("UPDATE sections SET summary=?, status='closed' WHERE section_id=?",
                            (summary, section_id))
        if category:
            self.db.execute("UPDATE sections SET category=? WHERE section_id=?",
                            (category, section_id))
        self.db.execute("UPDATE sections SET status='closed' WHERE section_id=?",
                        (section_id,))
        self.db.commit()

    # -- entities ---------------------------------------------------------------
    def add_entity(self, kind: str, name: str, page: int) -> bool:
        try:
            self.db.execute("INSERT INTO entities (kind, name, first_seen_page) VALUES (?,?,?)",
                            (kind, name, page))
            self.db.commit()
            return True
        except sqlite3.IntegrityError:
            return False

    def entities(self, kind: str = None) -> list[dict]:
        if kind:
            rows = self.db.execute("SELECT * FROM entities WHERE kind=? ORDER BY entity_id",
                                   (kind,)).fetchall()
        else:
            rows = self.db.execute("SELECT * FROM entities ORDER BY entity_id").fetchall()
        return [dict(row) for row in rows]

    # -- tables ---------------------------------------------------------------------
    def save_table(self, table_id: str, *, section_id: str, start_page: int, end_page: int,
                   columns: list, header: list, rows: list, table_kind: str = "",
                   notes: str = "", status: str = "complete"):
        self.db.execute("INSERT OR REPLACE INTO doc_tables VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (table_id, section_id, start_page, end_page,
                         json.dumps(columns, ensure_ascii=False),
                         json.dumps(header, ensure_ascii=False),
                         json.dumps(rows, ensure_ascii=False), table_kind, notes, status))
        self.db.commit()

    def tables(self) -> list[dict]:
        return [dict(row) for row in self.db.execute(
            "SELECT * FROM doc_tables ORDER BY start_page, table_id")]

    # -- references / conflicts / review ------------------------------------------------
    def add_reference(self, pattern: str, target: str, source_page: int,
                      resolved_page=None, status="pending", note="") -> int:
        cursor = self.db.execute(
            "INSERT INTO references_ (pattern, target, source_page, resolved_page, status, note)"
            " VALUES (?,?,?,?,?,?)", (pattern, target, source_page, resolved_page,
                                      status, note))
        self.db.commit()
        return cursor.lastrowid

    def references(self, status: str = None) -> list[dict]:
        if status:
            rows = self.db.execute("SELECT * FROM references_ WHERE status=?",
                                   (status,)).fetchall()
        else:
            rows = self.db.execute("SELECT * FROM references_").fetchall()
        return [dict(row) for row in rows]

    def resolve_reference(self, ref_id: int, page: int, status="resolved", note=""):
        self.db.execute("UPDATE references_ SET resolved_page=?, status=?, note=? WHERE ref_id=?",
                        (page, status, note, ref_id))
        self.db.commit()

    def add_conflict(self, field: str, page_a: int, page_b: int, values):
        self.db.execute(
            "INSERT INTO conflicts (field, page_a, page_b, values_json) VALUES (?,?,?,?)",
            (field, page_a, page_b, json.dumps(values, ensure_ascii=False)))
        self.db.commit()

    def conflicts(self) -> list[dict]:
        return [dict(row) for row in self.db.execute("SELECT * FROM conflicts")]

    def add_review(self, page, field, reason):
        self.db.execute("INSERT INTO review_queue (page, field, reason) VALUES (?,?,?)",
                        (page, field, reason))
        self.db.commit()

    def review_items(self, status="open") -> list[dict]:
        rows = self.db.execute("SELECT * FROM review_queue WHERE status=?",
                               (status,)).fetchall()
        return [dict(row) for row in rows]

    # -- context assembly -------------------------------------------------------------
    def identity_snapshot(self, fields: list[str]) -> dict:
        """Latest confirmed value for document-scope identity fields."""
        snapshot = {}
        for field in fields:
            fact = self.latest_fact(field, scope="document")
            if fact and fact["value"] is not None:
                snapshot[field] = fact["value"]
        return snapshot

    def close(self):
        self.db.close()