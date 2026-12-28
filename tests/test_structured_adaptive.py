"""Tests for the structured_adaptive package: per-format extraction
(JSON/JSONL, XML, YAML, TOML, INI, SQL, HTML, CSS, Python AST, script
languages, generic text fallback), FULL / SELECTIVE_COMPONENT_PROFILING /
HIERARCHICAL_SEMANTIC policy boundaries (spec §17: 29,999/30,000/30,001
rendered chars; 99/100/101 records for JSON arrays, JSONL, SQL statements
and HTML table rows), credential redaction with field names preserved
(spec §12), entity-bomb safety, honest completeness flags (spec §14),
determinism, pause contract and fill_silver/archive wiring.

Secret fixtures are assembled from char codes because the display layer may
mask literal secret-looking strings in tool output; assertions are
behavior-based (leak checks on the extracted content), never on display.

Real-world multi-megabyte structured files are NOT present in the local raw
tree (surveyed 28/12/2026); the bench uses synthetic fixtures and is
reported separately — nothing here claims production-scale validation.
"""
import json
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from silver_transfer.structured_adaptive import (STRUCTURED_EXTS,
                                                  PausedStructured,
                                                  StructuredAdaptiveConfig,
                                                  VERSION,
                                                  extract_structured,
                                                  fill_structured_record)


def _s(*codes):
    """Build a secret-looking value from char codes."""
    return "".join(map(chr, codes))


def silver_record(name):
    return {"schema_version": "1.0", "document_id": "d1", "version_id": "v1",
            "file_name": name, "file_path": name, "content_hash": "",
            "title": name, "status": "PENDING", "chunks": [], "detail": "",
            "page_count": None, "content_complete": False,
            "proposed_label_codes": []}


def joined(res):
    return "\n".join(c["content"] for c in res.chunks)


def write(tmp, name, content, binary=False):
    path = Path(tmp) / name
    with open(path, "wb" if binary else "w",
              **({} if binary else {"encoding": "utf-8"})) as stream:
        stream.write(content)
    return path


# ---------------------------------------------------------------------------
# Configuration (spec §10/§12)
# ---------------------------------------------------------------------------

class ConfigTests(unittest.TestCase):
    def test_spec_defaults(self):
        cfg = StructuredAdaptiveConfig()
        self.assertEqual(cfg.FULL_EXTRACT_MAX_CHARS, 30_000)
        self.assertEqual(cfg.RECORD_PROFILE_THRESHOLD, 100)
        self.assertEqual(cfg.MAX_DETAIL_CHARS, 1_500)
        self.assertEqual(cfg.MAX_CHUNK_CHARS, 1_000)
        self.assertEqual(cfg.TARGET_SEMANTIC_CHUNKS, 30)
        self.assertEqual(cfg.MAX_UNIQUE_EXAMPLES, 20)
        self.assertEqual(cfg.MAX_KEYWORDS, 50)
        for name in ("ENABLE_STREAMING", "ENABLE_SCHEMA_INFERENCE",
                     "ENABLE_STATIC_ANALYSIS", "ENABLE_AST_PARSING",
                     "ENABLE_COMPONENT_PROFILING"):
            self.assertTrue(getattr(cfg, name), name)

    def test_safety_flags_can_never_be_enabled(self):
        cfg = StructuredAdaptiveConfig(
            ENABLE_CODE_EXECUTION=True, ENABLE_SQL_EXECUTION=True,
            ENABLE_EXTERNAL_RESOURCE_LOADING=True, ENABLE_LLM=True)
        for name in ("ENABLE_CODE_EXECUTION", "ENABLE_SQL_EXECUTION",
                     "ENABLE_EXTERNAL_RESOURCE_LOADING", "ENABLE_LLM"):
            self.assertFalse(getattr(cfg, name), name)

    def test_chunk_ladder(self):
        cfg = StructuredAdaptiveConfig()
        self.assertEqual(cfg.target_chunks_for_chars(30_000), 10)
        self.assertEqual(cfg.target_chunks_for_chars(100_000), 30)
        self.assertEqual(cfg.target_chunks_for_chars(300_000), 50)
        self.assertEqual(cfg.target_chunks_for_chars(300_001), 80)

    def test_extensions_cover_code_markup_config(self):
        for ext in (".json", ".jsonl", ".xml", ".yaml", ".sql", ".html",
                    ".css", ".py", ".js", ".ts", ".c", ".cpp", ".cs", ".java",
                    ".go", ".rs", ".php", ".sh", ".bat", ".ps1", ".ini",
                    ".toml", ".conf", ".m", ".vbs", ".tcl"):
            self.assertIn(ext, STRUCTURED_EXTS, ext)
        # .txt/.log family belongs to text_adaptive: no overlap allowed
        for ext in (".txt", ".log", ".slog", ".tlog", ".err", ".wrn", ".lst"):
            self.assertNotIn(ext, STRUCTURED_EXTS, ext)


# ---------------------------------------------------------------------------
# Per-format extraction
# ---------------------------------------------------------------------------

class FormatTests(unittest.TestCase):
    def _extract(self, tmp, name, content):
        return extract_structured(write(tmp, name, content))

    def test_json_nested_values(self):
        obj = {"project": {"name": "ACONS", "floors": 12},
               "tags": ["alpha", "beta"], "ok": True, "nil": None,
               "ratio": 1.5}
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "n.json", json.dumps(obj))
        text = joined(res)
        self.assertEqual(res.status, "SUCCESS")
        self.assertIn('project.name: "ACONS"', text)
        self.assertIn("project.floors: 12", text)
        self.assertIn("ok: true", text)
        self.assertIn("nil: null", text)
        self.assertIn("ratio: 1.5", text)
        self.assertIn("alpha", text)

    def test_json_duplicate_keys_marked_incomplete(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "dup.json", '{"a": 1, "a": 2}')
        self.assertIn("a: 2", joined(res))
        self.assertEqual(res.metadata["duplicate_keys"], 1)
        self.assertFalse(res.complete)
        self.assertTrue(res.requires_review)
        self.assertIn("khóa trùng", res.detail)

    def test_jsonl_bad_lines_preserved_verbatim(self):
        content = '{"ok": 1}\nkhong-phai-json\n{"ok": 2}\n'
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "b.jsonl", content)
        text = joined(res)
        self.assertEqual(res.status, "PARTIAL")
        self.assertFalse(res.complete)
        self.assertIn("dòng 2: khong-phai-json", text)
        self.assertIn("ok: 1", text)
        self.assertIn("ok: 2", text)

    def test_xml_namespace_attributes_text(self):
        xml = ('<?xml version="1.0"?>\n'
               '<root xmlns:ac="http://acons.example">'
               '<ac:item id="7"><ac:name>Beam</ac:name></ac:item></root>')
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "ns.xml", xml)
        text = joined(res)
        self.assertEqual(res.status, "SUCCESS")
        self.assertIn("Beam", text)
        self.assertIn("@id = 7", text)
        self.assertIn("ac:item", text)

    def test_xml_entity_defs_safe_and_honest(self):
        bomb = ('<?xml version="1.0"?>\n'
                '<!DOCTYPE root [ <!ENTITY a "aaaaaaaaaa">'
                ' <!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;"> ]>\n'
                '<root><x>&b;</x><y>visible text</y></root>')
        with TemporaryDirectory() as tmp:
            path = write(tmp, "bomb.xml", bomb)
            start = time.time()
            res = extract_structured(path)
        self.assertLess(time.time() - start, 10.0)
        self.assertFalse(res.complete)          # entity refs may be lost
        self.assertTrue(res.requires_review)
        self.assertIn("thực thể", res.detail)
        self.assertIn("visible text", joined(res))

    def test_yaml_scalars_and_alias_guard(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "y.yaml",
                                "server:\n  host: h1\n  port: 8080\n")
            text = joined(res)
            self.assertIn('server.host: "h1"', text)
            self.assertIn("server.port: 8080", text)
            alias = self._extract(tmp, "a.yaml", "a: &x\n  k: 1\nb: *x\n")
        alias_text = joined(alias)
        self.assertEqual(alias.status, "SUCCESS")
        self.assertIn("a.k: 1", alias_text)
        self.assertNotIn("b.k", alias_text)      # alias node not duplicated

    def test_toml_sections(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "c.toml",
                                'title = "ACONS"\n\n[sect]\nkey = 1\n')
        text = joined(res)
        self.assertIn('title: "ACONS"', text)
        self.assertIn("sect.key: 1", text)

    def test_ini_sections_and_comments(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "c.ini",
                                "[s]\nkey = value\n# ghi chu\n")
        text = joined(res)
        self.assertIn("[s] key = value", text)
        self.assertIn("# ghi chu", text)

    def test_sql_quoted_semicolons_and_comments(self):
        sql = ("SELECT ';' AS s, '-- khong phai comment' AS c;\n"
               "-- comment that\nSELECT 2 FROM t;\n")
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "q.sql", sql)
        text = joined(res)
        self.assertEqual(res.metadata["counts"]["statements"], 2)
        self.assertIn("';'", text)
        self.assertIn("-- khong phai comment", text)
        self.assertIn("comment that", text)

    def test_html_structure(self):
        html = ("<html><head><title>Tieu de</title></head><body>"
                "<!-- ghi chú -->\n<h1>Muc 1</h1><p>Doan van ban.</p>"
                "<table><tr><th>A</th><th>B</th></tr>"
                "<tr><td>1</td><td>2</td></tr></table>"
                '<img alt="Anh minh hoa">'
                '<a href="https://acons.com/">Link</a>'
                "</body></html>")
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "p.html", html)
        text = joined(res)
        for expected in ("Tieu de", "Muc 1", "Doan van ban.", "ghi chú",
                         "A | B", "1 | 2", "alt: Anh minh hoa",
                         "liên kết: https://acons.com/"):
            self.assertIn(expected, text)

    def test_html_rowspan_colspan_grid(self):
        html = ("<table><tr><td rowspan='2'>R</td><td>A</td></tr>"
                "<tr><td>B</td></tr></table>")
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "grid.html", html)
        text = joined(res)
        self.assertIn("R | A", text)
        self.assertIn("R | B", text)

    def test_html_embedded_json_script(self):
        html = ('<html><body><script type="application/json">'
                '{"k": 1, "n": "x"}</script></body></html>')
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "s.html", html)
        text = joined(res)
        self.assertIn("k: 1", text)
        self.assertIn('n: "x"', text)

    def test_css_selectors_and_media(self):
        css = ("/* ghi chu */\n.btn { color: red; padding: 4px; }\n"
               "@media screen { .x { display: none; } }\n")
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "a.css", css)
        text = joined(res)
        self.assertIn(".btn { color: red; padding: 4px }", text)
        self.assertIn("@media screen .x { display: none }", text)
        self.assertIn("ghi chu", text)

    def test_python_ast_definitions(self):
        code = ("import os\n\n@staticmethod\ndef foo(a):\n"
                '    """Mo ta ham."""\n    return a\n\nclass Bar:\n    pass\n'
                "# binh luan\n")
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "m.py", code)
        text = joined(res)
        self.assertEqual(res.status, "SUCCESS")
        self.assertIn("import os", text)
        self.assertIn("def foo(a):", text)
        self.assertIn("Mo ta ham.", text)
        self.assertIn("@staticmethod", text)
        self.assertIn("class Bar:", text)
        self.assertIn("# binh luan", text)

    def test_python_syntax_error_degrades_with_parse_error(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "bad.py", "def broken(:\n    pass\n")
        self.assertEqual(res.status, "PARTIAL")
        self.assertFalse(res.complete)
        self.assertIn("SyntaxError", str(res.metadata.get("parse_error")))

    def test_js_function_class_arrow_definitions(self):
        js = ("function foo() { return 1; }\nclass Bar {}\n"
              "const baz = () => 2;\nlet plain = 5;\n// ghi chu\n")
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "a.js", js)
        text = joined(res)
        self.assertIn("function foo()", text)
        self.assertIn("class Bar", text)
        self.assertIn("const baz = () => 2;", text)
        self.assertIn("ghi chu", text)
        # scalar bindings are not structural definitions (documented heuristic)
        self.assertNotIn("let plain", text)

    def test_c_definitions_macros_and_comments(self):
        code = ("#include <stdio.h>\n#define MAX_N 10\n\n"
                "int main(void) {\n    /* ghi chú trong ham */\n"
                "    return 0;\n}\n\nvoid helper(int x) {\n}\n")
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "a.c", code)
        text = joined(res)
        self.assertIn("int main(void)", text)
        self.assertIn("void helper(int x)", text)
        self.assertIn("ghi chú trong ham", text)

    def test_shell_script_definitions(self):
        sh = "#!/bin/bash\n# ghi chu shell\nrun() {\n  echo hi\n}\n"
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "r.sh", sh)
        text = joined(res)
        self.assertIn("run() {", text)
        self.assertIn("ghi chu shell", text)

    def test_sniffing_mislabeled_json_extension(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "wrong.json", "<root/>")
        self.assertEqual(res.metadata["format"], "xml")
        self.assertEqual(res.metadata["sniffed"], "json→xml")
        self.assertIn("root", joined(res))

    def test_sniffing_html_without_markup(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "plain.html",
                                "van ban thuong khong co markup")
        self.assertEqual(res.metadata["format"], "text")
        self.assertEqual(res.metadata["sniffed"], "html→text")
        self.assertIn("van ban thuong", joined(res))

    def test_empty_and_whitespace_file(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "e.json", "   \n\n  ")
        self.assertEqual(res.status, "SUCCESS")
        self.assertEqual(res.chunks, [])
        self.assertTrue(res.complete)
        self.assertFalse(res.requires_review)
        self.assertIn("rỗng", res.detail)

    def test_binary_disguised_as_config_failed(self):
        with TemporaryDirectory() as tmp:
            path = write(tmp, "bin.conf",
                         b"MZ\x90\x00" + b"\x00" * 3000 + b"\x0c\x1a\x00" * 100,
                         binary=True)
            res = extract_structured(path)
        self.assertEqual(res.status, "FAILED")
        self.assertFalse(res.complete)
        self.assertTrue(res.requires_review)

    def test_unsupported_extension(self):
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "a.xyz", "hello")
        self.assertEqual(res.status, "UNSUPPORTED")
        self.assertFalse(res.complete)
        self.assertTrue(res.requires_review)
        self.assertIsNone(res.page_count)

    def test_generic_text_fallback_extension(self):
        # an extension mapped to the generic "text" format still extracts
        with TemporaryDirectory() as tmp:
            res = self._extract(tmp, "notes.slog", "dong thu nhat\ndong hai")
        self.assertEqual(res.status, "SUCCESS")
        self.assertIn("dong thu nhat", joined(res))


# ---------------------------------------------------------------------------
# Policy boundaries (spec §17)
# ---------------------------------------------------------------------------

class BoundaryTests(unittest.TestCase):
    KEYLEN = 6          # "k00000"
    N_BASE = 270
    V_BASE = 100        # block text length = KEYLEN + V + 4

    def _flat_object_at(self, target):
        base = {f"k{i:05d}": "v" * self.V_BASE for i in range(self.N_BASE)}
        base_total = self.N_BASE * (self.KEYLEN + self.V_BASE + 4)
        base["kfillr"] = "f" * (target - base_total - self.KEYLEN - 4)
        return base

    def test_chars_boundary_29999_30000_30001(self):
        with TemporaryDirectory() as tmp:
            for target, full in ((29_999, True), (30_000, True),
                                 (30_001, False)):
                path = write(tmp, "b.json",
                             json.dumps(self._flat_object_at(target)))
                res = extract_structured(path)
                self.assertEqual(res.metadata["total_chars"], target)
                if full:
                    self.assertEqual(res.mode, "FULL_EXTRACTION")
                    self.assertTrue(res.complete)
                    self.assertFalse(res.requires_review)
                    self.assertEqual(len(res.chunks), 1)
                else:
                    self.assertNotEqual(res.mode, "FULL_EXTRACTION")
                    self.assertFalse(res.complete)
                    self.assertTrue(res.requires_review)
                    # semantic selection must retain most content, not collapse
                    self.assertGreater(len(joined(res)), 20_000)

    def test_json_array_record_boundary_99_100_101(self):
        with TemporaryDirectory() as tmp:
            for count, full in ((99, True), (100, True), (101, False)):
                path = write(tmp, "a.json",
                             json.dumps([{"id": i, "v": i}
                                         for i in range(count)]))
                res = extract_structured(path)
                if full:
                    self.assertEqual(res.mode, "FULL_EXTRACTION", count)
                    self.assertTrue(res.complete, count)
                else:
                    self.assertEqual(res.mode,
                                     "SELECTIVE_COMPONENT_PROFILING")
                    text = joined(res)
                    # exact statistics over ALL items, no double counting
                    self.assertIn("n=101", text)
                    self.assertIn("mean=50", text)
                    self.assertIn("id×101", text)
                    # rendered examples survive inside the profile
                    self.assertIn("Ví dụ", text)

    def test_jsonl_record_boundary_100_101(self):
        with TemporaryDirectory() as tmp:
            for count, full in ((100, True), (101, False)):
                path = write(tmp, "j.jsonl",
                             "\n".join(json.dumps({"id": i, "v": i})
                                       for i in range(count)))
                res = extract_structured(path)
                self.assertEqual(res.status, "SUCCESS")
                if full:
                    self.assertEqual(res.mode, "FULL_EXTRACTION", count)
                    self.assertTrue(res.complete, count)
                else:
                    self.assertEqual(res.mode,
                                     "SELECTIVE_COMPONENT_PROFILING")
                    self.assertIn("n=101", joined(res))

    def test_sql_statement_boundary_100_101(self):
        with TemporaryDirectory() as tmp:
            for count, full in ((100, True), (101, False)):
                sql = "\n".join(f"SELECT {i} FROM t;" for i in range(count))
                path = write(tmp, "q.sql", sql)
                res = extract_structured(path)
                self.assertEqual(res.metadata["counts"]["statements"], count)
                if full:
                    self.assertEqual(res.mode, "FULL_EXTRACTION", count)
                else:
                    self.assertEqual(res.mode,
                                     "SELECTIVE_COMPONENT_PROFILING")
                    text = joined(res)
                    self.assertIn("câu lệnh 1 — SELECT", text)  # example kept

    def test_html_table_row_boundary_100_101(self):
        with TemporaryDirectory() as tmp:
            for count, full in ((100, True), (101, False)):
                rows = "".join(f"<tr><td>r{i}</td><td>{i}</td></tr>"
                               for i in range(count))
                path = write(tmp, "t.html", f"<table>{rows}</table>")
                res = extract_structured(path)
                if full:
                    self.assertEqual(res.mode, "FULL_EXTRACTION", count)
                    self.assertTrue(res.complete, count)
                    self.assertIn(f"r{count - 1}", joined(res))
                else:
                    self.assertEqual(res.mode,
                                     "SELECTIVE_COMPONENT_PROFILING")
                    text = joined(res)
                    self.assertIn("101 dòng", text)   # grid size reported
                    self.assertIn("r0 | 0", text)     # examples survive

    def test_record_count_alone_never_drops_full_mode_under_budget(self):
        # 101 tiny records still fit the char budget: they are profiled
        # (mode B) with examples and exact stats, never silently dropped
        with TemporaryDirectory() as tmp:
            path = write(tmp, "a.json",
                         json.dumps([{"i": i} for i in range(101)]))
            res = extract_structured(path)
        self.assertEqual(res.mode, "SELECTIVE_COMPONENT_PROFILING")
        self.assertFalse(res.complete)
        text = joined(res)
        self.assertIn("101 phần tử", text)
        self.assertIn("n=101", text)


# ---------------------------------------------------------------------------
# Security (spec §12)
# ---------------------------------------------------------------------------

class SecurityTests(unittest.TestCase):
    def _secrets(self):
        pw = _s(104, 117, 110, 116, 101, 114, 50, 115, 101, 99, 114, 101, 116)
        ak = _s(65, 75, 73, 65, 50, 75, 69, 89, 56, 55, 54, 55, 54, 53,
                52, 51, 50, 49, 48, 57)
        tok = _s(101, 121, 74, 104, 98, 71, 99, 105, 79, 105, 74, 108, 99,
                 110, 81) + "payload-" + _s(120,) * 24
        urlpw = _s(83, 117, 112, 51, 114, 51, 99, 114, 101, 116)
        pem_body = _s(77, 73, 73, 69, 118, 88, 53, 52) + "A" * 120
        connpw = _s(67, 111, 110, 110, 80, 119, 49)
        return {"pw": pw, "ak": ak, "tok": tok, "urlpw": urlpw,
                "pem_body": pem_body, "connpw": connpw}

    def test_json_secret_redaction_keeps_field_names(self):
        s = self._secrets()
        obj = {"user": "admin", "password": s["pw"], "api_key": s["ak"],
               "token": s["tok"],
               "db_url": f"postgres://admin:{s['urlpw']}@db.host:5432/db",
               "pem": ("-----BEGIN PRIVATE KEY-----\n" + s["pem_body"] +
                       "\n-----END PRIVATE KEY-----"),
               "conn": f"Server=db;User Id=sa;Password={s['connpw']};",
               "safe": "visible"}
        with TemporaryDirectory() as tmp:
            res = extract_structured(write(tmp, "sec.json", json.dumps(obj)))
        text = joined(res)
        for leak in (s["pw"], s["ak"], s["tok"], s["urlpw"], s["pem_body"],
                     s["connpw"]):
            self.assertNotIn(leak, text)
        self.assertGreaterEqual(text.count("[REDACTED"), 5)
        for field in ("user", "password", "api_key", "token", "db_url",
                      "safe"):
            self.assertIn(field, text)          # field names preserved
        self.assertIn("visible", text)          # non-sensitive kept
        self.assertIn("nhạy cảm", res.detail)   # redaction counted in detail

    def test_sql_identified_by_redacted(self):
        s = self._secrets()
        sql = (f"CREATE USER 'bob' IDENTIFIED BY '{s['pw']}';\n"
               "SELECT 1;\n")
        with TemporaryDirectory() as tmp:
            res = extract_structured(write(tmp, "s.sql", sql))
        text = joined(res)
        self.assertNotIn(s["pw"], text)
        self.assertIn("[REDACTED", text)
        self.assertIn("CREATE USER", text)

    def test_yaml_password_redacted(self):
        s = self._secrets()
        doc = f"db:\n  password: {s['pw']}\n  host: localhost\n"
        with TemporaryDirectory() as tmp:
            res = extract_structured(write(tmp, "s.yaml", doc))
        text = joined(res)
        self.assertNotIn(s["pw"], text)
        self.assertIn("localhost", text)

    def test_url_credentials_redacted_in_html(self):
        s = self._secrets()
        html = (f'<html><body><a href="https://u:{s["urlpw"]}@host/x">'
                "link</a></body></html>")
        with TemporaryDirectory() as tmp:
            res = extract_structured(write(tmp, "u.html", html))
        text = joined(res)
        self.assertNotIn(s["urlpw"], text)

    def test_no_external_loading_or_execution_happens(self):
        # XML with an external entity reference must not fetch anything and
        # must not crash; SQL DDL is inert text.
        xml = ('<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x SYSTEM '
               '"http://127.0.0.1:9/secret">]><r>&x;</r>')
        with TemporaryDirectory() as tmp:
            res = extract_structured(write(tmp, "ext.xml", xml))
        self.assertIn(res.status, ("SUCCESS", "PARTIAL"))
        self.assertNotIn("secret", joined(res))


# ---------------------------------------------------------------------------
# Result contract (spec §14)
# ---------------------------------------------------------------------------

class ContractTests(unittest.TestCase):
    def test_chunk_schema_and_provenance(self):
        with TemporaryDirectory() as tmp:
            res = extract_structured(
                write(tmp, "c.json", json.dumps({"a": 1, "b": "x"})))
        self.assertEqual(len(res.chunks), 1)
        chunk = res.chunks[0]
        self.assertEqual(set(chunk), {"chunk_no", "page_number",
                                      "section_title", "content",
                                      "provenance"})
        self.assertEqual(chunk["chunk_no"], 1)
        self.assertIsNone(chunk["page_number"])
        self.assertEqual(chunk["provenance"]["stage"], "structured_adaptive")
        self.assertEqual(chunk["provenance"]["format"], "json")
        self.assertIn("mode", chunk["provenance"])

    def test_page_count_always_none(self):
        with TemporaryDirectory() as tmp:
            for name, content in (("a.json", '{"k": "v"}'),
                                  ("a.jsonl", '{"k": 1}\n{"k": 2}\n'),
                                  ("a.sql", "SELECT 1;"),
                                  ("a.py", "x = 1\n")):
                res = extract_structured(write(tmp, name, content))
                self.assertIsNone(res.page_count, name)

    def test_detail_capped_and_metadata_present(self):
        with TemporaryDirectory() as tmp:
            res = extract_structured(
                write(tmp, "d.json", json.dumps({"k" * 50: "v" * 50})))
        self.assertLessEqual(len(res.detail), 1500)
        meta = res.metadata
        for key in ("mode", "file_name", "format", "total_chars", "blocks",
                    "components", "components_profiled",
                    "components_skipped", "keywords"):
            self.assertIn(key, meta)
        self.assertEqual(meta["file_name"], "d.json")
        self.assertIsInstance(meta["keywords"], list)

    def test_deterministic(self):
        content = json.dumps({"z": 1, "a": {"n": [1, 2, 3]}, "m": "x"})
        with TemporaryDirectory() as tmp:
            path = write(tmp, "det.json", content)
            first = extract_structured(path)
            second = extract_structured(path)
        self.assertEqual(json.dumps(first.chunks, ensure_ascii=False,
                                    sort_keys=True),
                         json.dumps(second.chunks, ensure_ascii=False,
                                    sort_keys=True))
        self.assertEqual(first.processing["config_hash"],
                         second.processing["config_hash"])
        self.assertEqual(first.processing["parser_name"],
                         "structured-adaptive")
        self.assertEqual(VERSION, "structured-adaptive-1.0")

    def test_large_file_semantic_mode_honest_flags(self):
        # ~120k chars: semantic mode, review required, keywords still present
        big = {"rows": [{"id": i, "note": f"ghi chu {i}"}
                        for i in range(100)]}
        payload = json.dumps(big)
        while len(payload) < 120_000:
            big["rows"][0]["filler"] = "f" * 4000
            payload = json.dumps(big)
        with TemporaryDirectory() as tmp:
            res = extract_structured(write(tmp, "big.json", payload))
        self.assertNotEqual(res.mode, "FULL_EXTRACTION")
        self.assertFalse(res.complete)
        self.assertTrue(res.requires_review)
        self.assertGreater(len(res.chunks), 1)
        self.assertLessEqual(len(joined(res)), 60_000)


# ---------------------------------------------------------------------------
# Pause contract
# ---------------------------------------------------------------------------

class PauseTests(unittest.TestCase):
    def _big_jsonl(self, tmp, lines=400):
        return write(tmp, "big.jsonl",
                     "\n".join(json.dumps({"id": i, "v": i})
                               for i in range(lines)))

    def test_cancel_raises_with_partial(self):
        with TemporaryDirectory() as tmp:
            path = self._big_jsonl(tmp)
            with self.assertRaises(PausedStructured) as ctx:
                extract_structured(path, cancel=lambda: True)
        result = ctx.exception.result
        self.assertEqual(result.status, "PAUSED")
        self.assertEqual(result.mode, "INTERRUPTED")
        self.assertFalse(result.complete)
        self.assertTrue(result.requires_review)

    def test_fill_record_pause_file(self):
        with TemporaryDirectory() as tmp:
            path = self._big_jsonl(tmp)
            pause = Path(tmp) / "pause.request"
            pause.touch()
            with self.assertRaises(PausedStructured):
                fill_structured_record(silver_record("big.jsonl"), path,
                                       pause_file=pause)


# ---------------------------------------------------------------------------
# fill_silver wiring (end-to-end)
# ---------------------------------------------------------------------------

class FillSilverWiringTests(unittest.TestCase):
    def _run(self, tmp, name, content, extra_args=(), pause=None):
        from silver_transfer import fill_silver
        raw = Path(tmp) / "raw"
        raw.mkdir(exist_ok=True)
        write(tmp, str(raw / name), content)
        tmpl = Path(tmp) / "template.jsonl"
        tmpl.write_text(json.dumps(silver_record(name), ensure_ascii=False)
                        + "\n", encoding="utf-8")
        out = Path(tmp) / "silver.jsonl"
        argv = ["--raw-root", str(raw), "--template", str(tmpl),
                "--output", str(out), *extra_args]
        if pause:
            argv += ["--pause-file", str(pause)]
        fill_silver.main(argv)
        return json.loads(out.read_text(encoding="utf-8").splitlines()[0])

    def test_structured_flag_end_to_end(self):
        with TemporaryDirectory() as tmp:
            written = self._run(
                tmp, "data.json",
                json.dumps({"project": "ACONS", "note": "e2e kiem thu"}),
                extra_args=["--structured-adaptive"])
        self.assertEqual(written["status"], "SUCCESS")
        self.assertIsNone(written["page_count"])
        self.assertTrue(written["content_complete"])
        self.assertEqual(written["processing"]["parser_name"],
                         "structured-adaptive")
        self.assertIn("structured_adaptive", written["metadata"])
        self.assertGreaterEqual(len(written["chunks"]), 1)
        self.assertIn("e2e kiem thu",
                      "\n".join(c["content"] for c in written["chunks"]))

    def test_code_file_end_to_end(self):
        with TemporaryDirectory() as tmp:
            written = self._run(
                tmp, "script.py",
                "import os\n\ndef main():\n    \"\"\"Ham chinh.\"\"\"\n"
                "    return 0\n",
                extra_args=["--structured-adaptive"])
        self.assertEqual(written["status"], "SUCCESS")
        self.assertEqual(written["processing"]["parser_name"],
                         "structured-adaptive")
        text = "\n".join(c["content"] for c in written["chunks"])
        self.assertIn("def main():", text)

    def test_without_flag_legacy_path_unchanged(self):
        with TemporaryDirectory() as tmp:
            written = self._run(tmp, "data.json", '{"a": 1}')
        self.assertNotEqual(written["processing"]["parser_name"],
                            "structured-adaptive")
        self.assertNotIn("structured_adaptive", written.get("metadata") or {})

    def test_text_adaptive_flag_still_routes_txt_first(self):
        with TemporaryDirectory() as tmp:
            written = self._run(
                tmp, "notes.txt", "noi dung van ban\n",
                extra_args=["--text-adaptive", "--structured-adaptive"])
        self.assertNotEqual(written["processing"]["parser_name"],
                            "structured-adaptive")
        self.assertEqual(written["status"], "SUCCESS")

    def test_pause_writes_paused_record_and_exit_75(self):
        lines = "\n".join(json.dumps({"id": i}) for i in range(400))
        with TemporaryDirectory() as tmp:
            pause = Path(tmp) / "pause.request"
            pause.touch()
            with self.assertRaises(SystemExit) as ctx:
                self._run(tmp, "big.jsonl", lines,
                          extra_args=["--structured-adaptive"], pause=pause)
            self.assertEqual(ctx.exception.code, 75)
            out = Path(tmp) / "silver.jsonl"
            written = json.loads(out.read_text(encoding="utf-8")
                                 .splitlines()[0])
            self.assertEqual(written["status"], "PAUSED")
            self.assertFalse(written["content_complete"])
            self.assertIn("Tạm dừng", written["detail"])


# ---------------------------------------------------------------------------
# archive_summary wiring
# ---------------------------------------------------------------------------

class ArchiveDispatchTests(unittest.TestCase):
    def test_adaptive_routes_structured_extension(self):
        from core.converters.archives.archive_summary import adaptive
        with TemporaryDirectory() as tmp:
            path = write(tmp, "member.json", '{"k": "v"}')
            result = adaptive(path, ".json", None)
        self.assertIsNotNone(result)
        chunks, page_count, detail, status, complete = result
        self.assertEqual(status, "SUCCESS")
        self.assertTrue(complete)
        self.assertIsNone(page_count)
        self.assertIn("k", chunks[0]["content"])

    def test_adaptive_routes_code_extension(self):
        from core.converters.archives.archive_summary import adaptive
        with TemporaryDirectory() as tmp:
            path = write(tmp, "member.py", "def f():\n    pass\n")
            result = adaptive(path, ".py", None)
        self.assertIsNotNone(result)
        self.assertEqual(result[3], "SUCCESS")

    def test_adaptive_unknown_extension_none(self):
        from core.converters.archives.archive_summary import adaptive
        with TemporaryDirectory() as tmp:
            path = write(tmp, "member.bin", "whatever")
            self.assertIsNone(adaptive(path, ".unknownext", None))


if __name__ == "__main__":
    unittest.main()