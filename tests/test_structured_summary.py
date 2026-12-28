import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.readers.registry import extract
from core.readers.structured_summary import MAX_CHARS, MAX_CHUNKS
from core.readers.project_reader import summarize


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_sqlite_extensions_types_objects_and_keys(self):
        for ext in [".db", ".sqlite", ".sqlite3"]:
            path = self.root / ("demo" + ext)
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    CREATE TABLE "Nhóm" (id INTEGER PRIMARY KEY, label TEXT);
                    INSERT INTO "Nhóm" VALUES (1,'Kết cấu');
                    CREATE TABLE "a""b" (ref INTEGER REFERENCES "Nhóm"(id), price REAL,
                        note TEXT, data BLOB, missing INTEGER);
                    INSERT INTO "a""b" VALUES (1,0.5,'Thép',zeroblob(1000000),NULL);
                    CREATE TABLE empty (x);
                    CREATE VIEW view1 AS SELECT * FROM "Nhóm";
                    CREATE INDEX idx ON "Nhóm"(label);
                    CREATE TRIGGER tr AFTER DELETE ON empty BEGIN DELETE FROM "Nhóm"; END;
                """)
            original = path.read_bytes()
            chunks, pages, detail, status, complete = extract(path)
            self.assertEqual((pages, status, complete), (None, "PARTIAL", False))
            text = "\n".join(c["content"] for c in chunks)
            for value in ["Kết cấu", "Thép", "0.5", "null", "1000000 bytes", "empty",
                          "view1", "idx", "trigger: tr", "PK: id", "FK: ref → Nhóm.id"]:
                self.assertIn(value, text)
            self.assertIn("3 bảng, 2 dòng", detail)
            self.assertLess(len(text), 2000)
            self.assertEqual(original, path.read_bytes())

    def test_many_rows_late_warning_and_long_text(self):
        path = self.root / "large.db"
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE items (item_id INTEGER, price REAL, status TEXT)")
            db.executemany("INSERT INTO items VALUES (?,?,?)",
                           ((i, i*2, "OK") for i in range(10000)))
            db.execute("INSERT INTO items VALUES (10000, 25000, 'Không đạt')")
            db.execute("CREATE TABLE notes (note TEXT)")
            db.execute("INSERT INTO notes VALUES (?)", ("a" * 5000,))
            db.commit()
        result = extract(path)
        self.assertEqual(result, extract(path))
        chunks, _, detail, *_ = result
        text = str(chunks)
        self.assertIn("Không đạt", text)
        self.assertIn("max=25000", text)
        self.assertNotIn("item_id: min=", text)
        self.assertIn("10002 dòng", detail)
        self.assertTrue(all(len(c["content"]) <= MAX_CHARS for c in chunks))
        self.assertLess(len(chunks), 8)

    def test_many_tables_and_empty(self):
        path = self.root / "tables.db"
        with closing(sqlite3.connect(path)) as db:
            db.execute("VACUUM")
            self.assertEqual(extract(path)[3], "METADATA_ONLY")
            for i in range(60):
                db.execute(f"CREATE TABLE T{i} (x TEXT)")
        chunks, _, detail, *_ = extract(path)
        self.assertEqual(len(chunks), MAX_CHUNKS)
        self.assertIn("60 bảng", detail)
        self.assertIn("lược bỏ", detail)

    def test_unknown_db(self):
        path = self.root / "unknown.db"
        path.write_bytes(b"\x00\xff" * 50)
        self.assertEqual(extract(path)[3], "UNSUPPORTED")

    def test_access_dispatch_local_tables_only(self):
        for ext, signature in [(".mdb", b"Standard Jet DB"), (".accdb", b"Standard ACE DB")]:
            path = self.root / ("demo" + ext)
            path.write_bytes(b"\x00\x01\x00\x00" + signature)
            driver = MagicMock()
            driver.drivers.return_value = ["Microsoft Access Driver (*.mdb, *.accdb)"]
            cursor = driver.connect.return_value.cursor.return_value
            cursor.tables.return_value = [SimpleNamespace(table_type=kind, table_name=name)
                                          for kind, name in [("TABLE", "Items"), ("VIEW", "Report"),
                                                             ("LINK", "Linked"), ("TABLE", "MSysObjects")]]
            cursor.description = [("ItemID", int), ("Price", float)]
            cursor.__iter__.return_value = iter((i, i * 0.5) for i in range(2000))
            with patch.dict("sys.modules", pyodbc=driver):
                chunks, _, detail, status, _ = extract(path)
            cursor.execute.assert_called_once_with("SELECT * FROM [Items]")
            self.assertTrue(driver.connect.call_args.kwargs["readonly"])
            self.assertEqual(status, "PARTIAL")
            self.assertIn("2000 dòng", detail)
            self.assertIn("max=999.5", str(chunks))
            self.assertIn("Report", str(chunks))

    def test_text_fallback_is_bounded(self):
        path = self.root / "text.db"
        path.write_text("Example record\n" * 5000, encoding="utf8")
        chunks, _, detail, status, complete = extract(path)
        self.assertLessEqual(len(chunks), MAX_CHUNKS)
        self.assertEqual((status, complete), ("PARTIAL", False))
        self.assertIn("lược bỏ", detail)


class ProjectTests(unittest.TestCase):
    def test_mpxj_project(self):
        try:
            import mpxj
            import jpype
            if not jpype.isJVMStarted():
                jpype.startJVM()
            from org.mpxj import ProjectFile, Relation, TaskField
            from java.time import LocalDateTime
        except (ImportError, OSError):
            self.skipTest("MPXJ and Java required")
        project = ProjectFile()
        project.getProjectProperties().setProjectTitle("Tiến độ")
        project.addCalendar().setName("Lịch A")
        field = project.getCustomFields().getOrCreate(TaskField.TEXT1)
        field.setAlias("Khu vực")
        resource = project.addResource()
        resource.setName("Đội xây dựng")
        for n in range(500):
            task = project.addTask()
            task.setName(f"Task {n}")
            if n == 0:
                first = task
        task.addPredecessor(Relation.Builder().predecessorTask(first))
        task.setStart(LocalDateTime.of(2026, 12, 28, 7, 30))
        task.setMilestone(True)
        task.setText(1, "Khu B")
        task.setNotes("Nghiệm thu")
        task.addResourceAssignment(resource)
        chunks, pages, detail, status, complete = summarize(project, "demo.mpp")
        text = json.dumps(chunks, ensure_ascii=False)
        for term in ("Tiến độ", "Task 499", "Khu B", "Nghiệm thu", "Đội xây dựng", "Lịch A",
                     "Phân công", "Quan hệ công việc: 1", "2026-12-28T07:30"):
            self.assertIn(term, text)
        self.assertIn("500 công việc", detail)
        self.assertIn("lược bỏ", detail)
        self.assertLessEqual(len(chunks), MAX_CHUNKS)
        self.assertEqual((pages, status, complete), (None, "PARTIAL", False))

