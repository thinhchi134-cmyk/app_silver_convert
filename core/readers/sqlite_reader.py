"""Read SQLite user tables in a read-only transaction. Never run saved views."""
from contextlib import closing
import sqlite3

from .structured_summary import BlobSize, TableSummary


def identifier(value):
    return '"' + value.replace('"', '""') + '"'


def _rows(db, table, columns):
    # Ask SQLite for BLOB lengths instead of transferring attachments into Python.
    fields = [identifier(name) for name, _ in columns]
    source = "main." + identifier(table)
    limit = db.getlimit(sqlite3.SQLITE_LIMIT_COLUMN) if hasattr(db, "getlimit") else 2000
    if len(fields) * 2 > limit:
        yield from db.execute(f"SELECT {', '.join(fields)} FROM {source}")
        return
    expressions = [
        f"CASE WHEN typeof({f})='blob' THEN length({f}) ELSE {f} END, typeof({f})='blob'"
        for f in fields
    ]
    for row in db.execute(f"SELECT {', '.join(expressions)} FROM {source}"):
        yield [BlobSize(v) if blob else v for v, blob in zip(row[::2], row[1::2])]


def read(path, ext, ocr):
    with path.open("rb") as stream:
        if stream.read(16) != b"SQLite format 3\0":
            return [], None, "Không có chữ ký SQLite.", "UNSUPPORTED", False

    out = TableSummary("SQLite")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.text_factory = lambda value: value.decode("utf-8", errors="replace")
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        tables = sorted(row[1] for row in db.execute("PRAGMA main.table_list")
                        if row[2] == "table" and not row[1].startswith("sqlite_"))
        for table in tables:
            try:
                fields = db.execute(
                    "SELECT name,type,pk FROM pragma_table_xinfo(?, 'main') WHERE hidden != 1 ORDER BY cid",
                    (table,)).fetchall()
                columns = [(name, kind) for name, kind, pk in fields]
                keys = [f"PK: {name}" for name, _, pk in fields if pk]
                for target, source, dest in db.execute(
                        'SELECT "table","from","to" FROM pragma_foreign_key_list(?, \'main\')', (table,)):
                    keys.append(f"FK: {source} → {target}.{dest or 'PK'}")
                out.table(table, columns, _rows(db, table, columns), keys)
            except sqlite3.DatabaseError as error:
                out.failed += 1
                out.add(table, [f"{table}: {type(error).__name__}"])
        out.add("SQLite · Đối tượng", (
            f"{kind}: {name} ({table}) · {sql or ''}" for kind, name, table, sql in db.execute(
                "SELECT type,name,tbl_name,sql FROM main.sqlite_schema WHERE type IN ('view','trigger','index') "
                "AND name NOT GLOB 'sqlite_*' ORDER BY type,name")))
        out.add("SQLite · Bảng ảo", (f"Bảng ảo: {row[1]}" for row in db.execute(
            "PRAGMA main.table_list") if row[2] == "virtual"))
    return out.finish()
