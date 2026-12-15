"""SQLite transactions also serialize publication of the derived FAISS file."""
import sqlite3
from contextlib import contextmanager, closing
from pathlib import Path

SCHEMA = """
CREATE TABLE documents(
 id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, digest TEXT UNIQUE NOT NULL,
 pages TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE chunks(
 id INTEGER PRIMARY KEY AUTOINCREMENT, document_id INTEGER NOT NULL REFERENCES documents ON DELETE CASCADE,
 page INTEGER, text TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX by_document ON chunks(document_id);
CREATE TABLE conversations(
 id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
 created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE messages(
 id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id INTEGER NOT NULL REFERENCES conversations ON DELETE CASCADE,
 role TEXT NOT NULL CHECK(role IN ('user','assistant')), content TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX by_conversation ON messages(conversation_id);
CREATE TABLE citations(
 message_id INTEGER NOT NULL REFERENCES messages ON DELETE CASCADE, citation INTEGER NOT NULL,
 chunk_id INTEGER REFERENCES chunks ON DELETE SET NULL, source TEXT NOT NULL, page INTEGER,
 similarity_score REAL NOT NULL, PRIMARY KEY(message_id,citation));
CREATE TABLE index_metadata(
 id INTEGER PRIMARY KEY CHECK(id=1), model TEXT NOT NULL, checksum TEXT NOT NULL,
 vectors INTEGER NOT NULL, updated_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE imports(path TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


class SQLiteStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection(write=True) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in SCHEMA.strip().rstrip(";").split(";"):
                    db.execute(statement)
                db.execute("PRAGMA user_version=1")
            elif version != 1:
                raise RuntimeError("Unsupported database version")

            if db.execute("SELECT sqlite_compileoption_used('ENABLE_FTS5')").fetchone()[0]:
                if not db.execute("SELECT 1 FROM sqlite_master WHERE name='chunk_terms'").fetchone():
                    db.execute("CREATE VIRTUAL TABLE chunk_terms USING fts5(text, tokenize='porter unicode61')")
                    db.execute("INSERT INTO chunk_terms(rowid,text) SELECT id,text FROM chunks")
                    db.execute("""CREATE TRIGGER terms_add AFTER INSERT ON chunks BEGIN
                        INSERT INTO chunk_terms(rowid,text) VALUES(new.id,new.text); END""")
                    db.execute("""CREATE TRIGGER terms_drop AFTER DELETE ON chunks BEGIN
                        DELETE FROM chunk_terms WHERE rowid=old.id; END""")

    @contextmanager
    def connection(self, write=False):
        with closing(sqlite3.connect(self.path, timeout=60)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db

    def rows(self, sql, params=()):
        with self.connection() as db:
            return [dict(row) for row in db.execute(sql, params)]

    def statistics(self):
        with self.connection() as db:
            return {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                    for table in ("documents", "chunks", "conversations", "messages")}


def require(row):
    if row is None:
        raise LookupError("Record not found")
    return dict(row)
