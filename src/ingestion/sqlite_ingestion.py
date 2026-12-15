import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from zipfile import ZipFile

from src.ingestion.timing import stage
from src.ingestion.document_loader import load_document
from src.ingestion.chunker import clean_text, chunk_documents

# PyMuPDF must not process concurrent requests in separate threads.
_pdf_lock = Lock()
LIMIT = 20 * 1024 * 1024


def validate(name):
    if not name or len(name) > 240 or re.search(r'[\\/:\x00-\x1f]', name):
        raise ValueError("Invalid document name")
    suffix = Path(name).suffix.lower()
    if suffix not in (".txt", ".pdf", ".docx"):
        raise ValueError("Choose PDF, DOCX or UTF-8 TXT")
    return suffix


def extract(name, data):
    suffix = validate(name)
    if len(data) > LIMIT:
        raise OverflowError("Maximum upload is 20 MiB")
    if not data or (suffix == ".txt" and b"\0" in data):
        raise ValueError("Empty or binary document")
    with TemporaryDirectory() as directory:
        path = Path(directory) / ("upload" + suffix)
        path.write_bytes(data)
        try:
            if suffix == ".pdf":
                if not data.startswith(b"%PDF-"):
                    raise ValueError
                with _pdf_lock:
                    return load_document(path)
            if suffix == ".docx":
                with ZipFile(path) as archive:
                    if sum(item.file_size for item in archive.infolist()) > 4 * LIMIT:
                        raise ValueError
            return load_document(path)
        except Exception as exc:
            raise ValueError("Unreadable, encrypted or malformed document") from exc


def insert(db, name, digest, pages, size=800, overlap=150):
    existing = db.execute("SELECT id FROM documents WHERE digest=?", (digest,)).fetchone()
    if existing:
        return dict(id=existing[0], duplicate=True, chunks=0)
    pages = [dict(source=name, page=p["page"], text=clean_text(p["text"])) for p in pages]
    if sum(len(p["text"]) for p in pages) > 4_000_000:
        raise ValueError("Extracted text exceeds four million characters")
    with stage("chunk"):
        chunks = chunk_documents(pages, size, overlap, max_chunks=25000)
    if not chunks:
        raise ValueError("No readable text. Scans require OCR.")
    doc = db.execute("INSERT INTO documents(name,digest,pages) VALUES(?,?,?)",
                     (name, digest, json.dumps(pages, ensure_ascii=False))).lastrowid
    db.executemany("INSERT INTO chunks(document_id,page,text) VALUES (?,?,?)",
                   ((doc, c["page"], c["text"]) for c in chunks))
    return dict(id=doc, duplicate=False, chunks=len(chunks))


def migrate(store, state):
    """Import saved pages once. Recover byte hashes from original uploads when possible."""
    if not state.is_file():
        return
    with store.connection(write=True) as db:
        key = (str(state.resolve()),)
        if db.execute("SELECT 1 FROM imports WHERE path=?", key).fetchone():
            return
        groups = {}
        for page in json.loads(state.read_text(encoding="utf8"))["documents"]:
            groups.setdefault(page["source"], []).append(page)
        uploads = state.parent.parent / "uploads"
        for name, pages in groups.items():
            validate(name)
            digest = sha256(json.dumps(pages, sort_keys=True).encode()).hexdigest()
            for path in uploads.iterdir() if uploads.is_dir() else ():
                if path.is_symlink() or path.name[12:] != "_" + name or not path.is_file():
                    continue
                if path.stat().st_size <= LIMIT:
                    content = path.read_bytes()
                    try:
                        extracted = extract(name, content)
                    except ValueError:
                        continue
                    if [(p["page"], p["text"]) for p in extracted] == [
                            (p["page"], p["text"]) for p in pages]:
                        digest = sha256(content).hexdigest()
                        break
            insert(db, name, digest, pages)
        db.execute("INSERT INTO imports(path) VALUES(?)", key)
