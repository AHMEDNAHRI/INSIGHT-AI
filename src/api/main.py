import logging
import json
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Form, UploadFile, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

load_dotenv()
os.environ.setdefault("OMP_NUM_THREADS", "1")

from src.api import schemas as s
from src.ingestion.timing import metrics, stage
from src.storage.sqlite_store import SQLiteStore, require
from src.ingestion.sqlite_ingestion import LIMIT, migrate
from src.retrieval.sqlite_search import SQLiteSearch, CHUNKS
from src.generation.sqlite_chat import SQLiteChat, GenerationError


def create_app(directory=None, embedder=None, client=None):
    root = Path(directory or os.getenv("INSIGHT_DIR", "data/insight"))

    @asynccontextmanager
    async def lifespan(app):
        nonlocal store, search, chat
        store = SQLiteStore(root / "library.sqlite3")
        legacy = os.getenv("INSIGHT_LEGACY", "data/vectorstore/state.json")
        if directory is None and legacy:
            try:
                migrate(store, Path(legacy))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                logging.exception("Legacy import rolled back. Repair INSIGHT_LEGACY and restart.")
        search = SQLiteSearch(store, embedder)
        chat = SQLiteChat(search, client)
        yield

    store = search = chat = None
    app = FastAPI(title="INSIGHT AI", lifespan=lifespan)
    app.add_middleware(CORSMiddleware,
                       allow_origins=os.getenv("INSIGHT_CORS", "").split(","),
                       allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"])

    @app.middleware("http")
    async def limit(request, call_next):
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit():
                return JSONResponse({"detail": "Content-Length required"}, 411)
            maximum = LIMIT + 65536 if request.url.path == "/documents/upload" else 65536
            if int(length) > maximum:
                return JSONResponse({"detail": "Request too large"}, 413)
        return await call_next(request)

    async def error(request, exc):
        if isinstance(exc, (sqlite3.Error, OSError, RuntimeError)):
            logging.exception("Storage or model failure", exc_info=exc)
            return JSONResponse({"detail": "Storage or model unavailable. Check server logs."}, 503)
        code = {LookupError: 404, ValueError: 422, OverflowError: 413, GenerationError: 503}
        return JSONResponse({"detail": str(exc)}, code.get(type(exc), 500))

    for kind in (sqlite3.Error, OSError, RuntimeError, LookupError, ValueError, OverflowError, GenerationError):
        app.add_exception_handler(kind, error)

    @app.get("/health")
    def health() -> s.Health:
        store.rows("SELECT 1")
        return {"status": "ok"}

    @app.get("/documents")
    def documents() -> list[s.Document]:
        return store.rows("SELECT id,name,digest,created_at,updated_at FROM documents ORDER BY id")

    @app.post("/documents/upload", status_code=201, responses={200: {"model": s.Upload}})
    def upload(file: UploadFile, response: Response, chunk_size: int = Form(800, ge=100, le=2000),
               overlap: int = Form(150, ge=0)) -> s.Upload:
        if overlap >= chunk_size:
            raise ValueError("Overlap must be smaller than chunk size")
        values = {}
        token = metrics.set(values)
        try:
            with stage("upload"):
                result = search.upload(file.filename, file.file.read(LIMIT + 1), chunk_size, overlap)
        finally:
            metrics.reset(token)
        response.headers["Server-Timing"] = ", ".join(
            f"{key};dur={value:.3f}" for key, value in values.items())
        if result["duplicate"]:
            response.status_code = 200
        return result

    @app.get("/documents/{document_id}")
    def document(document_id: int) -> s.Detail:
        row = require(next(iter(store.rows("SELECT * FROM documents WHERE id=?", (document_id,))), None))
        row["pages"] = json.loads(row["pages"])
        return row

    @app.get("/documents/{document_id}/chunks")
    def chunks(document_id: int) -> list[s.Chunk]:
        rows = store.rows(CHUNKS + " WHERE c.document_id=? ORDER BY c.id", (document_id,))
        if not rows:
            raise LookupError("Document not found")
        return rows

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(document_id: int):
        search.delete(document_id)

    @app.post("/search")
    def retrieve(body: s.Search) -> list[s.Hit]:
        return search.search(body.query, body.top_k, {body.document_id} if body.document_id else None)

    @app.post("/chat")
    def ask(body: s.Chat, response: Response) -> s.Reply:
        values = {}
        token = metrics.set(values)
        try:
            result = chat.ask(body.question, body.top_k, body.conversation_id, body.document_id)
        finally:
            metrics.reset(token)
        response.headers["Server-Timing"] = ", ".join(
            f"{key};dur={value:.3f}" for key, value in values.items())
        return result

    @app.get("/conversations")
    def conversations() -> list[s.Conversation]:
        return store.rows("SELECT * FROM conversations ORDER BY updated_at DESC,id DESC")

    @app.post("/conversations", status_code=201)
    def create(body: s.Title) -> s.Conversation:
        return chat.create(body.title)

    @app.get("/conversations/{conversation_id}/messages")
    def history(conversation_id: int) -> list[s.Message]:
        return chat.history(conversation_id)

    @app.delete("/conversations/{conversation_id}", status_code=204)
    def delete_chat(conversation_id: int):
        with store.connection(write=True) as db:
            if not db.execute("DELETE FROM conversations WHERE id=?", (conversation_id,)).rowcount:
                raise LookupError("Conversation not found")

    @app.get("/index/status")
    def status() -> s.Index:
        return search.status()

    @app.post("/index/rebuild")
    def rebuild() -> s.Index:
        return search.status(True)

    @app.get("/statistics")
    def statistics() -> s.Statistics:
        return store.statistics()

    return app


app = create_app()
