from hashlib import sha256
import os

import faiss
import numpy as np

from src.ingestion.sqlite_ingestion import extract, insert, validate, LIMIT
from src.ingestion.timing import stage
from src.retrieval.hybrid import fuse

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = "sentence-transformers/all-MiniLM-L6-v2@" + REVISION
CHUNKS = """SELECT c.id chunk_id,c.document_id,d.name source,c.page,c.text
            FROM chunks c JOIN documents d ON d.id=c.document_id"""


class SQLiteSearch:
    def __init__(self, store, embedder=None):
        self.store = store
        self.path = store.path.with_suffix(".faiss")
        self.embedder = embedder

    def encode(self, texts):
        try:
            return self._encode(texts)
        except Exception as exc:
            raise RuntimeError("Embedding generation failed") from exc

    def _encode(self, texts):
        if self.embedder is None:
            with stage("model"):
                from src.embeddings.embedder import DocumentEmbedder
                self.embedder = DocumentEmbedder(revision=REVISION)
        with stage("encode"):
            vectors = np.ascontiguousarray(self.embedder.encode(texts), dtype="float32")
        if (vectors.shape != (len(texts), 384) or not np.isfinite(vectors).all()
                or (np.linalg.norm(vectors, axis=1) == 0).any()):
            raise RuntimeError("Invalid MiniLM output")
        faiss.normalize_L2(vectors)
        return vectors

    def sync(self, db, force=False):
        # Caller owns BEGIN IMMEDIATE until the file and metadata are published.
        meta = db.execute("SELECT * FROM index_metadata").fetchone()
        index = None
        if not force and meta and meta["model"] == MODEL and self.path.is_file():
            data = self.path.read_bytes()
            if sha256(data).hexdigest() == meta["checksum"]:
                try:
                    loaded = faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))
                    if (isinstance(loaded, faiss.IndexIDMap2) and loaded.d == 384
                            and loaded.ntotal == meta["vectors"]):
                        index = loaded
                except RuntimeError:
                    pass
        dirty = index is None
        if dirty:
            index = faiss.IndexIDMap2(faiss.IndexFlatIP(384))
        current = set(faiss.vector_to_array(index.id_map).tolist())
        wanted = {r[0] for r in db.execute("SELECT id FROM chunks")}
        if current - wanted:
            index.remove_ids(np.array(sorted(current - wanted), dtype="int64"))
        missing = sorted(wanted - current)
        for offset in range(0, len(missing), 64):
            ids = missing[offset:offset + 64]
            texts = [db.execute("SELECT text FROM chunks WHERE id=?", (i,)).fetchone()[0]
                     for i in ids]
            index.add_with_ids(self.encode(texts), np.array(ids, dtype="int64"))
        if dirty or wanted != current:
            data = faiss.serialize_index(index).tobytes()
            tmp = self.path.with_suffix(".faiss.tmp")
            with tmp.open("wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            tmp.replace(self.path)
            db.execute("INSERT OR REPLACE INTO index_metadata(id,model,checksum,vectors) VALUES(1,?,?,?)",
                       (MODEL, sha256(data).hexdigest(), index.ntotal))
        return index

    def status(self, rebuild=False):
        with self.store.connection(write=True) as db:
            self.sync(db, rebuild)
            return dict(db.execute("SELECT * FROM index_metadata").fetchone())

    def upload(self, name, data, size=800, overlap=150):
        validate(name)
        if len(data) > LIMIT:
            raise OverflowError("Maximum upload is 20 MiB")
        with stage("digest"):
            digest = sha256(data).hexdigest()
            found = self.store.rows("SELECT id FROM documents WHERE digest=?", (digest,))
        if found:
            with self.store.connection(write=True) as db:
                if current := db.execute("SELECT id FROM documents WHERE digest=?", (digest,)).fetchone():
                    with stage("sync"):
                        self.sync(db)
                    return dict(id=current[0], duplicate=True, chunks=0)
        with stage("extract"):
            pages = extract(name, data)
        with stage("transaction"), self.store.connection(write=True) as db:
            with stage("insert"):
                result = insert(db, name, digest, pages, size, overlap)
            with stage("sync"):
                self.sync(db)
            return result

    def delete(self, document_id):
        with self.store.connection(write=True) as db:
            if not db.execute("DELETE FROM documents WHERE id=?", (document_id,)).rowcount:
                raise LookupError("Document not found")
            self.sync(db)

    def search(self, query, top_k=3, scope=None, expand=False):
        with self.store.connection(write=True) as db:
            index = self.sync(db)
            if not index.ntotal:
                return []
            return fuse(db, index, self.encode([query]), query, top_k, CHUNKS, scope, expand)
