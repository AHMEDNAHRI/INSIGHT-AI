"""Short-fact regression with real storage, FAISS, API and citation persistence."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.generation.sqlite_chat import Answer, UNKNOWN, validate


class Encoder:
    def encode(self, texts):
        # All queries have high similarity, including unsupported ones.
        return np.ones((len(texts), 384), dtype=np.float32)


class Model:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    def show(self, model):
        assert model == "qwen2.5:3b"

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps(next(self.replies))))


@pytest.mark.parametrize("question", ["What colour is the gate?", "Which shade is the gate painted?"])
def test_supported_short_fact(tmp_path, question):
    model = Model({"supported": True, "quote": "The gate is violet."})
    with TestClient(create_app(tmp_path, Encoder(), model)) as api:
        upload = api.post("/documents/upload", files={"file": ("gate.txt", "The gate is violet.")})
        assert upload.json()["chunks"] == 1
        reply = api.post("/chat", json={"question": question}).json()
        assert reply["answer"] == "The gate is violet. [1]"
        assert len(model.calls) == 1
        assert model.calls[0]["format"]["required"] == ["supported", "quote"]
        source, = reply["sources"]
        chunk, = api.get("/documents/1/chunks").json()
        assert source["chunk_id"] == chunk["chunk_id"]
        assert source["source"] == "gate.txt" and source["page"] is None
        assert source["citation"] == 1
    with TestClient(create_app(tmp_path, Encoder(), model)) as api:
        turn = api.get("/conversations/1/messages").json()[-1]
        assert turn["sources"] == [source]


@pytest.mark.parametrize("question", ["When was the gate built?", "What is the capital of Canada?"])
def test_abstain_despite_high_similarity(tmp_path, question):
    model = Model({"supported": False, "quote": ""})
    with TestClient(create_app(tmp_path, Encoder(), model)) as api:
        api.post("/documents/upload", files={"file": ("gate.txt", "The gate is violet.")})
        reply = api.post("/chat", json={"question": question}).json()
        assert reply["answer"] == UNKNOWN and not reply["sources"]


@pytest.mark.parametrize("bad", [
    {"supported": True, "quote": "ready"},
    {"supported": True, "quote": "The unit is ready."},
    {"supported": True, "quote": "The unit is not ready.", "citation": 2},
    {"answer": "The unit is not ready.", "evidence": []},
])
def test_no_inferred_citation_from_invalid_model_output(tmp_path, bad):
    model = Model(bad, bad)
    with TestClient(create_app(tmp_path, Encoder(), model)) as api:
        api.post("/documents/upload", files={"file": ("state.txt", "The unit is not ready.")})
        reply = api.post("/chat", json={"question": "What is the unit status?"}).json()
        assert len(model.calls) == 2
        assert reply["answer"] == UNKNOWN and reply["sources"] == []


def test_empty_evidence_still_rejected_by_general_validator():
    assert validate(Answer(answer="The gate is violet.", evidence=[]), {}, "Which shade?") is None


def test_correction_preserves_negation(tmp_path):
    model = Model({"supported": True, "quote": "Ready"},
                  {"supported": True, "quote": "The unit is not ready."})
    with TestClient(create_app(tmp_path, Encoder(), model)) as api:
        api.post("/documents/upload", files={"file": ("state.txt", "The unit is not ready.")})
        reply = api.post("/chat", json={"question": "What is the status?"}).json()
        assert reply["answer"] == "The unit is not ready. [1]"
        assert len(reply["sources"]) == 1 and len(model.calls) == 2


def test_complete_sentence_inside_short_document(tmp_path):
    model = Model({"supported": True, "quote": "The ferry runs every hour."})
    with TestClient(create_app(tmp_path, Encoder(), model)) as api:
        api.post("/documents/upload", files={"file": ("time.txt", "Buses run daily. The ferry runs every hour.")})
        reply = api.post("/chat", json={"question": "How frequently does the ferry run?"}).json()
        assert reply["answer"] == "The ferry runs every hour. [1]"
        assert reply["sources"][0]["source"] == "time.txt"
