import pytest
from fastapi.testclient import TestClient
from src.api.main import create_app


@pytest.mark.real
def test_minilm(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        for text in ["Mars is a red planet.", "Baking bread needs flour."]:
            assert c.post("/documents/upload", files={"file":("a.txt",text)}).status_code == 201
        hit = c.post("/search",json={"query":"Which planet is red?"}).json()[0]
        assert hit["document_id"] == 1 and 0.25 < hit["similarity_score"] <= 1


@pytest.mark.real
def test_qwen(tmp_path):
    from ollama import Client
    try:
        Client(timeout=3).show("qwen2.5:3b")
    except Exception as exc:
        pytest.skip(f"Local Qwen unavailable: {exc}")
    with TestClient(create_app(tmp_path)) as c:
        c.post("/documents/upload", files={"file":("a.txt","Mars is red.")})
        reply = c.post("/chat",json={"question":"What color is Mars?"}).json()
        assert reply["sources"] and "red" in reply["answer"].lower()
