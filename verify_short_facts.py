"""Opt-in HTTP diagnostic. No mocks, saved user data, or skips."""
import json
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from ollama import Client

from src.api.main import create_app
from src.generation.sqlite_chat import MODEL, UNKNOWN


class TracedClient(Client):
    def chat(self, **kwargs):
        print("Request", json.dumps(kwargs, ensure_ascii=False))
        response = super().chat(**kwargs)
        print("Raw response", repr(response.message.content))
        return response


def main():
    client = TracedClient(host="http://127.0.0.1:11434", timeout=90)
    client.show(MODEL)
    with TemporaryDirectory() as root, TestClient(create_app(root, client=client)) as api:
        upload = api.post("/documents/upload", files={"file": ("a.txt", "Mars is red.")})
        upload.raise_for_status()
        chunk, = api.get("/documents/1/chunks").json()
        for question, expected in [
            ("What color is Mars?", True),
            ("Which hue does Mars have?", True),
            ("What is the mass of Mars?", False),
            ("What is the capital of Australia?", False),
        ]:
            response = api.post("/chat", json={"question": question})
            response.raise_for_status()
            reply = response.json()
            print(question, reply, response.headers.get("server-timing"))
            if expected:
                source, = reply["sources"]
                assert "red" in reply["answer"].lower()
                assert source["chunk_id"] == chunk["chunk_id"]
                assert source["source"] == chunk["source"]
                assert f"[{source['citation']}]" in reply["answer"]
            else:
                assert not reply["sources"] and reply["answer"] == UNKNOWN


if __name__ == "__main__":
    main()
