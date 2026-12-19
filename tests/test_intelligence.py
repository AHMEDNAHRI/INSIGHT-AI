from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
from docx import Document
from fastapi.testclient import TestClient

from evaluate_intelligence import FILES, run
from src.api.main import create_app
from src.generation.arithmetic import calculate, convert
from src.generation.sqlite_chat import Answer, validate
from src.storage.sqlite_store import SQLiteStore


@pytest.mark.parametrize("op,result", [("add",12),("subtract",4),("multiply",32),("divide",2),
                                        ("ratio",2),("share",200),("compare",4),("change",-50)])
def test_math(op,result):
    assert calculate(op,8,4) == result


def test_units_and_invalid_math():
    assert convert(3,"km","m") == 3000
    assert calculate("add",1,500,"kg","g") == 1.5
    for args in [("divide",1,0),("share",1,2,"USD","MAD"),("__import__",1,2),("add",1,2,"km","kg")]:
        with pytest.raises(ValueError):
            calculate(*args)


class Equal:
    def encode(self,texts):
        return np.ones((len(texts),384),dtype=np.float32)


class Replies:
    def __init__(self,*answers):
        self.answers = iter(answers)
        self.calls = 0

    def show(self,model):
        assert model == "qwen2.5:3b"

    def chat(self,**kw):
        self.calls += 1
        return SimpleNamespace(message=SimpleNamespace(content=json.dumps(next(self.answers))))


def test_model_correction_and_paraphrase(tmp_path):
    source = "The water tank buffers demand, allowing the pump to stop during peak hours."
    evidence = [dict(citation=1,quote=source)]
    answer = "Stored water lets the pump pause at peak times [1]."
    model = Replies(dict(answer="The pump runs for 75 hours [1].",evidence=evidence),
                    dict(answer=answer,evidence=evidence))
    with TestClient(create_app(tmp_path,Equal(),model)) as c:
        c.post("/documents/upload",files={"file":("buffer.txt",source)})
        res = c.post("/chat",json={"question":"Why can the pump stop?"})
        assert res.json()["answer"] == answer and model.calls == 2
        assert "ollama" in res.headers["server-timing"]


@pytest.mark.parametrize("source,answer,q",[
    ("The cost is 420 EUR.","There are 420 valves [1].","How many valves?"),
    ("Forecast is 420 kWh.","Actual production was 420 kWh [1].","Actual production?"),
    ("Length is 120 km.","Length is 120 kg [1].","Length?"),
    ("Director is Maya Patel.","Director is Paul Kane [1].","Director?"),
    ("Sales rose.","Sales rose on page 9 [1].","Sales?"),
])
def test_invalid_claims(source,answer,q):
    parsed = Answer(answer=answer,evidence=[dict(citation=1,quote=source)])
    with pytest.raises(ValueError):
        validate(parsed,{1:dict(text=source,similarity_score=.8)},q)


def test_operand_validation():
    text = "One route is 8 km. Another route is 500 m."
    data = dict(op="add",left="8",right="500",unit="km",other="m",first=1,second=1)
    def check():
        return validate(Answer(calculation=data,evidence=[dict(citation=1,quote=text)]),
                        {1:dict(text=text,similarity_score=.8)}, "Combined route length?")
    assert "8.5 km" in check()
    data["right"] = "50"
    with pytest.raises(ValueError):
        check()


def test_docx_and_fts(tmp_path):
    doc = Document()
    doc.add_paragraph("Operating budget")
    grid = doc.add_table(rows=3,cols=2)
    for row, values in zip(grid.rows,[("Item","Amount (GBP)"),("Filters","650"),("Total","2,600")]):
        for cell,text in zip(row.cells,values):
            cell.text = text
    stream = BytesIO()
    doc.save(stream)
    with TestClient(create_app(tmp_path,Equal(),Replies())) as c:
        result = c.post("/documents/upload",files={"file":("a.docx",stream.getvalue())})
        assert "extract" in result.headers["server-timing"]
        repeat = c.post("/documents/upload",files={"file":("a.docx",stream.getvalue())})
        assert "extract" not in repeat.headers["server-timing"]
        assert "Item: Filters | Amount (GBP): 650" in c.get("/documents/1").text
        assert "25%" in c.post("/chat",json={"question":"What share of the budget goes to filters?"}).json()["answer"]
        c.post("/documents/upload",files={"file":("other.txt","Other equipment")})
        assert c.post("/search",json={"query":"filters","document_id":2}).json()[0]["source"]=="other.txt"
        store = SQLiteStore(tmp_path/"library.sqlite3")
        if store.rows("SELECT name FROM sqlite_master WHERE name='chunk_terms'"):
            assert store.rows("SELECT rowid FROM chunk_terms WHERE chunk_terms MATCH 'filters'")
            c.delete("/documents/1")
            assert not store.rows("SELECT rowid FROM chunk_terms WHERE chunk_terms MATCH 'filters'")


def test_thread_scopes(tmp_path):
    with TestClient(create_app(tmp_path,Equal(),Replies())) as c:
        for i,name in enumerate(["Lou Chen","Dana Green"],1):
            c.post("/documents/upload",files={"file":(f"{i}.txt",f"Manager: {name}.")})
            c.post("/chat",json={"question":"Who is manager?","document_id":i}).raise_for_status()
        for cid,name in [(2,"Dana Green"),(1,"Lou Chen")]:
            assert name in c.post("/chat",json={"question":"And who is its manager?",
                                                  "conversation_id":cid}).json()["answer"]


@pytest.mark.real
def test_original_acceptance(tmp_path):
    if not all((Path.home()/"Downloads"/f).is_file() for f in FILES):
        pytest.skip("Original PDF fixtures absent from Downloads")
    with TestClient(create_app(tmp_path)) as c:
        assert run(c) == ["pass"]*16


def test_count_vs_adjacent_attributes(tmp_path):
    with TestClient(create_app(tmp_path,Equal(),Replies())) as c:
        for name, text in [("list.txt","Total sites 11 Valve length 12 cm Lines 4 Valve interval 15 minutes."),
                           ("design.txt","The design includes 9 inlet valves and 8 outlet valves.")]:
            c.post("/documents/upload",files={"file":(name,text)}).raise_for_status()
        result = c.post("/chat",json={"question":"How many valves are installed in total?"}).json()
        assert "17 valves" in result["answer"]
        assert result["sources"][0]["source"] == "design.txt"
