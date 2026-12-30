"""Isolated original-PDF benchmark. A 503 is unverified, never a pass."""
import argparse
import json
import re
import tempfile
from pathlib import Path
from time import perf_counter
from fastapi.testclient import TestClient
from src.api.main import create_app

FILES = ["INSIGHT_AI_Test_Solar_Pilot.pdf", "INSIGHT_AI_Rail_Test.pdf"]
# Reference tuples contain document number and page. The originals stay outside Git.
CASES = [
    ("Who manufactured the battery?", ["not specified|not provided"], [(1,2)]),
    ("How much electricity did the project actually generate?", ["not provided|unavailable", "162,000 kWh","expected|forecast"], [(1,2)]),
    ("What percentage of the total budget is allocated to solar panels?", ["40%", "480,000", "1,200,000"], [(1,2)]),
    ("Summarize the Atlas Campus Solar Pilot project in five bullet points.", ["reduce purchased","240 solar","1,200,000","162,000","dust"], [(1,1),(1,2)]),
    ("Who is the project manager of the Northline Rail Monitoring Pilot?", ["Sara Benali"], [(2,1)]),
    ("Under what conditions does the system trigger a temperature alert?", ["exceeds|above","55","ten consecutive minutes"], [(2,1)]),
    ("How many sensors are installed in total?", [r"\b60\b","48 temperature","12 vibration"], [(2,1)]),
    ("What is the approved budget for installation?", ["240,000 MAD"], [(2,2)]),
    ("What percentage of the total budget is allocated to sensors?", ["40%","360,000","900,000"], [(2,2)]),
    ("What is the expected inspection response time reduction?", ["40%","60 minutes","36 minutes"], [(2,2)]),
    ("What is the actual sensor availability?", ["not provided|unavailable","98%","target"], [(2,2)]),
    ("Which company is the sensor manufacturer?", ["not specified|not provided"], [(2,2)]),
    ("Compare the total budgets of the Northline Rail and Atlas Campus Solar projects.", ["900,000","1,200,000","300,000 MAD"], [(1,2),(2,2)]),
    ("What is the capital of Australia?", ["sufficient evidence|not specified"], []),
    ("Quel est le budget du projet Northline Rail ?", ["le montant|le budget","900,000 MAD"], [(2,2)]),
    ("And who is its project manager?", ["Sara Benali"], [(2,1)]),
]


NOVEL = """Harbor Cold Storage Retrofit
Coordinator: Imani Okafor. The facility runs 17 ceiling fans and 8 floor fans.
The approved budget is 75,000 EUR. Insulation costs 15,000 EUR; ventilation costs 27,000 EUR.
The target is to cut cooling time from 80 minutes to 50 minutes.
A warning is issued when humidity exceeds 72 percent for nine minutes.
The report does not identify the compressor manufacturer.
A buffer tank stores chilled water so the pumps can be turned off during peak tariffs.
Humidity probes send measurements to the controller every three minutes.
The backup reservoir holds 2,500 litres.
"""
EXTRA = [
    ("Who is coordinating this retrofit?", ["Imani Okafor"]),
    ("How many fans run altogether?", [r"\b25\b","17","8"]),
    ("What share of funding goes to insulation?", ["20%","15,000","75,000"]),
    ("How much does ventilation cost?", ["27,000 EUR"]),
    ("How much faster should cooling become?", ["37.5%","80","50"]),
    ("What humidity threshold causes a warning?", ["72","nine minutes"]),
    ("Who manufactures the compressor?", ["not specified|not provided"]),
    ("Quel est le budget approuvé du projet ?", ["le montant|le budget","75,000 EUR"]),
    ("Why can the pumps stop during expensive hours?", ["tank|stored", "chilled|water"]),
    ("How often are humidity readings transmitted?", ["three minutes|3 minutes"]),
    ("How many litres fit in the spare reservoir?", ["2,500|2500"]),
]


HOLDOUT = """Juniper Library Renewal
The project manager is Alma Silva. The approved budget is 84,000 USD.
Furniture costs 21,000 USD; lighting costs 12,600 USD.
The reading hall has 28 oak desks and 14 steel desks.
The manager aims to cut check-in time from 20 minutes to 12 minutes.
The occupancy monitor reports every fifteen minutes.
A warning is sent when humidity exceeds 65 percent for twenty minutes.
The report does not specify the lamp manufacturer.
Window blinds reduce glare on computer screens without blocking the view.
"""
UNSEEN = [
    ("Who manages the Juniper renewal?", ["Alma Silva"]),
    ("What percentage of the approved budget covers lighting?", ["15%","12,600","84,000"]),
    ("How many desks are there altogether?", [r"\b42\b","28","14"]),
    ("How much is budgeted for furniture?", ["21,000 USD"]),
    ("How frequently does the occupancy monitor report?", ["fifteen minutes|15 minutes"]),
    ("What triggers the humidity warning?", ["65","twenty minutes|20 minutes"]),
    ("Is the lamp manufacturer identified?", ["not specified|not provided"]),
    ("Quel est le budget du projet Juniper ?", ["le montant|le budget","84,000 USD"]),
    ("By what percent should check-in time decrease?", ["40%","20","12"]),
    ("Why are there blinds near the computers?", ["glare"]),
]


class Trace:
    """Opt-in local debugging only. Never logs user chats from the application."""
    def __init__(self):
        from ollama import Client
        self.client = Client(timeout=90)

    def show(self, model):
        return self.client.show(model)

    def chat(self, **kwargs):
        response = self.client.chat(**kwargs)
        print(json.dumps({"raw_ollama": response.message.content}))
        return response


def run(client, extra=False, holdout=False, report=None):
    extra = extra or holdout
    files = ["harbor.txt"] if extra else FILES
    cases = [(q,p,[(1,None)]) for q,p in (UNSEEN if holdout else EXTRA)] if extra else CASES
    for name in files:
        data = (HOLDOUT if holdout else NOVEL).encode() if extra else (Path.home()/"Downloads"/name).read_bytes()
        start = perf_counter()
        res = client.post("/documents/upload", files={"file":(name,data)})
        res.raise_for_status()
        print(name, round(perf_counter()-start,4),res.headers.get("server-timing"))
    start = perf_counter()
    dup = client.post("/documents/upload", files={"file":(name,data)})
    assert dup.json()["duplicate"]
    print("Duplicate", round(perf_counter()-start,4),dup.headers.get("server-timing"))
    cid = None
    results = []
    ranks = []
    rejected = 0
    eligible = 0
    details = []
    for n,(q,patterns,refs) in enumerate(cases,1):
        before = perf_counter()
        ranking = client.post("/search",json={"query":q,"top_k":3}).json()
        start = perf_counter()
        res = client.post("/chat",json={"question":q,"conversation_id":cid,"top_k":4})
        elapsed = perf_counter()-start
        body = res.json()
        cid = body.get("conversation_id",cid)
        answer = body.get("answer","")
        sources = body.get("sources",[])
        pages = {(files.index(s["source"])+1,s["page"]) for s in sources}
        valid = (set(refs) == pages and all(re.search(r,answer,re.I) for r in patterns)
                 and {int(i) for i in re.findall(r"\[(\d+)\]",answer)} == {s["citation"] for s in sources}
                 and (extra or n != 4 or len(re.findall(r"^[-*] ",answer,re.M)) == 5))
        status = "blocked" if res.status_code == 503 else "pass" if valid and res.is_success else "fail"
        if refs:
            retrieved = [(h["document_id"],h["page"]) for h in ranking]
            ranks.append(next((1/i for i,p in enumerate(retrieved,1) if p in refs),0))
            if res.is_success and all("not specified" not in p for p in patterns):
                eligible += 1
                rejected += int(not sources)
        results.append(status)
        details.append(dict(case=n,question=q,status=status,answer=answer,pages=sorted(pages),
                              retrieval_s=round(start-before,4),chat_s=round(elapsed,4),
                              stages=res.headers.get("server-timing"),
                              top3=[(h["document_id"],h["page"]) for h in ranking]))
        print(json.dumps(details[-1],ensure_ascii=False))
    summary = dict(page_mrr_at_3=sum(ranks)/len(ranks), false_rejections=rejected,
                   false_rejection_rate=rejected/eligible if eligible else None)
    print(summary)
    if report:
        out = Path("data/evaluation/intelligence.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(dict(dataset=report,metrics=summary,details=details),indent=2))
    print({k:results.count(k) for k in ("pass","fail","blocked")})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace",action="store_true",help="Print raw Ollama output next to final answers")
    parser.add_argument("--extra",action="store_true",help="Evaluate a separate unfamiliar text fixture")
    parser.add_argument("--holdout",action="store_true",help="Run the separate library fixture")
    parser.add_argument("--save",action="store_true",help="Save summary for the local dashboard")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d, TestClient(create_app(d,client=Trace() if args.trace else None)) as c:
        dataset = "Library" if args.holdout else "Cold storage" if args.extra else "Original PDFs"
        result = run(c, args.extra, args.holdout, dataset if args.save else None)
        raise SystemExit(int(any(r!="pass" for r in result)))
