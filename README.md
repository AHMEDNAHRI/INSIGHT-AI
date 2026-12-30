## Quick start for the tested demo

Use Python 3.12. On Apple Silicon use a recent macOS release. Dependency resolution was checked for macOS 15 arm64. The pinned FAISS wheel requires macOS 14 or newer on arm64. Runtime tests used Linux with Python 3.12 and CPU inference.

Open Terminal in the extracted folder containing start.py. Run the following once.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For generated answers, install and open Ollama, then run `ollama pull qwen2.5:3b`. Keep Ollama running. Upload, search and the retrieval dashboard can run without Qwen. First use needs internet for the MiniLM weights. If chat times out, see TEST-NOTES.md for CPU settings.

```bash
source .venv/bin/activate
python start.py
```

Visit http://127.0.0.1:8501 and stop both local services with Ctrl+C. The launcher uses ports 8000 and 8501. Use the manual commands below only if you prefer separate terminals.

1. In AI Workspace select data/evaluation/ai_knowledge_base.txt and data/evaluation/observatory.txt and click Process Documents. The observatory is fictional.
2. Check Document Explorer. In Semantic Search try "What is retrieval augmented generation?"
3. In AI Workspace select observatory.txt under Document scope. Ask "What color is the observatory dome?" and expand Sources.
4. For a calculation that runs without Ollama, upload data/evaluation/inventory.txt and select it under Document scope. Ask "How many valves are installed in total?" The answer should cite 9 inlet and 8 outlet valves.
5. Model Evaluation shows the included sample retrieval report, independent of your uploaded library. To regenerate it, run both commands below from an activated terminal.

```bash
export OMP_NUM_THREADS=1
python build_evaluation_index.py
python run_evaluation.py
```

The library persists in data/docmind. Clearing the library and chats deletes all uploaded documents and conversations after confirmation. Only use this app locally. The archive excludes model weights, virtual environments and user databases.

<p align="center">
  <img src="assets/docmind_github_banner.png" alt="INSIGHT AI Banner" width="100%">
</p>

<h1 align="center">INSIGHT AI</h1>

<p align="center">
  <strong>Intelligent Document Analysis powered by Retrieval-Augmented Generation</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-Application-red?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/FAISS-Vector_Search-blue" alt="FAISS">
  <img src="https://img.shields.io/badge/RAG-Enabled-purple" alt="RAG">
  <img src="https://img.shields.io/badge/LLM-Qwen_2.5-green" alt="Qwen">
</p>

---

## Overview

INSIGHT AI is a local, persistent document library. Streamlit sends uploads, searches and chat requests to FastAPI. The backend extracts pages, normalizes and chunks text, records it in SQLite, embeds it with all-MiniLM-L6-v2, and searches FAISS. SQLite FTS5 complements MiniLM with lexical matches. The chat service uses evidence-bound calculations and structured facts where available. For open-ended questions Qwen 2.5 3B through Ollama generates prose with supporting quotes. See [the evaluation report](docs/EVALUATION.md) for limitations and measured results.

![Original RAG pipeline](assets/rag_architecture.png)

## Install and run

Use Python 3.12 and install Ollama locally. Run the commands from the root of the repository.

```bash
cd INSIGHT-AI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
ollama serve
```

If Ollama is already running, leave it running. In another terminal run the following commands.

```bash
cd INSIGHT-AI
source .venv/bin/activate
ollama pull qwen2.5:3b
export OMP_NUM_THREADS=1
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Start the UI in a third terminal.

```bash
cd INSIGHT-AI
source .venv/bin/activate
python -m streamlit run app.py --server.address 127.0.0.1
```

Open [Streamlit](http://127.0.0.1:8501). First use downloads the pinned MiniLM revision unless already cached. Set HF_HUB_OFFLINE=1 only after caching. One OpenMP thread avoids a native FAISS/PyTorch runtime crash observed on macOS. The API and UI read .env. DOCMIND_API points the UI to the server. DOCMIND_CORS accepts comma-separated origins. OLLAMA_TIMEOUT is in seconds. Keep services on loopback.

### Windows (PowerShell)

```powershell
cd INSIGHT-AI
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
ollama serve
```

In a second terminal:

```powershell
ollama pull qwen2.5:3b
$env:OMP_NUM_THREADS = "1"
.venv\Scripts\python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

In a third terminal:

```powershell
.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

## Repository and persistence

| Path | Responsibility |
|---|---|
| app.py, assets/, .streamlit/ | Existing interface, artwork and theme |
| src/api/ | HTTP routes, schemas, limits and errors |
| src/storage/sqlite_store.py | Transaction boundaries, schema and statistics |
| src/ingestion/ | Loaders, chunking and saved-session import |
| src/embeddings/, src/retrieval/ | MiniLM, incremental FAISS and original evaluation store |
| src/generation/ | Persistent chat and original benchmark engine |
| src/dashboard/, src/evaluation/, data/evaluation/ | Independent evaluation workspace |
| tests/, test_pipeline.py, test_evaluation.py | Platform and regression tests |

DOCMIND_DIR defaults to data/docmind. Back up library.sqlite3 while stopped. Its schema uses PRAGMA user_version. Version 0 initializes version 1 transactionally. Unknown versions fail closed. Keep the existing version 1 directory. On SQLite builds with FTS5, startup adds and populates chunk_terms and installs insert/delete triggers without replacing chunks or messages.

| Table | Contents and relationships |
|---|---|
| documents | Integer ID, name, unique SHA-256 digest, JSON page text, creation and update times |
| chunks | Stable integer ID, document FK with cascade, page, text and creation time |
| conversations | ID, title, creation and update times |
| messages | ID, conversation FK with cascade, role, content and creation time |
| citations | Message FK with cascade and citation number form the key. Chunk FK becomes null on deletion. Source, page and score remain for history. |
| index_metadata | Singleton model revision, checksum, vector count and update time |
| imports | Completed legacy paths and timestamps |

On startup the importer reads data/vectorstore/state.json once per database and path. Set DOCMIND_LEGACY empty to disable. It groups pages by original filename, rechunks them and uses the original upload hash if the matching bytes can be verified. Without those bytes it hashes the saved pages, so a subsequent upload may duplicate legacy content. Same-name legacy files can be merged. Malformed imports roll back and log a warning for retry on restart. Legacy files remain untouched. Original in-memory chat had no saved transcript. New uploads retain extracted text only.

Each search, status check and library mutation takes a SQLite immediate transaction. The service verifies library.faiss against the committed checksum, model revision and vector count and reconciles IndexIDMap2 IDs against immutable chunk IDs. Only missing vectors are encoded in batches. Removed IDs are dropped. A new snapshot is flushed and atomically renamed before SQLite commits. Interrupted writes, missing files, checksum mismatches and revision changes trigger recovery from SQLite on the next operation. Rebuild forces re-embedding. Chat generation runs outside the lock and rechecks references before committing.

## API

[Swagger](http://127.0.0.1:8000/docs) and [OpenAPI](http://127.0.0.1:8000/openapi.json) describe request and response fields. POST requests require Content-Length. Errors return a detail field. Unknown records return 404, size violations 413, invalid input 422 and unavailable services 503.

| Method | Resource | Input or result |
|---|---|---|
| GET | /health | SQLite connectivity |
| GET | /documents | Library metadata |
| POST | /documents/upload | Multipart file, chunk_size (100–2000), overlap below size. Defaults 800 and 150. New 201, duplicate 200 |
| GET | /documents/{document_id} | Extracted pages |
| GET | /documents/{document_id}/chunks | Ordered passages |
| DELETE | /documents/{document_id} | Remove document and vectors, 204 |
| POST | /search | JSON query, optional document_id and top_k (1–20). Hybrid order with original cosine scores |
| POST | /chat | JSON question, optional document_id, top_k and conversation_id. Omitting ID creates a thread |
| GET | /conversations | Threads ordered by last update |
| POST | /conversations | JSON title or {}, 201 |
| GET | /conversations/{conversation_id}/messages | Ordered history with citations |
| DELETE | /conversations/{conversation_id} | Remove thread, 204 |
| GET | /index/status | Verify, recover and report snapshot |
| POST | /index/rebuild | Regenerate all vectors |
| GET | /statistics | Document, chunk, thread and message counts |

## Demonstration

1. Open AI Workspace. Upload a text PDF and a TXT or DOCX file. Process them, then repeat one upload to check duplicate handling.
2. Inspect pages in Document Explorer. Search for a distinctive phrase in Semantic Search and compare scores.
3. Ask a specific question in AI Workspace. Check the quoted answer against its sources. Start a new conversation and switch back.
4. Restart both Python processes. Verify the library and history. Delete one document, repeat the search and inspect the earlier citation. Clear Session requires confirmation and deletes all current documents and threads.
5. Run the evaluation commands below and visit Model Evaluation.

## Tests

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1
python -m pytest -q tests/test_platform.py test_evaluation.py
python -m pytest -q -rs tests/test_models.py test_pipeline.py
python -m pytest -q -rs
```

The first command after setup uses mocked models, real FAISS and SQLite, FastAPI TestClient and Streamlit AppTest. The second uses real MiniLM and checks Qwen when reachable. The final command runs both groups. pytest.ini excludes the standalone interactive examples test_rag.py and test_semantic_search.py from automatic collection. They require data/uploads/sample.txt and run directly with Python.

## Answer acceptance benchmark

Use the two original PDFs in ~/Downloads for the first command. The other fixtures are embedded and need no local files. Each run uses a temporary database. The optional save flag writes the latest local report for the Model Evaluation expander. Trace prints raw benchmark model responses when generation runs.

```bash
python evaluate_intelligence.py --save
python evaluate_intelligence.py --extra --trace
python evaluate_intelligence.py --holdout --trace
```

A nonzero exit indicates failed or blocked checks. Server-Timing on chat and upload exposes stage durations in milliseconds. Use Document scope in the sidebar to restrict ambiguous queries. Restart the backend to load updated code. Existing text and citation IDs stay in place. Legacy flattened category/cost tables are recognized at query time. New uploads also extract PDF grid cells and DOCX tables. Rebuilding the vector index alone cannot recover text missing from an old extraction.

## Retrieval Evaluation

INSIGHT AI includes a controlled retrieval benchmark using a dedicated knowledge base and 30 evaluation questions.

### Preliminary Results

| Metric | Result |
|---|---:|
| Evaluation Questions | 30 |
| Precision@3 | 30.0% |
| Recall@3 | 90.0% |
| Mean Reciprocal Rank | 0.900 |
| Average Retrieval Latency | 33.75 ms |

### Interpretation

The benchmark contains 27 answerable questions and 3 intentionally out-of-scope questions.

The out-of-scope questions have no relevant document chunks and are assigned zero retrieval scores in the reported aggregate metrics.

Each answerable question has one labeled relevant chunk. Consequently, Precision@3 cannot exceed approximately 33.3% for an individual answerable question when three chunks are retrieved.

These results describe retrieval performance on a small, controlled dataset. They do not establish performance on arbitrary documents or independently verify end-to-end answer accuracy.

Latency results are from a single benchmark run and should not be interpreted as a robust performance guarantee.

### Run the Retrieval Evaluation

```bash
python build_evaluation_index.py
python run_evaluation.py
```

## Answer Quality Evaluation

INSIGHT AI also includes answer-generation evaluation and an LLM-as-a-Judge workflow.

The evaluation dashboard provides:

- Groundedness scores
- Answer relevance scores
- Citation reference validity
- Citation coverage
- Generated-answer inspection
- Manual review fields

Run the evaluation scripts:

```bash
python evaluate_answers.py
ollama pull llama3.1:8b
python evaluate_quality.py
```

**Evaluation limitation:** LLM-generated quality scores are not independently verified factual-accuracy measurements. Citation reference validity confirms that citation identifiers exist, not that cited sources necessarily support every claim.

## Limitations and team review

- This single-user local service has no authentication. Use trusted local storage and documents. Clear Session sends individual deletes and does not erase legacy files. Deleting a document keeps earlier messages and source labels until the conversation is deleted.
- Uploads are limited to 20 MiB, four million extracted characters and 25,000 chunks per document. DOCX expanded contents are limited to 80 MiB. DOCX paragraphs and UTF-8 TXT have no reliable page numbers. Scans require external OCR.
- Verification reads the snapshot and chunk IDs per search. Writes and searches serialize. Large libraries or cold model downloads may exceed timeouts.
- Chat can reuse the previous question and cited document scope for follow-ups. Evidence is capped at 10,000 characters or 14,000 for summaries. It can miss valid paraphrases or choose irrelevant evidence. Citation checks and instruction filtering cannot prove relevance or guarantee immunity to prompt injection. The preserved evaluation scripts benchmark the original generation path separately.
- The test protocol, results and known limitations are in the [evaluation report](docs/EVALUATION.md).

## Origin and contributions

INSIGHT AI builds on DocMind AI by Youssef MOUHI (https://github.com/YoussefMouhi/DocMind-AI, commit bc9b8e3). The storage and ingestion, retrieval, grounded chat, API and Streamlit interface were integrated by the team through reviewed pull requests. The integration was AI-assisted: each member reviewed, tested and committed their own part under their own account.

## Author

**Youssef MOUHI**

Computer and Network Engineering — AI & Data Science

GitHub: [YoussefMouhi](https://github.com/YoussefMouhi)

---

<p align="center">
  © 2026 Youssef MOUHI. All rights reserved.
</p>

## GitHub Actions CI/CD

The workflow in `.github/workflows/ci-cd.yml` runs on branch pushes, pull requests, manual runs and tags starting with v. Python 3.12 checks dependencies, compiles the source, runs the offline API, storage, retrieval and UI tests, and produces a JUnit report. A passing run builds a source ZIP and SHA-256 checksum. Download the artifacts under Actions → INSIGHT AI CI and delivery → the selected run.

Only a pushed v tag triggers delivery. A separate job with repository contents write access verifies the checksum and creates a **draft GitHub Release**. Review the draft before publishing. No hosting service or external credentials are needed. No application is deployed to a server. GitHub's own source archives include every tracked file, so keep private documents and credentials out of Git.

### Enable in an existing clone

Copy the extracted project contents into the repository, including hidden folders. Preserve the existing .git directory. Review the changes and commit them on a branch, then push and open a pull request. GitHub Actions must be enabled in the destination repository. After merging, use a fresh version tag on the reviewed commit, for example:

```bash
git tag v1.0.0
git push origin v1.0.0
```

For a local CI rehearsal in a separate Python 3.12 virtual environment:

```bash
python -m pip install -r requirements-ci.txt
python -m pip check
python -m compileall -q src tests *.py
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 python -m pytest -q tests test_evaluation.py -m 'not real' --junitxml=report.xml
python package_release.py
```

The offline suite uses test doubles for model calls. Before publishing, run `OMP_NUM_THREADS=1 python -m pytest -q -rs` in the full application environment with Ollama running, Qwen installed and MiniLM available. Review skips and failures, including missing external PDFs. The offline check alone cannot confirm live model generation.
