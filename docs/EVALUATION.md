# INSIGHT AI evaluation report

This report describes how we test INSIGHT AI, what the tests showed and where the system is still limited. It covers four things: the automated test suite, retrieval quality, the quality of cited answers, and response times.

The figures below come from the integration runs of the project. Every figure can be reproduced with the commands in the last section. Live answers from Qwen need a local Ollama service; the results that depend on it are marked as such.

## 1. What we evaluate

| Area | Question we want to answer | Where it is tested |
|---|---|---|
| Ingestion and storage | Are documents extracted, chunked and saved correctly, without duplicates, and do they survive a restart? | `tests/test_platform.py` |
| Retrieval | Does a search return the right passages? | 30-question benchmark (`run_evaluation.py`) and the original-PDF search test |
| Grounded answers | Is every answer supported by a cited passage, and does the system refuse when there is no evidence? | `tests/test_intelligence.py`, `evaluate_intelligence.py` |
| API and interface | Do the 15 API routes and the five Streamlit pages work together? | `tests/test_platform.py` (including `test_frontend`) |
| Speed | How long do upload, search and chat take? | Timed runs through the API |

## 2. Test protocol

**Environment.** Python 3.12, MiniLM (`all-MiniLM-L6-v2`) embeddings with FAISS, SQLite with FTS5, one OpenMP thread (`OMP_NUM_THREADS=1`) to avoid a native crash during model loading, and Qwen 2.5 3B through a local Ollama service.

**Isolation.** Tests use temporary SQLite databases and temporary FAISS files. They never touch the real library.

**Test suite.** The suite checks, among other things:
- upload formats, cleaning, size limits and corrupted files;
- duplicate detection, restart and rollback;
- concurrent ingestion and FAISS recovery after corruption;
- conversation isolation between threads;
- arithmetic: invalid units and currencies, operands that do not match the source;
- the answer correction loop (one retry, then a "not enough evidence" message);
- DOCX tables;
- the Streamlit pages through Streamlit's `AppTest`.

**Evaluation sets.**
1. The original retrieval benchmark: a dedicated knowledge base and 30 questions (`data/evaluation/`).
2. Two fictional PDF documents (a solar pilot project and a rail project), used for 16 answer checks on amounts, percentages, names, thresholds and refusals. The PDFs are external inputs and are not stored in the repository.
3. Two synthetic fixtures: *cold storage*, which we used while developing, and *library renewal*, a held-out set written separately and not used for tuning.

**Pass criteria for an answer.** The answer must contain the expected fact, the citation must point to the right document and page, and for a question without evidence the system must answer that the information is not available, without inventing a source.

## 3. Results

### 3.1 Automated tests

55 tests are collected. In our latest run on Windows (Python 3.12, without Ollama and without the original PDF fixtures), 53 pass, none fail and 2 are skipped: the original-PDF regression test, which needs the two external PDFs, and the live Qwen test, which requires a running Ollama service. A skip is not counted as a pass. The two warnings are a Hugging Face notice about symbolic links on Windows, not an error in our code.

### 3.2 Retrieval benchmark

On the 30 questions of the original benchmark:

| Metric | Value |
|---|---:|
| Precision@3 | 0.300 |
| Recall@3 | 0.900 |
| MRR | 0.900 |
| Mean search latency | about 7 ms |

Recall@3 and MRR show that the relevant passage is almost always in the top three results, usually in first place. Precision@3 is low by construction when a question has fewer than three relevant chunks. These scores describe this benchmark only; they do not measure answer correctness.

On questions with page references in the two original PDFs, the first relevant page is found with an MRR@3 of 0.933.

### 3.3 Answer quality on the original PDFs

Before the improvements, a manual check of nine questions gave 3 correct answers out of 9. After the improvements, all 16 checks on the same documents pass. These results were obtained with the two PDF fixtures, which are external inputs and were not available for the latest Windows run.

| Question | Before | After |
|---|---|---|
| Battery manufacturer | Pass | Not specified in the document (solar, p. 2) |
| Actual production | Fail | No measurements; 162,000 kWh expected (solar, p. 2) |
| Panel allocation | Fail | 480,000 ÷ 1,200,000 = 40% (solar, p. 2) |
| Project brief | Fail | Five labelled bullets (solar, pp. 1–2) |
| Project manager | Pass | Sara Benali (rail, p. 1) |
| Alert threshold | Pass | Above 55 °C for ten consecutive minutes (rail, p. 1) |
| Sensor count | Fail | 48 + 12 = 60 (rail, p. 1) |
| Installation cost | Fail | 240,000 MAD (rail, p. 2) |
| Sensor allocation | Fail | 360,000 ÷ 900,000 = 40% (rail, p. 2) |

The other seven checks cover a 40% reduction in response time (60 to 36 minutes), an availability figure that is only a target, an unknown sensor manufacturer, the 300,000 MAD difference between two budgets, a question outside the documents, a question in French and a follow-up question kept inside its own conversation.

The answers above use deterministic operations or a refusal. None of them required a live Qwen completion.

| Evaluation set | Passed | Failed | Blocked |
|---|---:|---:|---:|
| Original PDFs | 16 | 0 | 0 |
| Cold storage (development fixture) | 10 | 0 | 1 |
| Library renewal (held-out fixture) | 8 | 0 | 2 |

"Blocked" means the case needed a live Qwen answer and the service was not reachable during that run. No completed answerable case was wrongly refused.

### 3.4 Short factual answers

A simple question over a single short passage ("What colour is Mars?" over "Mars is red.") exposed a failure. Qwen returned the correct answer but no supporting quote. Our validator then rejected the answer, and the user received "not enough evidence".

We fixed it for the case of one candidate passage made of short sentences: Qwen only decides whether the passage answers the question and picks one complete sentence. The service then checks that this sentence exists in the source before building the citation.

- The original and a paraphrased question both return the answer with its source.
- A question on the same subject that the passage does not answer ("What is the mass of Mars?") is refused.
- An unrelated question is rejected before the model is called.

These checks were run directly on the installed Qwen 2.5 3B weights. Running them through the HTTP service requires Ollama (see section 5).

### 3.5 Response times

Measured through the API on a development laptop, with cached model weights:

| Operation | Before | After |
|---|---:|---:|
| First upload, cold start | 5.28 s | 3.99 s |
| Upload, warm | 54 ms | 220 ms |
| Duplicate upload | 5.8 ms | 2.4 ms |
| Search (median) | 9 ms | 10 ms |
| Chat without the model (median) | not available | 12.6 ms |
| Chat with Qwen | not measured | not measured |

A cold start is dominated by loading the embedding model (about 3.9 s of the 4.0 s). The warm upload is slower than before because we now read table geometry and embed one more chunk. It stays well under a second. The duration of a live Qwen answer depends on the machine and has not been established.

## 4. Known limitations

- **Live Qwen is not certified.** The live HTTP test is skipped when Ollama is not running, and three benchmark cases were blocked for the same reason. Answer accuracy, retry frequency and the 15-second target need to be measured on a machine with Ollama.
- **The 90% target is not verified.** Only 8 of the 10 held-out cases could be confirmed.
- **The checks are automatic.** Regular expressions and document/page checks do not prove general factual accuracy.
- **Extraction is pattern-based.** Unusual layouts, ambiguous subjects and some languages can be missed. Scanned documents need OCR, which is not included.
- **Citations are guardrails, not proofs.** A cited passage can still be irrelevant, and filtering cannot guarantee protection against prompt injection.
- **Context is bounded.** Evidence is limited to about 10,000 characters (14,000 for summaries).
- **The service is for one local user.** There is no authentication. Keep it on the loopback address.
- **No reranking model.** We did not add a cross-encoder because the tests did not show a need for one.
- **Retrieval scores are specific to the benchmark.** They should not be read as answer accuracy.

## 5. How to reproduce

Prerequisites: Python 3.12, the project dependencies installed in `.venv`, and for the live checks Ollama running locally with the model pulled (`ollama pull qwen2.5:3b`). In PowerShell, from the project root:

```powershell
$env:OMP_NUM_THREADS = "1"

# Full test suite (the live Qwen test is skipped if Ollama is not running)
.venv\Scripts\python -m pytest -q -rs

# API and interface checks, plus the evaluation unit tests
.venv\Scripts\python -m pytest -q -rs -k "frontend or evaluation"

# Retrieval benchmark
.venv\Scripts\python build_evaluation_index.py
.venv\Scripts\python run_evaluation.py

# Answer evaluation (requires the two PDF fixtures and Ollama)
.venv\Scripts\python evaluate_intelligence.py --save
.venv\Scripts\python evaluate_intelligence.py --extra --trace
.venv\Scripts\python evaluate_intelligence.py --holdout --trace

# Live short-answer check (fails if Ollama is unreachable)
.venv\Scripts\python verify_short_facts.py
.venv\Scripts\python -m pytest -q -rs tests/test_models.py::test_qwen
```

Generated evaluation files are written locally and are ignored by Git.