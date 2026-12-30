# INSIGHT AI demo verification

The source is based on the uploaded INSIGHT-AI-main.zip. No remote changes were made.

## What changed

- start.py launches the API and Streamlit together on loopback. The README includes a quick start and demo questions.
- The sidebar and footer now identify INSIGHT AI. The original artwork remains in assets. The overview identifies Qwen as configured, since connecting to FastAPI alone cannot prove Ollama is running.
- The clear action names the library and chats it removes. Confirmation is still required.
- Fixed the missing index-building step on the empty evaluation page and updated Streamlit width settings.
- Added a fictional observatory sample and the measured retrieval report. The report is independent of the user's database.

## Checks

Python 3.12 on Linux with CPU inference, Streamlit 1.66.1, FAISS 1.16.1 and PyTorch 2.16.0. The test environment used compatible packages and a local cache of the pinned MiniLM model. The original dependency pins were checked separately by resolving for macOS 15 arm64. This does not verify native installation on a Mac.

Both services started and stopped with the launcher. Browser checks covered overview, TXT upload, duplicate detection, extracted text, semantic search and evaluation. The included retrieval benchmark produced precision@3 of 30%, recall@3 of 90% and MRR of 0.900 over 30 questions. These figures do not measure generated answer accuracy. The original external PDF acceptance fixtures were unavailable.

If chat reports a model error, check that Ollama is running and that ollama list includes qwen2.5:3b. Free memory by closing unused applications. On a CPU-limited machine try DOCMIND_CPU_THREADS=2 and OLLAMA_TIMEOUT=160 in .env before startup. Leave the thread count blank to keep Ollama defaults. Search still works without Ollama.
The fictional inventory.txt example returned 17 valves with a citation to the correct file. This calculation uses the structured evidence logic and does not depend on Qwen.

## Limitation observed with live generation

The full test run with Ollama 0.6.8 and Qwen 2.5 3B had 53 passes, one skipped external PDF test and one failed live Qwen test. The model loaded after freeing memory but generation timed out at 90 seconds. A second request with two CPU threads also exceeded 160 seconds. The optional settings are troubleshooting controls, not a verified fix for this machine. Use inventory.txt for a reproducible demo. The failure message now identifies model, memory and timeout checks. The CPU-only test host does not predict Mac inference speed.
