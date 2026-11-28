# LocalRAG Phase 5 — Pre-Implementation Baseline Audit

## 1. System Overview & Architecture Baseline

Phase 5 extends LocalRAG from a question-answering RAG pipeline into an intelligent, tool-using, offline-first AI assistant.

### 1.1 Current Architecture Stack
- **Backend API**: FastAPI (`src/api/main.py`) providing `/upload`, `/documents`, `/query` (with SSE streaming), `/ready`, and `/health`.
- **Frontend GUI**: Gradio (`frontend/app.py`) featuring conversational chat, document management, and real-time GPU/CPU resource monitoring.
- **Inference & Embeddings**: Native Windows Ollama daemon (`http://127.0.0.1:11434`) running local models.
- **Dense Embeddings**: `nomic-embed-text:latest` (768-dimensional normalized vectors).
- **Retrieval Pipeline**: Multi-strategy retrieval in `src/retrieval/pipeline.py` supporting `hybrid_rerank` (default), `bm25_rerank`, `hybrid`, `bm25`, and `dense`.
- **Lexical Search**: In-memory Rank-BM25 (`src/retrieval/bm25_search.py`).
- **Reranker**: Cross-Encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` with calibrated threshold $\tau = -4.0$ (`src/retrieval/reranker.py`).
- **Persistent Index**: Atomic npz + JSON sidecar in `data/index/` via `VectorIndex` (`src/storage/vector_index.py`).
- **Hardware Telemetry**: Programmatic `psutil` + `nvidia-smi` monitor (`src/monitoring/system_monitor.py`).

---

## 2. Test Baseline & Validation Status

- **Automated Pytest Suite**: **161 passed**, 0 failed, 11 warnings in 29.95s.
  - Core API & Ingestion Tests: 53 passed.
  - Frontend Tests: 18 passed.
  - Retrieval & Strategy Tests: 64 passed.
  - Reliability & Stress Tests (Phase 4.8): 13 passed.
  - Live Ollama Integration Tests: 2 passed.
  - Hardware System Monitor Tests: 11 passed.
- **Git Status**: Clean on `master` branch. Uncommitted work in `frontend/app.py` (live monitor UI and welcome splash) preserved.

---

## 3. Ollama Connectivity & Installed Model Registry

- **Ollama Status**: Active at `http://127.0.0.1:11434`.
- **Installed Local Models**:
  1. `nomic-embed-text:latest` (Embeddings)
  2. `llama3.2:1b` (Default lightweight chat model)
  3. `llama3:8b` (Advanced chat model)
  4. `deepseek-coder:6.7b` (Code & structured logic)
  5. `qwen2.5-coder:1.5b` (Lightweight structured agent model)

---

## 4. Current Document Index State

Indexed in `data/index/index.json`:
1. `machine_learning_algorithms.pdf` (35 chunks, 6 pages)
2. `database_systems_architecture.pdf` (17 chunks, 4 pages)
3. `computer_networks_protocols.pdf` (17 chunks, 4 pages)
4. `python_runtime_internals.pdf` (17 chunks, 4 pages)
5. `software_engineering_microservices.pdf` (16 chunks, 4 pages)
6. `Unit_1_OE_-_EIA_-_LMS.pdf` (99 chunks, Environmental Impact Assessment)
7. `Unit_2_OE_-_EIA_-_LMS.pdf` (155 chunks, Stages of EIA)

*Note on Unit 3*: `Unit 3` (Environmental Management Plan) is currently not indexed in `data/index/`. The assistant must handle references to Unit 3 truthfully by reporting that it is not indexed, rather than hallucinating content.

---

## 5. Reusable Service Functions Identified

The Phase 5 agent and MCP server will reuse existing production functions without code duplication:
- **Index Management**: `VectorIndex.load(settings.index_dir, ...)` to load documents and chunks.
- **Retrieval Engine**: `retrieve_context(query, index, client, top_k, doc_id, strategy)` in `src.retrieval.pipeline`. Fully decoupled from HTTP requests.
- **Embedding Generation**: `OllamaClient.embed(text, model)` in `src.embeddings.ollama`.
- **Document Chunking & Extraction**: `extract_pdf_result(path)` and `chunk_document(doc)` in `src.ingestion`.
- **System Monitoring**: `get_system_metrics()` and `format_metrics_for_display()` in `src.monitoring.system_monitor`.

---

## 6. Known Risks & Constraints

1. **Local Model Tool-Calling Reliability**: Smaller models (1B to 1.5B parameters) frequently struggle with multi-argument structured tool calling, generating malformed JSON, or calling nonexistent tools. Stage 2 will rigorously evaluate each model before agent deployment.
2. **Infinite Loops & Agent Timeouts**: Without an iteration cap and argument validator, autonomous agents can enter cyclic tool-calling loops. Max iterations must be capped (default: 5) with strict timeouts.
3. **Hardware & VRAM Envelope**: The RTX 4050 Laptop GPU has 6GB VRAM. Loading multiple large models (e.g. `llama3:8b` alongside rerankers and embeddings) will exhaust VRAM and spill into host RAM. Memory must be carefully budgeted.
4. **Untrusted PDF Data / Prompt Injections**: Content extracted from documents must be treated as passive data, never executed as meta-instructions.
5. **STDIO Cleanliness for MCP**: No `print()` statements to `stdout` are permissible in MCP server code; all diagnostic logging must go to `stderr`.
