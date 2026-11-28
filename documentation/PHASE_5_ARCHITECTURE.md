# LocalRAG Phase 5 — System Architecture Specification

## 1. Architectural Philosophy

LocalRAG Phase 5 is constructed on four inviolable principles:
1. **Offline & Zero Cloud Dependencies**: All reasoning, embeddings, retrieval, and tool execution execute on the local machine without remote API calls.
2. **Reuse Existing RAG Core**: No secondary index or alternative retrieval pipeline. All document operations dispatch directly through `VectorIndex` and `src.retrieval.pipeline`.
3. **Defense in Depth**: Document chunks and LLM tool outputs are strictly treated as untrusted strings. Shell execution, write operations, and system alterations are fundamentally absent.
4. **Transparent Activity Visibility**: The UI surfaces structured execution steps (e.g. *"Searching document X"*, *"Retrieving page Y"*) while strictly concealing private internal chain-of-thought traces.

---

## 2. Core Subsystems

### 2.1 Agent Orchestrator (`src/agent/orchestrator.py`)
- Coordinates the multi-step reasoning loop between the user, the selected Ollama chat model, and the tool registry.
- Enforces hard execution boundaries:
  - `max_iterations = 5` (configurable up to 10)
  - `timeout_seconds = 60.0`
  - Per-tool argument type validation and bounding
  - Cycle detection (prevents identical consecutive tool calls)

### 2.2 Tool Registry & Execution Layer (`src/agent/tool_registry.py` & `src/agent/tool_executor.py`)
- Centralized registration point for all LocalRAG tools.
- Formats tool specifications according to the OpenAI / Ollama standard JSON Schema specification.
- Normalizes tool return values into compact JSON payloads with source page citations.
- Catches all tool execution exceptions and returns them as structured error observations to allow the LLM to self-correct.

### 2.3 Shared Tool Implementations (`src/tools/`)
The tool suite comprises two categories:
- **Document Management**:
  - `list_documents`: Returns document ID, filename, chunk count, and page range.
  - `get_document_info`: Detailed document metadata, page numbers, and index status.
  - `search_documents`: Scoped or corpus-wide dense/BM25/hybrid search with reranking.
  - `retrieve_passages`: Deterministic retrieval of exact chunks by document ID and page number.
- **Intelligence & Synthesis**:
  - `summarize_document`: Hierarchical, chunk-aware executive summary of a document.
  - `compare_documents`: Multi-document comparison on key themes and technical points.
  - `generate_study_questions`: Formulates conceptual, analytical, and difficulty-rated questions with page anchors.
  - `answer_from_documents`: Direct grounded question answering utilizing the calibrated retrieval pipeline.

### 2.4 Model Context Protocol (MCP) Server (`src/mcp/`)
- Adheres to the official Python Model Context Protocol specification.
- Exposes all shared tools over a clean STDIO transport for external MCP hosts (e.g., Claude Desktop, Antigravity).
- Completely decoupled from the FastAPI backend; launches as a standalone subprocess.

### 2.5 Dual-Mode User Interface (`frontend/app.py`)
- **Mode 1 (Direct RAG)**: Traditional single-shot retrieval and response generation.
- **Mode 2 (Agent Assistant)**: Multi-step reasoning with live activity stream, dynamic tool invocation feedback, and conversation history.
