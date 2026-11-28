# LocalRAG Phase 5 — Intelligent Agent Assistant Guide

## 1. What is the LocalRAG Agent Assistant?

The LocalRAG Agent Assistant transforms the repository from a single-shot Question-Answering system into an autonomous, tool-using assistant. Instead of only querying the dense vector database with the raw prompt, the assistant:
1. Analyzes the user's intent.
2. Identifies whether technical documentation or specialized analysis is required.
3. Selects and parameterizes the appropriate tool(s) from the LocalRAG tool registry.
4. Synthesizes observations across multi-step iterations.
5. Formulates a grounded, factual response with explicit source and page citations.
6. Abtains defensively when documentation is unavailable or questions are unanswerable.

All operations execute **100% offline and locally** on Windows with zero cloud telemetry.

---

## 2. Interaction Modes in the Gradio Frontend

The user interface (`frontend/app.py`) provides two distinct operational modes:

### Mode 1: Direct RAG (Baseline)
- The traditional single-shot pipeline:
  - Embeds the query using `nomic-embed-text`.
  - Performs hybrid sparse/dense retrieval with Cross-Encoder reranking.
  - Streams tokens directly from Ollama via Server-Sent Events (SSE).
- Recommended for fast, single-turn factual queries where no multi-document synthesis is needed.

### Mode 2: Agent Assistant (New in Phase 5)
- Multi-step reasoning loop (configurable up to 5 tool calls).
- Autonomous tool execution: searches, summarizes, compares documents, and generates curriculum questions.
- Displays a live **Assistant Activity** panel showing every step taken (e.g. *"Searching Unit 1 for 'scoping'..."*, *"Retrieving page 4 from 'computer_networks_protocols.pdf'"*).
- Formulates grounded answers and surfaces citations with page numbers.

---

## 3. Available Agent Tools

| Tool Name | Category | Description | Primary Parameters |
|---|---|---|---|
| `list_documents` | Document Management | Returns all indexed documents with page and chunk counts. | None |
| `get_document_info` | Document Management | Detailed metadata and page numbers for a document. | `document_id` (str) |
| `search_documents` | Retrieval | Scoped or corpus-wide dense/BM25/hybrid search with reranking. | `query` (str), `document_id` (str, optional), `top_k` (int) |
| `retrieve_passages` | Extraction | Deterministic retrieval of exact chunks by document ID and page. | `document_id` (str), `page_number` (int), `limit` (int) |
| `summarize_document` | Intelligence | Representative chunk-sampled executive summary. | `document_id` (str), `max_chunks` (int) |
| `compare_documents` | Intelligence | Multi-document comparison on key themes and architectural contrasts. | `document_ids` (list[str]), `aspect` (str) |
| `generate_study_questions` | Intelligence | Formulates conceptual, analytical, and difficulty-rated questions with page anchors. | `document_id` (str, optional), `topic` (str), `count` (int), `difficulty` (str) |
| `answer_from_documents` | Intelligence | Grounded question answering with calibrated defensive abstention. | `question` (str), `document_id` (str, optional) |

---

## 4. Conversation Memory & Context Management

The agent maintains short-term session memory via `src/agent/conversation_manager.py`:
- **Session IDs**: User turns are grouped by a unique session identifier.
- **Context Preservation**: Follow-up questions (e.g. *"Explain the third question in detail"*) resolve context against earlier dialogue turns.
- **Context Window Management**: History automatically caps at the last 10 conversational turns to prevent model context window overflow.
- **Clear Conversation**: Clicking **Clear Conversation** in the UI resets the session state.

---

## 5. Configuration & Bounding Parameters

All agent boundaries can be configured via environment variables or the UI accordion:

| Parameter | Environment Variable | Default | Purpose |
|---|---|---|---|
| Max Iterations | `AGENT_MAX_ITERATIONS` | `5` | Maximum number of tool execution cycles per query |
| Timeout | `AGENT_TIMEOUT_SECONDS` | `60.0` | Maximum wall-clock execution time in seconds |
| Agent Model | `AGENT_MODEL` | `llama3.2:1b` | Local Ollama model used for reasoning and tool selection |
| Retrieval Strategy | `AGENT_RETRIEVAL_STRATEGY` | `hybrid_rerank` | Strategy used by search tools (`hybrid_rerank`, `bm25_rerank`, `hybrid`, `bm25`, `dense`) |
| Top K | `AGENT_TOP_K` | `4` | Default number of passages returned by retrieval tools |
| Max History Turns | `AGENT_MAX_HISTORY_TURNS` | `10` | Maximum dialogue turns retained in short-term memory |

