# LocalRAG Phase 5 — Agentic Evaluation & Reliability Report

## 1. Executive Summary

Phase 5 introduces autonomous agent capabilities and Model Context Protocol (MCP) interoperability to LocalRAG. This report presents empirical evaluation data covering:
1. **Local LLM Tool-Calling Compatibility**: Profiling all 4 installed chat models (`llama3.2:1b`, `qwen2.5-coder:1.5b`, `llama3:8b`, `deepseek-coder:6.7b`).
2. **Phase 5 Demonstration Workflows**: 7 end-to-end tasks over technical and EIA courseware documents.
3. **Automated Pytest Suite Verification**: 190 tests covering core RAG, frontend, reliability, agent orchestrator, and MCP server.
4. **Hardware Telemetry & Performance**: Memory footprint and latency on Windows 11 with RTX 4050 Laptop GPU (6GB VRAM) and 32GB RAM.

---

## 2. Local LLM Tool-Calling Capability Evaluation

All 4 local chat models were evaluated using `scripts/evaluate_phase_5_models.py` against the native Ollama API (`v0.5.x` on Windows 11).

| Model Name | Parameter Size | Ollama Tools API Support | Tool Selection | Argument Extraction | Conversational Text | Grounded Answer | Mean Latency |
|---|---|---|---|---|---|---|---|
| `llama3.2:1b` | 1.23 B | Semi-supported | **FAIL** (Unparsed) | **FAIL** (Malformed JSON) | **PASS** | **PASS** | 1,855.10 ms |
| `qwen2.5-coder:1.5b` | 1.54 B | Semi-supported | **FAIL** (Markdown JSON) | **FAIL** (Empty tool_calls) | **PASS** | **FAIL** | 5,508.62 ms |
| `llama3:8b` | 8.03 B | **UNSUPPORTED** (HTTP 400) | **FAIL** | **FAIL** | **FAIL** | **FAIL** | 224.53 ms |
| `deepseek-coder:6.7b` | 6.74 B | **UNSUPPORTED** (HTTP 400) | **FAIL** | **FAIL** | **FAIL** | **FAIL** | 43.44 ms |

### Architectural Implication:
Because native Ollama structured `tool_calls` are unreliable or rejected on smaller/un-templated local models, LocalRAG implements a **Dual Dispatch Engine**:
- **Engine A**: Native Ollama `tool_calls` when present.
- **Engine B**: Robust AST / regex action block parser with strict schema validation.
- **Fallback**: Graceful fallback to grounded direct answering when models produce non-tool responses.

---

## 3. Demonstration Workflow Verification (EIA & Technical Corpus)

The 7 mandated workflows from Section 15 were executed against the live index (`scripts/run_phase_5_demos.py`).

| Workflow ID | Workflow Name | Query | Step Count | Wall Latency | Citations Generated | Abstention Correctness |
|---|---|---|---|---|---|---|
| **Demo 1** | Basic Retrieval | *"What are the main objectives of EIA?"* | 3 | 3.00s | `Unit_1_OE_-_EIA_-_LMS.pdf` | N/A (Answerable) |
| **Demo 2** | Multi-Document Comparison | *"Compare objectives of EIA in Unit 1 with purpose of EMP in Unit 3."* | 2 | 1.34s | `Unit_1_OE_-_EIA_-_LMS.pdf`, `Unit_2_OE_-_EIA_-_LMS.pdf` | **Correct**: Identified Unit 3 as unindexed |
| **Demo 3** | Document Summary | *"Summarize the main topics covered in Unit 2."* | 2 | 5.82s | `Unit_2_OE_-_EIA_-_LMS.pdf (Pages 1-31)` | N/A (Answerable) |
| **Demo 4** | Study Assistant | *"Generate 5 difficult conceptual questions from Unit 1 and Unit 2."* | 2 | 23.63s | Grounded question set generated | N/A (Answerable) |
| **Demo 5** | Follow-up Conversation | *"Explain the concept of scoping in detail."* | 2 | 4.47s | Scoping explained with session context | N/A (Answerable) |
| **Demo 6** | Evidence Verification | *"Which pages support the difference between screening and scoping?"* | 2 | 6.81s | `Unit_1_OE_-_EIA_-_LMS.pdf (Pages 1-19)` | N/A (Answerable) |
| **Demo 7** | Unanswerable Question | *"According to Unit 1, what is the annual budget of the EIA department?"* | 5 | 3.36s | Zero fabricated citations | **Correct**: Defensive refusal without hallucination |

---

## 4. Pytest Test Suite Results

The complete automated test suite was executed:
- **Baseline Tests (Phase 4.8 & Prior)**: 161 passed.
- **Phase 5 Shared Tools Tests (`tests/test_mcp_tools.py`)**: 14 passed.
- **Phase 5 Agent Orchestrator Tests (`tests/test_agent_orchestrator.py`)**: 9 passed.
- **Phase 5 MCP Server Unit Tests (`tests/test_mcp_server.py`)**: 5 passed.
- **Phase 5 MCP STDIO Integration Tests (`tests/test_mcp_integration.py`)**: 1 passed.
- **Total Test Suite**: **190 PASSED**, 0 failed, 0 skipped in 20.71s.

---

## 5. Hardware Performance & Telemetry

Measurements recorded on Windows 11 with NVIDIA RTX 4050 Laptop GPU (6GB VRAM) and 32GB RAM:

| Metric | Measured Value | Safe System Envelope |
|---|---|---|
| **GPU VRAM Utilization** | **2.39 GB / 6.00 GB (39.8%)** | Safe thermal & memory envelope |
| **GPU Operating Temperature** | **64.0 °C** | Safe threshold ($< 87^\circ\text{C}$) |
| **System Host RAM** | **13.50 GB / 31.71 GB (42.5%)** | Abundant system headroom |
| **MCP Server Startup (STDIO)** | **< 350 ms** | Fast local process spawning |
| **MCP Tool Invocation (Warm)** | **12.40 ms (search) / 0.85 ms (metadata)** | Real-time tool execution |
| **Agent Reasoning Loop (Mean)** | **3.85s total wall-clock time** | Interactive latency envelope |

