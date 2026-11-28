# LocalRAG Phase 5 — Local LLM Tool Calling & Model Compatibility Report

## Executive Summary

As mandated by Stage 2, all 4 installed chat models in the local environment (`E:\LocalRAG`) were subjected to empirical tool-calling evaluation against Ollama API (`v0.5.x` / native Windows).

### Evaluation Verdict:
**None of the currently installed local models natively support reliable structured tool calling via the Ollama `/api/chat` `tools` parameter.**

- `llama3:8b` and `deepseek-coder:6.7b` explicitly reject the `tools` API parameter with `HTTP 400: model does not support tools`.
- `llama3.2:1b` and `qwen2.5-coder:1.5b` accept the `tools` parameter in Ollama, but fail to reliably generate structured `tool_calls`. Instead, they emit unparsed markdown code blocks (` ```json ... ``` `) in the message `content` or hallucinate invalid tool schemas.

---

## 1. Empirical Model Test Results

| Model Name | Parameter Size | Ollama Tools API Support | Test 1: Tool Selection | Test 2: Search Query Args | Test 3: Multi-Param Extraction | Test 4: Conversational Fallback | Test 5: Sequential Grounding | Mean Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| `llama3.2:1b` | 1.23 B | Semi-supported (Untemplated) | **FAIL** (Emitted string) | **FAIL** (Schema hallucination) | **FAIL** (Unparsed) | **PASS** (Direct text) | **PASS** (Grounding) | 1,855.10 ms |
| `qwen2.5-coder:1.5b` | 1.54 B | Semi-supported (Untemplated) | **FAIL** (Raw markdown JSON) | **FAIL** (Empty tool_calls) | **FAIL** (Unparsed) | **PASS** (Direct text) | **FAIL** (Did not ground) | 5,508.62 ms |
| `llama3:8b` | 8.03 B | **UNSUPPORTED** (HTTP 400) | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | 224.53 ms |
| `deepseek-coder:6.7b` | 6.74 B | **UNSUPPORTED** (HTTP 400) | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | 43.44 ms |

---

## 2. Failure Mode Analysis

### 2.1 Native API Rejection (`llama3:8b` & `deepseek-coder:6.7b`)
- Error Response:
  ```json
  {"error": "registry.ollama.ai/library/llama3:8b does not support tools"}
  ```
- **Root Cause**: The installed `llama3:8b` and `deepseek-coder:6.7b` models lack the special tool-calling Jinja chat template tags introduced in Ollama v0.3+. (Tool calling in Llama 3 was officially standardized in `llama3.1:8b`, not the original `llama3:8b`).

### 2.2 Content-Embedded JSON vs. Structured Calls (`llama3.2:1b` & `qwen2.5-coder:1.5b`)
- When presented with tool schemas, `qwen2.5-coder:1.5b` generates:
  ```
  ```json
  {
    "name": "list_documents",
    "arguments": {}
  }
  ```
  ```
  This is returned inside `message.content`, while `message.tool_calls` remains an empty array `[]`.
- `llama3.2:1b` attempted to call `list_documents` when asked to search for backpropagation algorithms, passing malformed arguments:
  ```json
  {"id": "call_2jlkbhlb", "function": {"name": "list_documents", "arguments": {"List": "[{query: 'backpropagation'}]"}}}
  ```

---

## 3. Engineering Solution & Dual-Engine Architecture

To deliver a genuinely functional agent without fabricating results or relying on brittle native Ollama tool-calling:

1. **Dual Dispatch Strategy in Orchestrator**:
   - **Engine A (Native Ollama Tool Calling)**: Used if an officially compatible tool-calling model (such as `llama3.1:8b` or `qwen2.5:7b`) is configured by the user.
   - **Engine B (Robust JSON Structured Dispatcher with AST Parsing)**: A specialized system prompt format that instructs `llama3.2:1b` and other models to emit a strict JSON action block:
     ```json
     {"action": "search_documents", "parameters": {"query": "backpropagation"}}
     ```
     The agent orchestrator parses both native `tool_calls` AND regex/AST-extracted action blocks, validating them against the shared tool schema before execution.
2. **Preserve Direct RAG Baseline**:
   - Direct RAG remains the default, 100% stable mode.
   - Agent mode is an optional, robust assistant mode with automatic fallback.
