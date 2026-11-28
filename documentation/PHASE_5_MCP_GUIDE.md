# LocalRAG Phase 5 — Model Context Protocol (MCP) Server Guide

## 1. What is the Model Context Protocol (MCP)?

The **Model Context Protocol (MCP)** is an open standard developed by Anthropic for connecting external AI models and applications to local and remote data sources, tools, and prompts. Rather than writing custom API wrappers for every AI tool, MCP standardizes how AI clients discover and invoke local functions securely.

## 2. Why LocalRAG Uses MCP

LocalRAG integrates MCP as an **independent interoperability layer**:
- External MCP hosts (e.g., Claude Desktop, Antigravity, Cursor, Windsurf) can connect to the local document index.
- Enables desktop AI agents to search your private technical PDFs, retrieve cited page excerpts, and summarize documents.
- Runs **100% locally on your machine via STDIO pipes** without exposing open network ports.
- Completely decoupled from FastAPI and Gradio; normal LocalRAG usage never requires an MCP host.

---

## 3. MCP Architecture

```mermaid
flowchart LR
    Host[External MCP Host / Client\ne.g. Claude Desktop, Antigravity] <-->|STDIO Pipes (JSON-RPC)| Server[LocalRAG MCP Server\nsrc.mcp.server]
    Server <--> Tools[Shared LocalRAG Tools\nsrc.tools]
    Tools <--> RAG[VectorIndex & Retrieval Pipeline\ndata/index & src.retrieval]
```

---

## 4. Exposed MCP Tools

The LocalRAG MCP server exposes 8 tools:

1. **`list_documents`**: Returns the list of all indexed technical documents with page counts and chunk statistics.
2. **`get_document_info`**: Detailed metadata, page list, and index status for a specific document ID or filename.
3. **`search_documents`**: Performs dense, BM25, or hybrid search with reranking. Returns passages, citations, and scores.
4. **`retrieve_passages`**: Deterministic retrieval of exact passages by document and page number.
5. **`summarize_document`**: Evidence-backed executive summary of an indexed document.
6. **`compare_documents`**: Comparative technical analysis across two or more indexed documents.
7. **`generate_study_questions`**: Conceptual, analytical, and difficulty-rated questions with source page anchors.
8. **`get_retrieval_status`**: Operational health check for the vector index, Ollama service, and active model.

---

## 5. Windows Host Configuration

To connect LocalRAG to an MCP-compatible host (such as Claude Desktop or Antigravity), add the following configuration to your host's config file (e.g. `%APPDATA%\Claude\claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "localrag": {
      "command": "E:\\LocalRAG\\.venv\\Scripts\\python.exe",
      "args": [
        "-m",
        "src.mcp.server"
      ],
      "cwd": "E:\\LocalRAG"
    }
  }
}
```

### Configuration Parameters:
- `command`: Absolute path to the Python executable inside your `.venv`.
- `args`: Runs the server module `src.mcp.server`.
- `cwd`: Project root directory (`E:\LocalRAG`).

---

## 6. How the Host Launches the Server

1. The MCP host launches the Python process as a background child process using the STDIO transport.
2. Communication occurs over standard input (`stdin`) and standard output (`stdout`) using JSON-RPC 2.0 frames.
3. The server immediately completes the MCP initialization handshake.
4. The host sends `tools/list` to discover available LocalRAG tools.
5. When the user asks a question about documents, the host sends `tools/call` with the validated parameters.
6. Diagnostic logs are streamed strictly to `stderr`, ensuring `stdout` remains unpolluted.

---

## 7. Example Tool Invocations

### Example 1: Search Documents
**JSON-RPC Request:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "search_documents",
    "arguments": {
      "query": "CUBIC congestion control formula",
      "top_k": 3
    }
  }
}
```

**JSON-RPC Response:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "Found 3 passages:\n[computer_networks_protocols.pdf - Page 3]: W_cubic(t) = C * (t - K)^3 + W_max..."
      }
    ],
    "isError": false
  }
}
```

---

## 8. Offline Execution & Security

- **100% Offline**: Requires no internet connectivity after Python dependencies and Ollama models are installed.
- **Read-Only**: The MCP server is strictly read-only. It cannot delete documents, modify indexes, execute arbitrary Python code, or run shell commands.
- **Untrusted Input Handling**: Document text is treated as passive data. Prompt injections contained inside PDF documents cannot elevate permissions or trigger external commands.
- **Path Isolation**: The server only operates on documents indexed in `data/index/` and `data/documents/`. Arbitrary filesystem path traversal is rejected.

---

## 9. Troubleshooting

| Symptom | Cause | Solution |
|---|---|---|
| MCP Client fails to initialize | Python path incorrect | Verify `E:\LocalRAG\.venv\Scripts\python.exe` exists and is executable. |
| Host reports JSON-RPC parsing error | Server printed to stdout | Ensure no `print()` statements exist in server code. All logs must go to `sys.stderr`. |
| `search_documents` returns error | Ollama service is not running | Start Ollama (`ollama serve`) or check `http://127.0.0.1:11434`. |
| Tool returns empty passages | Query does not match document | Try broader keywords or use `list_documents` to verify available files. |

