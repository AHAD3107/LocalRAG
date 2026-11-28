# LocalRAG Phase 5 — Architecture & Implementation Plan

## 1. Vision & Executive Summary

Phase 5 transitions LocalRAG from an ad-hoc document QA system into an intelligent, autonomous, offline-first AI assistant. The system gains the capability to reason over user intent, choose between immediate answering and tool execution, call multiple local tools iteratively, synthesize disparate technical evidence, and report citations with fine-grained page provenance.

All operations remain strictly 100% offline, local-first, and private.

```mermaid
graph TD
    User([User Request]) --> UI[Gradio Assistant Interface]
    UI --> Router{Mode Selector}
    
    Router -->|Direct RAG| DirectPipeline[Legacy Direct RAG Pipeline]
    DirectPipeline --> DirectAns[Grounded Response + Citations]
    
    Router -->|Agent Assistant| ConvMgr[Conversation & Session Memory]
    ConvMgr --> Orchestrator[Agent Orchestration Engine]
    
    subgraph Agent Loop ["Controlled Agent Execution Loop (Max 5 Steps)"]
        Orchestrator <--> LLM[Local Ollama LLM]
        Orchestrator --> ToolVal[Tool & Argument Validator]
        ToolVal --> ToolExec[Tool Executor]
        ToolExec --> ToolReg[LocalRAG Tool Registry]
        
        subgraph Tool Suite ["LocalRAG Tool Suite"]
            ToolReg --> T1[list_documents]
            ToolReg --> T2[get_document_info]
            ToolReg --> T3[search_documents]
            ToolReg --> T4[retrieve_passages]
            ToolReg --> T5[summarize_document]
            ToolReg --> T6[compare_documents]
            ToolReg --> T7[generate_study_questions]
            ToolReg --> T8[answer_from_documents]
        end
        
        ToolSuite --> RAGCore[Existing RAG Engine & VectorIndex]
        ToolExec --> Obs[Observation Feedback]
        Obs --> Orchestrator
    end
    
    Orchestrator --> FinalResp[Final Grounded Answer + Tool Activity + Citations]
    
    subgraph MCP Layer ["Interoperability Layer (Optional)"]
        MCPHost([External MCP Host / Client]) -->|STDIO Transport| MCPServer[LocalRAG MCP Server]
        MCPServer --> ToolReg
    end
```

---

## 2. Component Design & Directory Structure

```
src/
├── agent/
│   ├── __init__.py
│   ├── agent_config.py          # Agent hyper-parameters, limits, timeouts
│   ├── agent_state.py           # Execution state, action steps, traces
│   ├── conversation_manager.py  # Session memory, history buffer, context management
│   ├── exceptions.py            # Agent, tool validation, and timeout errors
│   ├── model_capability.py      # Ollama tool-calling capability evaluator
│   ├── tool_registry.py         # Declarative schema registry and dispatcher
│   ├── tool_executor.py         # Safe execution, sandboxing, input limits
│   └── orchestrator.py          # Controlled multi-turn loop and prompt generation
├── tools/
│   ├── __init__.py
│   ├── document_tools.py        # list_documents, get_document_info, search, retrieve_passages
│   └── intelligence_tools.py    # summarize, compare, study_questions, answer_from_docs
├── mcp/
│   ├── __init__.py
│   ├── server.py                # Official SDK FastMCP / low-level STDIO server
│   └── schemas.py               # MCP tool schemas and data types
```

---

## 3. Implementation Stages Roadmap

1. **Stage 5.0 — Audit & Baseline**: Completed. Baseline verified (161 passed tests).
2. **Stage 5.1 — Agent Orchestration Engine**: Build `src/agent/` state machine, loop controller, tool executor, exception hierarchy, and activity logger.
3. **Stage 5.2 — Local LLM Tool Calling Evaluation**: Profile `llama3.2:1b`, `llama3:8b`, `deepseek-coder:6.7b`, `qwen2.5-coder:1.5b`. Generate `documentation/PHASE_5_MODEL_COMPATIBILITY.md`.
4. **Stage 5.3 — Tool Registry & Intelligent Document Tools**: Implement all 8 tools calling existing services (`src.retrieval.pipeline`, `src.storage.vector_index`, etc.).
5. **Stage 5.4 — Conversation & Session Memory**: Session IDs, short-term conversational context, anaphora resolution support.
6. **Stage 5.5 — MCP Server & Interoperability**: Implement STDIO MCP server using Python MCP SDK, expose shared tools, test with programmatic client.
7. **Stage 5.6 — Agentic UI**: Update `frontend/app.py` with dual-mode switch (Direct RAG vs Agent Assistant), activity stream, and config panel.
8. **Stage 5.7 — Safety, Permissions & Offline Validation**: Read-only enforcement, input length limits, injection mitigation, offline runtime verification.
9. **Stage 5.8 — Comprehensive Evaluation & Regression Testing**: Unit tests, agent orchestration tests, MCP tests, hardware benchmarks.
10. **Stage 5.9 — Documentation & Final Deliverables**: Reports, user guides, and demo scripts.
