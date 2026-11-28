"""Configuration settings for LocalRAG Agent Orchestrator."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AgentConfig:
    """Configurable boundaries and parameters for the LocalRAG autonomous agent."""
    max_iterations: int = int(os.getenv("AGENT_MAX_ITERATIONS", "5"))
    timeout_seconds: float = float(os.getenv("AGENT_TIMEOUT_SECONDS", "60.0"))
    model: str = os.getenv("AGENT_MODEL", "llama3.2:1b")
    retrieval_strategy: str = os.getenv("AGENT_RETRIEVAL_STRATEGY", "hybrid_rerank")
    top_k: int = int(os.getenv("AGENT_TOP_K", "4"))
    max_history_turns: int = int(os.getenv("AGENT_MAX_HISTORY_TURNS", "10"))
    allow_multi_step: bool = True
    strict_tool_validation: bool = True

