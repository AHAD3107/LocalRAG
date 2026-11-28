"""State representations for agent execution cycles and activity tracking."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCallRecord:
    """Historical trace of a single tool invocation."""
    tool_name: str
    arguments: dict[str, Any]
    result: Any
    status: str = "success"  # "success" | "error" | "aborted"
    latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    error_message: str | None = None


@dataclass
class AgentState:
    """Overall execution state for a user request session."""
    session_id: str
    user_query: str
    step_count: int = 0
    records: list[ToolCallRecord] = field(default_factory=list)
    activity_log: list[str] = field(default_factory=list)
    final_answer: str = ""
    citations: list[str] = field(default_factory=list)
    abstained: bool = False
    total_latency_ms: float = 0.0

    def add_activity(self, activity: str) -> None:
        """Add a clean, user-facing summary string without exposing internal reasoning."""
        if activity and activity not in self.activity_log:
            self.activity_log.append(activity)

    def add_citation(self, citation: str) -> None:
        """Add a unique source page citation."""
        if citation and citation not in self.citations:
            self.citations.append(citation)

