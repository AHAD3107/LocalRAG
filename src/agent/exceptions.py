"""Exceptions for LocalRAG Agent Orchestration and Tool Execution."""
from __future__ import annotations


class AgentException(Exception):
    """Base exception for all agent-related failures."""


class ToolExecutionError(AgentException):
    """Raised when a registered tool fails during runtime execution."""


class ToolValidationError(AgentException):
    """Raised when tool arguments do not conform to the expected schema."""


class NonexistentToolError(AgentException):
    """Raised when an agent attempts to invoke an unregistered tool."""


class MaxIterationsExceededError(AgentException):
    """Raised when the agent reaches the maximum allowable reasoning iterations."""


class AgentTimeoutError(AgentException):
    """Raised when agent execution exceeds the configured timeout."""

