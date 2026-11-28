"""Centralized tool registry and schema definition layer for LocalRAG."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from src.agent.exceptions import NonexistentToolError
from src.tools import (
    answer_from_documents,
    compare_documents,
    generate_study_questions,
    get_document_info,
    list_documents,
    retrieve_passages,
    search_documents,
    summarize_document,
)


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: dict[str, Any]
    function: Callable[..., Any]


class ToolRegistry:
    """Manages tool schemas, documentation, and callable references."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        self._register_default_tools()

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        function: Callable[..., Any],
    ) -> None:
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            function=function,
        )

    def get_tool(self, name: str) -> ToolDefinition:
        if name not in self._tools:
            raise NonexistentToolError(f"Tool '{name}' is not registered.")
        return self._tools[name]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def list_tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def get_ollama_tools_schema(self) -> list[dict[str, Any]]:
        """Return tool definitions in the standard Ollama / OpenAI function format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self._tools.values()
        ]

    def get_prompt_tools_documentation(self) -> str:
        """Return markdown documentation of tools for system prompt injection."""
        lines = []
        for tool in self._tools.values():
            params_desc = []
            props = tool.parameters.get("properties", {})
            required = set(tool.parameters.get("required", []))
            for p_name, p_info in props.items():
                req_str = " (required)" if p_name in required else " (optional)"
                params_desc.append(f"    - `{p_name}` ({p_info.get('type')}{req_str}): {p_info.get('description', '')}")
            
            p_text = "\n".join(params_desc) if params_desc else "    (No parameters required)"
            lines.append(f"- **`{tool.name}`**: {tool.description}\n  Parameters:\n{p_text}")
        return "\n\n".join(lines)

    def _register_default_tools(self) -> None:
        self.register(
            name="list_documents",
            description="List all indexed documents available in the LocalRAG collection.",
            parameters={
                "type": "object",
                "properties": {},
                "required": [],
            },
            function=list_documents,
        )

        self.register(
            name="get_document_info",
            description="Get metadata, chunk counts, and page availability for a specific document.",
            parameters={
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "Unique document ID or filename.",
                    },
                },
                "required": ["document_id"],
            },
            function=get_document_info,
        )

        self.register(
            name="search_documents",
            description="Search indexed documents using dense, BM25, or hybrid search with reranking.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords or specific question to search for.",
                    },
                    "document_id": {
                        "type": "string",
                        "description": "Optional document ID or filename to scope the search.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of passages to return (1 to 10).",
                    },
                    "retrieval_strategy": {
                        "type": "string",
                        "enum": ["hybrid_rerank", "bm25_rerank", "hybrid", "bm25", "dense"],
                        "description": "Optional retrieval strategy override.",
                    },
                },
                "required": ["query"],
            },
            function=search_documents,
        )

        self.register(
            name="retrieve_passages",
            description="Retrieve exact text passages from a specific document and page number or range.",
            parameters={
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "Target document ID or filename.",
                    },
                    "page_number": {
                        "type": "integer",
                        "description": "Specific 1-indexed page number.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of passages to return (default 5).",
                    },
                },
                "required": ["document_id"],
            },
            function=retrieve_passages,
        )

        self.register(
            name="summarize_document",
            description="Generate a comprehensive, structured summary of an indexed document.",
            parameters={
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "Target document ID or filename.",
                    },
                    "max_chunks": {
                        "type": "integer",
                        "description": "Number of representative sections to sample (default 6).",
                    },
                },
                "required": ["document_id"],
            },
            function=summarize_document,
        )

        self.register(
            name="compare_documents",
            description="Perform a technical comparison across two or more indexed documents.",
            parameters={
                "type": "object",
                "properties": {
                    "document_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of at least two document IDs or filenames to compare.",
                    },
                    "aspect": {
                        "type": "string",
                        "description": "The specific feature, concept, or architectural aspect to compare.",
                    },
                },
                "required": ["document_ids"],
            },
            function=compare_documents,
        )

        self.register(
            name="generate_study_questions",
            description="Generate challenging, concept-grounded study questions with source page references.",
            parameters={
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "Optional document ID or filename.",
                    },
                    "topic": {
                        "type": "string",
                        "description": "Specific topic or concept to generate questions for.",
                    },
                    "count": {
                        "type": "integer",
                        "description": "Number of questions to generate (default 5).",
                    },
                    "difficulty": {
                        "type": "string",
                        "enum": ["basic", "conceptual", "difficult", "mixed"],
                        "description": "Question difficulty level.",
                    },
                },
                "required": [],
            },
            function=generate_study_questions,
        )

        self.register(
            name="answer_from_documents",
            description="Answer a direct technical question backed strictly by retrieved document evidence.",
            parameters={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The technical question to answer.",
                    },
                    "document_id": {
                        "type": "string",
                        "description": "Optional document ID to scope retrieval.",
                    },
                },
                "required": ["question"],
            },
            function=answer_from_documents,
        )


# Global registry singleton
default_tool_registry = ToolRegistry()

