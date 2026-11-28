"""Safe, sandboxed execution environment for LocalRAG agent tools."""
from __future__ import annotations

import logging
import time
from typing import Any

from src.agent.agent_state import ToolCallRecord
from src.agent.exceptions import NonexistentToolError, ToolValidationError
from src.agent.tool_registry import ToolRegistry, default_tool_registry

logger = logging.getLogger(__name__)


class ToolExecutor:
    """Executes registered tools with strict argument validation and telemetry."""

    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or default_tool_registry

    def validate_arguments(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate and sanitize arguments against the tool schema."""
        tool = self.registry.get_tool(tool_name)
        schema = tool.parameters
        required_fields = set(schema.get("required", []))
        properties = schema.get("properties", {})

        if not isinstance(arguments, dict):
            raise ToolValidationError(f"Tool arguments must be a dictionary, got {type(arguments).__name__}")

        # Check required fields
        for field in required_fields:
            if field not in arguments:
                raise ToolValidationError(f"Missing required parameter '{field}' for tool '{tool_name}'")

        # Type checking and bounding
        sanitized = {}
        for key, val in arguments.items():
            if key not in properties:
                # Discard unknown parameters gracefully
                continue

            expected_type = properties[key].get("type")
            if expected_type == "string":
                if not isinstance(val, str):
                    val = str(val)
                # Bounding string length to prevent memory exhaustion
                sanitized[key] = val[:2000].strip()
            elif expected_type == "integer":
                try:
                    sanitized[key] = int(val)
                except (ValueError, TypeError):
                    raise ToolValidationError(f"Parameter '{key}' must be an integer, got {val}")
            elif expected_type == "array":
                if not isinstance(val, (list, tuple)):
                    raise ToolValidationError(f"Parameter '{key}' must be an array, got {type(val).__name__}")
                sanitized[key] = [str(item).strip() for item in val[:10]]
            else:
                sanitized[key] = val

        return sanitized

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> tuple[Any, ToolCallRecord]:
        """Execute a tool with error isolation and latency recording."""
        start_time = time.perf_counter()
        
        if not self.registry.has_tool(tool_name):
            err_msg = f"Tool '{tool_name}' does not exist. Available tools: {self.registry.list_tool_names()}"
            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                result={"error": err_msg},
                status="error",
                latency_ms=0.0,
                error_message=err_msg,
            )
            return {"error": err_msg}, record

        try:
            validated_args = self.validate_arguments(tool_name, arguments)
            tool = self.registry.get_tool(tool_name)
            result = tool.function(**validated_args)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=validated_args,
                result=result,
                status="success",
                latency_ms=round(elapsed_ms, 2),
            )
            return result, record

        except ToolValidationError as ve:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            err_msg = f"Validation Error: {ve}"
            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                result={"error": err_msg},
                status="error",
                latency_ms=round(elapsed_ms, 2),
                error_message=err_msg,
            )
            return {"error": err_msg}, record

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            logger.error("Unhandled error in tool '%s': %s", tool_name, exc, exc_info=True)
            err_msg = f"Execution Error in tool '{tool_name}': {exc}"
            record = ToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                result={"error": err_msg},
                status="error",
                latency_ms=round(elapsed_ms, 2),
                error_message=err_msg,
            )
            return {"error": err_msg}, record

