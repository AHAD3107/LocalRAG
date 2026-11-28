"""Unit tests for the LocalRAG agent orchestrator, tools, and conversation memory."""
import pytest
from unittest.mock import MagicMock, patch

from src.agent.agent_config import AgentConfig
from src.agent.conversation_manager import ConversationManager
from src.agent.exceptions import NonexistentToolError, ToolValidationError
from src.agent.orchestrator import AgentOrchestrator
from src.agent.tool_executor import ToolExecutor
from src.agent.tool_registry import ToolRegistry


@pytest.fixture
def test_registry():
    registry = ToolRegistry()
    registry._tools.clear()
    registry.register(
        name="dummy_tool",
        description="A dummy test tool.",
        parameters={
            "type": "object",
            "properties": {
                "param1": {"type": "string", "description": "A test string"},
                "limit": {"type": "integer", "description": "A test integer"},
            },
            "required": ["param1"],
        },
        function=lambda param1, limit=5: {"echo": param1, "limit": limit, "citation": "doc.pdf - Page 1"},
    )
    return registry


def test_tool_registry_registration_and_lookup(test_registry):
    assert test_registry.has_tool("dummy_tool")
    assert not test_registry.has_tool("unregistered_tool")
    tool = test_registry.get_tool("dummy_tool")
    assert tool.name == "dummy_tool"


def test_tool_executor_valid_arguments(test_registry):
    executor = ToolExecutor(test_registry)
    result, record = executor.execute("dummy_tool", {"param1": "test_value", "limit": 10})
    assert record.status == "success"
    assert result["echo"] == "test_value"
    assert result["limit"] == 10
    assert record.latency_ms >= 0


def test_tool_executor_missing_required_argument(test_registry):
    executor = ToolExecutor(test_registry)
    result, record = executor.execute("dummy_tool", {"limit": 10})
    assert record.status == "error"
    assert "error" in result
    assert "Missing required parameter 'param1'" in result["error"]


def test_tool_executor_invalid_argument_type(test_registry):
    executor = ToolExecutor(test_registry)
    result, record = executor.execute("dummy_tool", {"param1": "test", "limit": "not_an_int"})
    assert record.status == "error"
    assert "Validation Error" in result["error"]


def test_tool_executor_nonexistent_tool(test_registry):
    executor = ToolExecutor(test_registry)
    result, record = executor.execute("nonexistent_tool", {"param1": "test"})
    assert record.status == "error"
    assert "does not exist" in result["error"]


def test_conversation_manager_turn_tracking():
    cm = ConversationManager(max_turns=2)
    session_id = "test_sess_1"

    cm.add_user_message(session_id, "Hello")
    cm.add_assistant_message(session_id, "Hi there!")
    cm.add_user_message(session_id, "Question 2")
    cm.add_assistant_message(session_id, "Answer 2")

    history = cm.get_history_for_llm(session_id)
    assert len(history) == 4
    assert history[0]["content"] == "Hello"
    assert history[-1]["content"] == "Answer 2"

    # Truncation check
    cm.add_user_message(session_id, "Question 3")
    cm.add_assistant_message(session_id, "Answer 3")
    truncated_history = cm.get_history_for_llm(session_id)
    assert len(truncated_history) <= 4

    # Clear check
    cm.clear_session(session_id)
    assert len(cm.get_history_for_llm(session_id)) == 0


def test_orchestrator_direct_answer_flow(test_registry):
    cm = ConversationManager()
    config = AgentConfig(max_iterations=3)
    orchestrator = AgentOrchestrator(config=config, registry=test_registry, conversation_manager=cm)

    # Mock Ollama returning a direct conversational response without calling any tool
    mock_response = {
        "message": {
            "role": "assistant",
            "content": "Hello! I am your LocalRAG assistant.",
        }
    }

    with patch.object(orchestrator, "_call_ollama", return_value=mock_response):
        state = orchestrator.run("Hi", session_id="test_sess_direct")
        assert state.final_answer == "Hello! I am your LocalRAG assistant."
        assert state.step_count == 1
        assert len(state.records) == 0
        assert "Synthesizing final grounded response" in state.activity_log


def test_orchestrator_tool_invocation_flow(test_registry):
    cm = ConversationManager()
    config = AgentConfig(max_iterations=3)
    orchestrator = AgentOrchestrator(config=config, registry=test_registry, conversation_manager=cm)

    # Step 1: Model emits action block to call dummy_tool
    step1_response = {
        "message": {
            "role": "assistant",
            "content": '```json\n{"action": "dummy_tool", "parameters": {"param1": "knowledge_retrieved"}}\n```',
        }
    }
    # Step 2: Model formulates final answer using the observation
    step2_response = {
        "message": {
            "role": "assistant",
            "content": "Based on the retrieved knowledge, the answer is verified. Source: doc.pdf Page 1.",
        }
    }

    with patch.object(orchestrator, "_call_ollama", side_effect=[step1_response, step2_response]):
        state = orchestrator.run("Find knowledge", session_id="test_sess_tool")
        assert len(state.records) == 1
        assert state.records[0].tool_name == "dummy_tool"
        assert state.records[0].arguments["param1"] == "knowledge_retrieved"
        assert "doc.pdf - Page 1" in state.citations
        assert "Based on the retrieved knowledge" in state.final_answer


def test_orchestrator_anti_cycle_detection(test_registry):
    cm = ConversationManager()
    config = AgentConfig(max_iterations=5)
    orchestrator = AgentOrchestrator(config=config, registry=test_registry, conversation_manager=cm)

    # Model emits identical tool call repeatedly
    duplicate_response = {
        "message": {
            "role": "assistant",
            "content": '```json\n{"action": "dummy_tool", "parameters": {"param1": "loop"}}\n```',
        }
    }

    with patch.object(orchestrator, "_call_ollama", return_value=duplicate_response):
        state = orchestrator.run("Endless loop test", session_id="test_sess_loop")
        # Should execute once, detect cycle on iteration 2, and abort
        assert len(state.records) == 1
        assert any("redundant tool call" in a for a in state.activity_log)

