"""Live integration tests for LocalRAG MCP server via STDIO transport subprocess."""
import sys
from pathlib import Path
import pytest

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable


@pytest.mark.anyio
async def test_mcp_stdio_subprocess_session():
    """Verify live client-server interaction over standard STDIO pipes."""
    server_params = StdioServerParameters(
        command=PYTHON_EXE,
        args=["-m", "src.mcp.server"],
        cwd=str(PROJECT_ROOT),
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # Step 1: Initialize MCP session
            init_result = await session.initialize()
            assert init_result is not None
            assert init_result.server_info.name == "localrag"

            # Step 2: Tool discovery
            tools_response = await session.list_tools()
            tool_names = [t.name for t in tools_response.tools]
            assert "list_documents" in tool_names
            assert "search_documents" in tool_names
            assert "get_retrieval_status" in tool_names

            # Step 3: Tool invocation: get_retrieval_status
            call_res = await session.call_tool("get_retrieval_status", {})
            assert not call_res.is_error
            assert len(call_res.content) > 0
            text_payload = call_res.content[0].text
            assert "offline_mode" in text_payload
            assert "embedding_model" in text_payload

            # Step 4: Tool invocation: list_documents
            list_res = await session.call_tool("list_documents", {})
            assert not list_res.is_error
            assert len(list_res.content) > 0

