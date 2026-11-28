"""Tests for LocalRAG Model Context Protocol (MCP) server."""
import pytest
from unittest.mock import patch, MagicMock

from src.mcp.server import create_mcp_server


@pytest.fixture
def server():
    return create_mcp_server()


@pytest.mark.anyio
async def test_mcp_server_initialization_and_tool_discovery(server):
    tools = await server.list_tools()
    tool_names = [t.name for t in tools]

    expected_tools = [
        "list_documents",
        "get_document_info",
        "search_documents",
        "retrieve_passages",
        "summarize_document",
        "compare_documents",
        "generate_study_questions",
        "get_retrieval_status",
    ]
    for expected in expected_tools:
        assert expected in tool_names, f"Tool '{expected}' not found in MCP server tool registry."


@pytest.mark.anyio
async def test_mcp_call_tool_list_documents(server):
    mock_docs = [
        {"document_id": "doc1", "filename": "test.pdf", "chunk_count": 5, "page_count": 2, "index_status": "indexed"}
    ]
    with patch("src.mcp.server._list_documents", return_value=mock_docs):
        result = await server.call_tool("list_documents", {})
        assert not result.is_error
        assert len(result.content) > 0
        assert "test.pdf" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_call_tool_get_document_info(server):
    mock_info = {
        "document_id": "doc1",
        "filename": "test.pdf",
        "chunk_count": 5,
        "page_count": 2,
        "pages_available": [1, 2],
        "index_status": "indexed",
    }
    with patch("src.mcp.server._get_document_info", return_value=mock_info):
        result = await server.call_tool("get_document_info", {"document_id": "doc1"})
        assert not result.is_error
        assert "doc1" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_call_tool_get_retrieval_status(server):
    with patch("src.mcp.server.VectorIndex.load") as mock_load, \
         patch("src.mcp.server.OllamaClient.is_available", return_value=True):
        mock_idx = MagicMock()
        mock_idx.chunks = [MagicMock(doc_id="d1"), MagicMock(doc_id="d2")]
        mock_load.return_value = mock_idx

        result = await server.call_tool("get_retrieval_status", {})
        assert not result.is_error
        assert "offline_mode" in result.content[0].text
        assert "ollama_available" in result.content[0].text


@pytest.mark.anyio
async def test_mcp_call_tool_search_documents(server):
    mock_search_res = {
        "query": "machine learning",
        "strategy_used": "hybrid_rerank",
        "result_count": 1,
        "results": [
            {
                "document_id": "doc1",
                "filename": "ml.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "score": 0.95,
                "text": "Supervised learning uses labeled training data.",
                "citation": "ml.pdf - Page 1",
            }
        ],
    }
    with patch("src.mcp.server._search_documents", return_value=mock_search_res):
        result = await server.call_tool("search_documents", {"query": "machine learning"})
        assert not result.is_error
        assert "Supervised learning" in result.content[0].text
        assert "ml.pdf - Page 1" in result.content[0].text

