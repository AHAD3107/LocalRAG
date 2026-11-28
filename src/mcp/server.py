"""Standalone Model Context Protocol (MCP) server for LocalRAG.

Exposes LocalRAG document retrieval and intelligence tools to compatible
AI agents and IDEs via standard STDIO transport.
"""
from __future__ import annotations

import json
import logging
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer

from config import settings
from src.embeddings.ollama import OllamaClient
from src.storage.vector_index import VectorIndex
from src.tools.document_tools import (
    get_document_info as _get_document_info,
    list_documents as _list_documents,
    retrieve_passages as _retrieve_passages,
    search_documents as _search_documents,
)
from src.tools.intelligence_tools import (
    compare_documents as _compare_documents,
    generate_study_questions as _generate_study_questions,
    summarize_document as _summarize_document,
)

# Route all logging strictly to stderr to keep stdout pristine for JSON-RPC
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("localrag.mcp")


def create_mcp_server() -> MCPServer:
    """Factory creating and configuring the LocalRAG MCPServer instance."""
    server = MCPServer(
        name="localrag",
        version="1.0.0",
        description="LocalRAG Offline Document Intelligence & Retrieval Engine",
    )

    @server.tool(
        name="list_documents",
        description="Return the list of indexed technical documents available in LocalRAG.",
    )
    async def list_documents() -> list[dict[str, Any]]:
        """List all indexed documents with page and chunk metadata."""
        return _list_documents()

    @server.tool(
        name="get_document_info",
        description="Retrieve comprehensive metadata, available pages, and chunk counts for a document.",
    )
    async def get_document_info(document_id: str) -> dict[str, Any]:
        """Get metadata for a specific document."""
        return _get_document_info(document_id)

    @server.tool(
        name="search_documents",
        description=(
            "Search indexed technical documents using dense vector, BM25, or hybrid search with reranking. "
            "Returns ranked passages with source citations and page numbers."
        ),
    )
    async def search_documents(
        query: str,
        document_id: str | None = None,
        top_k: int = 4,
        retrieval_strategy: str = "hybrid_rerank",
    ) -> dict[str, Any]:
        """Search indexed documents for relevant passages."""
        return _search_documents(
            query=query,
            document_id=document_id,
            top_k=top_k,
            retrieval_strategy=retrieval_strategy,
        )

    @server.tool(
        name="retrieve_passages",
        description="Retrieve exact, grounded passages from a specific document and page number.",
    )
    async def retrieve_passages(
        document_id: str,
        page_number: int | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        """Retrieve passages directly by document and page."""
        return _retrieve_passages(
            document_id=document_id,
            page_number=page_number,
            limit=limit,
        )

    @server.tool(
        name="summarize_document",
        description="Generate an evidence-backed summary of an indexed document using representative chunk sampling.",
    )
    async def summarize_document(
        document_id: str,
        max_chunks: int = 6,
    ) -> dict[str, Any]:
        """Summarize an indexed document."""
        return _summarize_document(document_id=document_id, max_chunks=max_chunks)

    @server.tool(
        name="compare_documents",
        description="Compare two or more indexed technical documents across key themes, architectures, or differences.",
    )
    async def compare_documents(
        document_ids: list[str],
        aspect: str = "core architecture and key differences",
    ) -> dict[str, Any]:
        """Compare multiple indexed documents."""
        return _compare_documents(document_ids=document_ids, aspect=aspect)

    @server.tool(
        name="generate_study_questions",
        description="Generate challenging, concept-grounded study questions with source page references.",
    )
    async def generate_study_questions(
        document_id: str | None = None,
        topic: str | None = None,
        count: int = 5,
        difficulty: str = "mixed",
    ) -> dict[str, Any]:
        """Generate study questions for curriculum review."""
        return _generate_study_questions(
            document_id=document_id,
            topic=topic,
            count=count,
            difficulty=difficulty,
        )

    @server.tool(
        name="get_retrieval_status",
        description="Check status and availability of LocalRAG index, Ollama service, and active retrieval strategies.",
    )
    async def get_retrieval_status() -> dict[str, Any]:
        """Return operational health of retrieval and inference services."""
        index_ok = False
        chunk_count = 0
        doc_count = 0
        try:
            index = VectorIndex.load(
                settings.index_dir,
                settings.embedding_model,
                settings.chunk_size,
                settings.chunk_overlap,
            )
            index_ok = True
            chunk_count = len(index.chunks)
            doc_count = len({c.doc_id for c in index.chunks})
        except Exception as exc:
            logger.warning("Index health check error: %s", exc)

        ollama_ok = False
        client = OllamaClient(settings.ollama_base_url, timeout=3.0)
        try:
            ollama_ok = client.is_available()
        except Exception:
            ollama_ok = False
        finally:
            if hasattr(client, "close"):
                client.close()

        return {
            "index_available": index_ok,
            "indexed_documents_count": doc_count,
            "indexed_chunks_count": chunk_count,
            "ollama_available": ollama_ok,
            "embedding_model": settings.embedding_model,
            "reranker_model": settings.reranker_model,
            "reranker_score_threshold": settings.reranker_score_threshold,
            "default_strategy": settings.retrieval_strategy,
            "offline_mode": True,
        }

    return server


# Global server instance
mcp_server = create_mcp_server()


if __name__ == "__main__":
    logger.info("Starting LocalRAG MCP server on STDIO transport...")
    mcp_server.run(transport="stdio")

