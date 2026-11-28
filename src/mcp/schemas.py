"""Pydantic schemas and metadata types for LocalRAG MCP server."""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class DocumentSummaryItem(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    page_count: int
    index_status: str


class DocumentInfoResponse(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    page_count: int
    pages_available: list[int]
    first_page: int
    last_page: int
    index_status: str
    embedding_model: str


class SearchResultItem(BaseModel):
    document_id: str
    filename: str
    page_number: int
    chunk_index: int
    score: float
    text: str
    citation: str


class SearchResponse(BaseModel):
    query: str
    strategy_used: str
    result_count: int
    results: list[SearchResultItem]
    scoped_document_id: str | None = None


class RetrievalStatusResponse(BaseModel):
    index_available: bool
    indexed_documents_count: int
    indexed_chunks_count: int
    ollama_available: bool
    embedding_model: str
    reranker_model: str
    reranker_threshold: float
    default_strategy: str

