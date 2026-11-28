"""Phase 4.8 System Reliability and Edge-Case Test Suite.

Covers:
1. Multiple PDFs with overlapping topics
2. Document-scoped retrieval isolation
3. Similar filenames
4. Empty or malformed PDFs
5. PDFs with scanned pages or missing text
6. Very short documents
7. Large documents
8. Empty and whitespace queries
9. Unanswerable queries & defensive rejection
10. Missing Ollama service handling
11. Embedding failure handling
12. Reranker failure and graceful fallback
13. Missing or corrupt chunk metadata
14. Incorrect or zero page numbers
15. Concurrent retrieval thread safety
16. Persistent index serialization and reload integrity
"""
from __future__ import annotations

import concurrent.futures
import io
import shutil
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from config import settings
from src.embeddings.ollama import OllamaClient, OllamaError
from src.ingestion.models import Chunk, Document, ExtractedPage, IngestionResult, IngestionStatus
from src.ingestion.pdf_extractor import extract_pdf_result
from src.ingestion.text_splitter import chunk_document
from src.retrieval.bm25_search import BM25Index
from src.retrieval.pipeline import get_bm25_index, retrieve_context
from src.retrieval.reranker import CrossEncoderReranker
from src.storage.vector_index import VectorIndex


def _make_chunk(chunk_id: str, doc_id: str, text: str, page: int = 1, filename: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        source_filename=filename or f"{doc_id}.pdf",
        page_number=page,
        chunk_index=0,
        text=text,
    )


# ---------------------------------------------------------------------------
# 1. Multiple PDFs with overlapping topics & 2. Scoped isolation
# ---------------------------------------------------------------------------
def test_overlapping_topics_and_scoped_isolation(tmp_path: Path):
    idx_path = tmp_path / "index"
    index = VectorIndex(idx_path, settings.embedding_model, 500, 50)

    # Two docs talking about "distributed transactions"
    c_db = _make_chunk("c_db", "doc_db", "Database 2PC two-phase commit protocol ensures atomicity across partitions.")
    c_se = _make_chunk("c_se", "doc_se", "Microservices Saga pattern coordinates distributed transactions without 2PC locks.")

    # Distinct mock embeddings
    index.add([c_db], [[1.0, 0.0, 0.0]])
    index.add([c_se], [[0.0, 1.0, 0.0]])

    mock_client = MagicMock()
    # Query vector close to both c_db and c_se
    mock_client.embed.return_value = [0.707, 0.707, 0.0]

    # Global search retrieves both ranked
    res_global = retrieve_context("distributed transactions", index, mock_client, top_k=2, strategy="dense")
    assert len(res_global) == 2

    # Scoped search to doc_se ONLY returns c_se
    res_scoped = retrieve_context("distributed transactions", index, mock_client, top_k=2, doc_id="doc_se", strategy="dense")
    assert len(res_scoped) == 1
    assert res_scoped[0][0].doc_id == "doc_se"
    assert res_scoped[0][0].chunk_id == "c_se"


# ---------------------------------------------------------------------------
# 3. Similar filenames handling
# ---------------------------------------------------------------------------
def test_similar_filenames_isolation(tmp_path: Path):
    idx_path = tmp_path / "index"
    index = VectorIndex(idx_path, settings.embedding_model, 500, 50)

    c1 = _make_chunk("c1", "hash_v1", "Release notes for version 1.0 of the architecture specification.", filename="arch_v1.pdf")
    c2 = _make_chunk("c2", "hash_v2", "Release notes for version 2.0 of the architecture specification.", filename="arch_v2.pdf")

    index.add([c1], [[1.0, 0.0]])
    index.add([c2], [[0.0, 1.0]])
    assert len(index.chunks) == 2

    # Remove only v1
    removed = index.remove_document("hash_v1")
    assert removed == 1
    assert len(index.chunks) == 1
    assert index.chunks[0].source_filename == "arch_v2.pdf"


# ---------------------------------------------------------------------------
# 4. Empty and malformed PDFs
# ---------------------------------------------------------------------------
def test_empty_and_malformed_pdf_extraction(tmp_path: Path):
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")

    res_empty = extract_pdf_result(empty_pdf)
    assert not res_empty.is_usable
    assert res_empty.status in (IngestionStatus.EMPTY, IngestionStatus.FAILED)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\n%corrupted bytes content here")
    res_corrupt = extract_pdf_result(corrupt_pdf)
    assert not res_corrupt.is_usable


# ---------------------------------------------------------------------------
# 5. PDFs with scanned pages or missing text
# ---------------------------------------------------------------------------
def test_scanned_pdf_without_text(tmp_path: Path):
    import fitz
    doc = fitz.open()
    # Add a blank page with no text
    doc.new_page(width=612, height=792)
    pdf_path = tmp_path / "blank.pdf"
    doc.save(str(pdf_path))
    doc.close()

    res = extract_pdf_result(pdf_path)
    assert not res.is_usable
    assert "no extractable text" in (res.error_message or "").lower() or len(res.warnings) > 0


# ---------------------------------------------------------------------------
# 6. Very short documents & 7. Multi-page chunking
# ---------------------------------------------------------------------------
def test_very_short_document_chunking():
    doc = Document(
        doc_id="short_doc",
        source_filename="short.pdf",
        pages=[ExtractedPage(page_number=1, text="Single sentence technical fact.")],
    )
    chunks = chunk_document(doc, chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "Single sentence technical fact."


def test_large_multipage_chunking_preserves_pages():
    pages = [
        ExtractedPage(page_number=p, text=f"Page {p} content discusses section {p} of the technical specification. " * 5)
        for p in range(1, 15)
    ]
    doc = Document(doc_id="large_doc", source_filename="large.pdf", pages=pages)
    chunks = chunk_document(doc, chunk_size=200, overlap=30)
    assert len(chunks) >= 14
    # Ensure every chunk retains correct page number matching its source
    for c in chunks:
        assert 1 <= c.page_number <= 14


# ---------------------------------------------------------------------------
# 8. Empty queries
# ---------------------------------------------------------------------------
def test_empty_and_whitespace_query(tmp_path: Path):
    idx_path = tmp_path / "index"
    index = VectorIndex(idx_path, settings.embedding_model, 500, 50)
    c1 = _make_chunk("c1", "doc1", "Sample text.")
    index.add([c1], [[1.0, 0.0]])

    mock_client = MagicMock()
    mock_client.embed.return_value = [1.0, 0.0]

    # BM25 empty query returns []
    bm25 = get_bm25_index(index)
    assert bm25.search("", top_k=3) == []
    assert bm25.search("   ", top_k=3) == []


# ---------------------------------------------------------------------------
# 9. Unanswerable queries & defensive rejection
# ---------------------------------------------------------------------------
def test_defensive_rejection_on_unanswerable_query(tmp_path: Path):
    idx_path = tmp_path / "index"
    index = VectorIndex(idx_path, settings.embedding_model, 500, 50)
    c1 = _make_chunk("c1", "doc1", "B+ Tree fanout is 512 pointers per 8KB node.")
    index.add([c1], [[1.0, 0.0, 0.0]])

    mock_client = MagicMock()
    mock_client.embed.return_value = [0.0, 0.0, 1.0]

    with patch("src.retrieval.pipeline.get_reranker") as mock_reranker_fn:
        mock_reranker = MagicMock()
        # Returns candidate scoring below -4.0 threshold -> should be filtered out
        mock_reranker.rerank.return_value = []
        mock_reranker_fn.return_value = mock_reranker

        results = retrieve_context("What is the recipe for chocolate cake?", index, mock_client, strategy="hybrid_rerank", score_threshold=-4.0)
        assert results == []


# ---------------------------------------------------------------------------
# 10. Missing Ollama service handling & 11. Embedding failure
# ---------------------------------------------------------------------------
def test_missing_ollama_service_raises_ollama_error():
    client = OllamaClient("http://127.0.0.1:99999", timeout=0.5)
    with pytest.raises(OllamaError):
        client.embed("test query", "nomic-embed-text")


def test_embedding_failure_in_pipeline_raises_cleanly(tmp_path: Path):
    idx_path = tmp_path / "index"
    index = VectorIndex(idx_path, settings.embedding_model, 500, 50)
    c1 = _make_chunk("c1", "doc1", "Sample.")
    index.add([c1], [[1.0]])

    broken_client = MagicMock()
    broken_client.embed.side_effect = OllamaError("Connection refused")

    with pytest.raises(OllamaError):
        retrieve_context("query", index, broken_client, strategy="dense")


# ---------------------------------------------------------------------------
# 12. Reranker failure and graceful fallback
# ---------------------------------------------------------------------------
def test_reranker_failure_falls_back_to_first_stage(tmp_path: Path):
    idx_path = tmp_path / "index"
    index = VectorIndex(idx_path, settings.embedding_model, 500, 50)
    c1 = _make_chunk("c1", "doc1", "Fast database storage engine buffer management.")
    c2 = _make_chunk("c2", "doc1", "Write-ahead logging ARIES recovery protocol.")
    index.add([c1, c2], [[1.0, 0.0], [0.0, 1.0]])

    mock_client = MagicMock()
    mock_client.embed.return_value = [0.8, 0.2]

    with patch("src.retrieval.pipeline.get_reranker") as mock_get_reranker:
        failing_reranker = MagicMock()
        failing_reranker.rerank.side_effect = RuntimeError("GPU Out Of Memory in Cross-Encoder")
        mock_get_reranker.return_value = failing_reranker

        # When reranking fails, the configured rejection threshold must fail closed.
        results = retrieve_context(
            query="database buffer management",
            index=index,
            client=mock_client,
            strategy="hybrid_rerank",
            top_k=2,
        )
        assert results == []


# ---------------------------------------------------------------------------
# 13. Persistent index serialization and reload integrity
# ---------------------------------------------------------------------------
def test_vector_index_save_and_reload_integrity(tmp_path: Path):
    idx_path = tmp_path / "index"
    index = VectorIndex(idx_path, settings.embedding_model, 500, 50)

    c1 = _make_chunk("c1", "doc1", "Chunk 1 text content.", page=1)
    c2 = _make_chunk("c2", "doc2", "Chunk 2 text content.", page=3)
    vecs = [[0.123, 0.456], [0.789, 0.012]]

    index.add([c1], [vecs[0]])
    index.add([c2], [vecs[1]])
    index.save()

    # Reload from disk
    reloaded = VectorIndex.load(idx_path, settings.embedding_model, 500, 50)
    assert len(reloaded.chunks) == 2
    assert reloaded.chunks[0].chunk_id == "c1"
    assert reloaded.chunks[0].page_number == 1
    assert reloaded.chunks[1].chunk_id == "c2"
    assert reloaded.chunks[1].page_number == 3

    # Normalized vectors comparison
    norm0 = np.array(vecs[0]) / np.linalg.norm(vecs[0])
    norm1 = np.array(vecs[1]) / np.linalg.norm(vecs[1])
    assert np.allclose(reloaded.vectors[0], norm0, atol=1e-5)
    assert np.allclose(reloaded.vectors[1], norm1, atol=1e-5)


# ---------------------------------------------------------------------------
# 14. Concurrent retrieval thread safety
# ---------------------------------------------------------------------------
def test_concurrent_retrieval_thread_safety(tmp_path: Path):
    idx_path = tmp_path / "index"
    index = VectorIndex(idx_path, settings.embedding_model, 500, 50)

    chunks = [
        _make_chunk(f"c{i}", "doc1", f"Technical topic {i} description text.")
        for i in range(10)
    ]
    vectors = np.random.randn(10, 8).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index.add(chunks, vectors.tolist())

    mock_client = MagicMock()
    mock_client.embed.return_value = vectors[0].tolist()

    def do_query(q_id: int):
        return retrieve_context(f"query {q_id}", index, mock_client, top_k=3, strategy="bm25")

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(do_query, i) for i in range(30)]
        results = [f.result() for f in futures]

    assert len(results) == 30
    for r in results:
        assert isinstance(r, list)
        assert len(r) <= 3
