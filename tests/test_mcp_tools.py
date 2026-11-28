"""Unit tests for LocalRAG shared tools."""
import pytest
from unittest.mock import patch, MagicMock

from src.ingestion.models import Chunk
from src.storage.vector_index import VectorIndex
from src.tools.document_tools import (
    get_document_info,
    list_documents,
    retrieve_passages,
    search_documents,
)
from src.tools.intelligence_tools import (
    answer_from_documents,
    compare_documents,
    generate_study_questions,
    summarize_document,
)


@pytest.fixture
def mock_vector_index(tmp_path):
    index = VectorIndex(tmp_path, "nomic-embed-text")
    chunks = [
        Chunk(
            chunk_id="chunk_1",
            doc_id="doc_test_1",
            source_filename="test_doc_1.pdf",
            page_number=1,
            chunk_index=0,
            text="Machine learning models generalize patterns from data.",
        ),
        Chunk(
            chunk_id="chunk_2",
            doc_id="doc_test_1",
            source_filename="test_doc_1.pdf",
            page_number=2,
            chunk_index=1,
            text="Backpropagation computes gradients using the chain rule.",
        ),
        Chunk(
            chunk_id="chunk_3",
            doc_id="doc_test_2",
            source_filename="test_doc_2.pdf",
            page_number=1,
            chunk_index=0,
            text="Relational databases use Write-Ahead Logging for durability.",
        ),
    ]
    index.chunks = chunks
    return index


def test_list_documents(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index):
        docs = list_documents()
        assert len(docs) == 2
        d1 = next(d for d in docs if d["document_id"] == "doc_test_1")
        assert d1["filename"] == "test_doc_1.pdf"
        assert d1["chunk_count"] == 2
        assert d1["page_count"] == 2
        assert d1["index_status"] == "indexed"


def test_get_document_info_valid(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index):
        info = get_document_info("doc_test_1")
        assert info["document_id"] == "doc_test_1"
        assert info["chunk_count"] == 2
        assert info["page_count"] == 2
        assert info["pages_available"] == [1, 2]


def test_get_document_info_nonexistent(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index):
        info = get_document_info("nonexistent_doc_999")
        assert "error" in info
        assert info["status"] == "not_found"


def test_get_document_info_invalid_input():
    assert "error" in get_document_info("")
    assert "error" in get_document_info(None)


def test_search_documents_empty_query():
    res = search_documents("")
    assert "error" in res
    res_space = search_documents("   ")
    assert "error" in res_space


def test_search_documents_success(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index), \
         patch("src.tools.document_tools.retrieve_context") as mock_retrieve:
        mock_retrieve.return_value = [
            (mock_vector_index.chunks[0], 0.92),
            (mock_vector_index.chunks[1], 0.85),
        ]
        res = search_documents("machine learning", top_k=2)
        assert res["result_count"] == 2
        assert res["results"][0]["document_id"] == "doc_test_1"
        assert res["results"][0]["page_number"] == 1
        assert "citation" in res["results"][0]


def test_search_documents_scoped_not_found(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index):
        res = search_documents("test", document_id="invalid_doc")
        assert "error" in res


def test_retrieve_passages_valid(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index):
        res = retrieve_passages("doc_test_1", page_number=2)
        assert res["passages_count"] == 1
        assert res["passages"][0]["page_number"] == 2
        assert "chain rule" in res["passages"][0]["text"]


def test_retrieve_passages_page_range(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index):
        res = retrieve_passages("doc_test_1", page_range=[1, 2])
        assert res["passages_count"] == 2


def test_retrieve_passages_missing_doc(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index):
        res = retrieve_passages("invalid_id")
        assert "error" in res


def test_compare_documents_requires_multiple():
    res = compare_documents(["single_doc"])
    assert "error" in res


def test_summarize_document_missing(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index):
        res = summarize_document("unknown_doc")
        assert "error" in res


def test_answer_from_documents_empty():
    res = answer_from_documents("")
    assert "error" in res


def test_answer_from_documents_abstention(mock_vector_index):
    with patch("src.tools.document_tools._get_index", return_value=mock_vector_index), \
         patch("src.tools.intelligence_tools.search_documents") as mock_search:
        mock_search.return_value = {"results": []}
        res = answer_from_documents("What is the annual budget of EIA?")
        assert res["abstained"] is True
        assert "cannot find information" in res["answer"].lower()
