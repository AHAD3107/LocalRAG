"""High-level intelligence and synthesis tools for LocalRAG."""
from __future__ import annotations

import json
import logging
from typing import Any

from config import settings
from src.embeddings.ollama import OllamaClient
from src.tools.document_tools import get_document_info, retrieve_passages, search_documents, _get_index

logger = logging.getLogger(__name__)


def _query_llm(prompt: str, system_prompt: str | None = None, model: str | None = None) -> str:
    """Helper to query local Ollama chat endpoint directly."""
    import urllib.request
    target_model = model or settings.chat_model_default
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": target_model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2},
    }
    req = urllib.request.Request(
        f"{settings.ollama_base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=settings.request_timeout_seconds) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res.get("message", {}).get("content", "").strip()


def summarize_document(
    document_id: str,
    max_chunks: int = 6,
    model: str | None = None,
) -> dict[str, Any]:
    """
    Generate an evidence-backed summary of a document using distributed chunk sampling.

    Args:
        document_id: Target document ID or filename.
        max_chunks: Number of representative chunks to synthesize (3 to 12).
        model: Optional LLM model override.

    Returns:
        Dictionary containing summary, key topics, and source page citations.
    """
    doc_info = get_document_info(document_id)
    if "error" in doc_info:
        return {"error": doc_info["error"], "summary": ""}

    target_id = doc_info["document_id"]
    filename = doc_info["filename"]
    index = _get_index()
    chunks = [c for c in index.chunks if c.doc_id == target_id]

    if not chunks:
        return {"error": "Document has no indexed chunks.", "summary": ""}

    # Evenly sample chunks across the document to cover intro, body, and conclusion
    k = max(2, min(max_chunks, len(chunks)))
    step = len(chunks) / k
    sampled_indices = [int(i * step) for i in range(k)]
    sampled_chunks = [chunks[i] for i in sampled_indices]

    context_snippets = []
    cited_pages = set()
    for c in sampled_chunks:
        cited_pages.add(c.page_number)
        context_snippets.append(f"[Page {c.page_number}]:\n{c.text}")

    context_text = "\n\n---\n\n".join(context_snippets)

    system_prompt = (
        "You are an expert technical research assistant. "
        "Summarize the provided document excerpts accurately and objectively. "
        "Do not invent facts not present in the excerpts. Include page citations where relevant."
    )
    prompt = (
        f"Document: {filename}\n\n"
        f"Excerpts from document:\n{context_text}\n\n"
        f"Provide a structured summary of {filename}:\n"
        f"1. Executive Overview\n"
        f"2. Core Concepts and Architecture\n"
        f"3. Key Mechanisms and Findings\n"
    )

    try:
        summary_text = _query_llm(prompt, system_prompt, model=model)
    except Exception as exc:
        logger.error("Summarization LLM call failed: %s", exc)
        return {
            "error": f"LLM summarization failed: {exc}",
            "document_id": target_id,
            "filename": filename,
            "summary": "Summary generation failed due to local model error.",
        }

    return {
        "document_id": target_id,
        "filename": filename,
        "summary": summary_text,
        "sampled_chunk_count": len(sampled_chunks),
        "total_document_chunks": len(chunks),
        "cited_pages": sorted(list(cited_pages)),
        "citation": f"{filename} (Pages {min(cited_pages)}-{max(cited_pages)})",
    }


def compare_documents(
    document_ids: list[str],
    aspect: str = "core architecture and key differences",
    model: str | None = None,
) -> dict[str, Any]:
    """
    Compare two or more indexed documents across specific technical aspects.

    Args:
        document_ids: List of document IDs or filenames (min 2).
        aspect: The thematic focus or question for comparison.
        model: Optional LLM model override.

    Returns:
        Dictionary containing comparative analysis, commonalities, contrasts, and citations.
    """
    if not document_ids or len(document_ids) < 2:
        return {"error": "compare_documents requires at least 2 document identifiers.", "comparison": ""}

    doc_contexts = {}
    all_citations = []
    missing_docs = []

    for did in document_ids:
        info = get_document_info(did)
        if "error" in info:
            missing_docs.append(did)
            continue
        
        # Search relevant passages in this specific document
        search_res = search_documents(query=aspect, document_id=info["document_id"], top_k=3)
        passages = search_res.get("results", [])
        
        # If search returned 0 (e.g. general aspect), fallback to first few passages
        if not passages:
            fallback = retrieve_passages(info["document_id"], limit=3)
            passages = fallback.get("passages", [])

        doc_snippets = []
        for p in passages:
            all_citations.append(f"{info['filename']} - Page {p['page_number']}")
            doc_snippets.append(f"[Page {p['page_number']}]: {p['text']}")

        doc_contexts[info["filename"]] = "\n".join(doc_snippets)

    if missing_docs:
        return {
            "error": f"The following document(s) were not found: {missing_docs}",
            "comparison": "",
        }

    combined_context = "\n\n====================\n\n".join(
        f"DOCUMENT: {fname}\n{ctx}" for fname, ctx in doc_contexts.items()
    )

    system_prompt = (
        "You are an expert technical evaluator. Compare the provided documents strictly using "
        "the provided evidence. If a document does not address an aspect, state that clearly."
    )
    prompt = (
        f"Comparative Aspect: {aspect}\n\n"
        f"{combined_context}\n\n"
        f"Provide a rigorous technical comparison:\n"
        f"1. Key Commonalities\n"
        f"2. Fundamental Differences\n"
        f"3. Practical Takeaways and Trade-offs\n"
        f"Cite specific documents and page numbers for each point."
    )

    try:
        comparison_text = _query_llm(prompt, system_prompt, model=model)
    except Exception as exc:
        logger.error("Comparison LLM call failed: %s", exc)
        return {
            "error": f"LLM comparison failed: {exc}",
            "comparison": "Comparison failed due to local model error.",
        }

    return {
        "compared_documents": list(doc_contexts.keys()),
        "aspect": aspect,
        "comparison": comparison_text,
        "citations": sorted(list(set(all_citations))),
    }


def generate_study_questions(
    document_id: str | None = None,
    topic: str | None = None,
    count: int = 5,
    difficulty: str = "mixed",
    model: str | None = None,
) -> dict[str, Any]:
    """
    Generate curriculum study questions with evidence anchors and answer guidance.

    Args:
        document_id: Optional document ID or filename.
        topic: Specific topic or concept to generate questions for.
        count: Number of questions (1 to 10, default 5).
        difficulty: 'basic', 'conceptual', 'difficult', or 'mixed'.
        model: Optional LLM model override.

    Returns:
        Dictionary containing generated questions and supporting source citations.
    """
    query_str = topic or "foundational principles and core concepts"
    n_questions = max(1, min(count, 10))

    search_res = search_documents(query=query_str, document_id=document_id, top_k=6)
    passages = search_res.get("results", [])

    if not passages and document_id:
        fallback = retrieve_passages(document_id, limit=6)
        passages = fallback.get("passages", [])

    if not passages:
        return {
            "error": "No relevant passages found to generate questions.",
            "questions": [],
        }

    evidence_text = "\n\n".join(
        f"[{p['filename']} - Page {p['page_number']}]: {p['text']}" for p in passages
    )
    citations = sorted(list({f"{p['filename']} - Page {p['page_number']}" for p in passages}))

    system_prompt = (
        "You are an academic exam coordinator and technical mentor. "
        "Formulate rigorous study questions strictly grounded in the provided reference material."
    )
    prompt = (
        f"Difficulty Level: {difficulty}\n"
        f"Requested Question Count: {n_questions}\n\n"
        f"Source Material:\n{evidence_text}\n\n"
        f"Generate exactly {n_questions} study questions. For each question:\n"
        f"- State the question clearly.\n"
        f"- State the question type (e.g., Factual, Conceptual, Analytical).\n"
        f"- State the supporting source document and page number.\n"
        f"- Provide a brief 1-2 sentence hint or answer key grounded in the text."
    )

    try:
        response_text = _query_llm(prompt, system_prompt, model=model)
    except Exception as exc:
        logger.error("Study question generation failed: %s", exc)
        return {
            "error": f"LLM generation failed: {exc}",
            "questions": response_text if 'response_text' in locals() else "",
        }

    return {
        "topic": topic or "Comprehensive Document Study",
        "target_document": document_id or "All Available Documents",
        "difficulty": difficulty,
        "question_count": n_questions,
        "questions_content": response_text,
        "supporting_citations": citations,
    }


def answer_from_documents(
    question: str,
    document_id: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """
    Execute grounded RAG question answering using calibrated retrieval and abstention rules.

    Args:
        question: User's technical question.
        document_id: Optional document ID to scope retrieval.
        model: Optional LLM model override.

    Returns:
        Dictionary containing answer, sources list, and abstention status.
    """
    if not question or not question.strip():
        return {"error": "Question cannot be empty.", "answer": "", "sources": []}

    search_res = search_documents(query=question, document_id=document_id, top_k=4)
    passages = search_res.get("results", [])

    if not passages:
        return {
            "answer": "I cannot find information about this in the indexed documents.",
            "sources": [],
            "abstained": True,
        }

    context_snippets = []
    sources = []
    for p in passages:
        context_snippets.append(f"[{p['filename']} - Page {p['page_number']}]:\n{p['text']}")
        sources.append({
            "document": p["filename"],
            "page": p["page_number"],
            "score": p["score"],
            "text": p["text"][:150] + "...",
        })

    context_text = "\n\n---\n\n".join(context_snippets)

    system_prompt = (
        "You are an assistant for question-answering tasks. Use the following pieces of "
        "retrieved context to answer the question. If you don't know the answer or the context "
        "does not contain sufficient evidence, say 'I cannot find information about this in the provided documents.' "
        "Do not make up facts. Always cite the document name and page number for factual claims."
    )
    prompt = (
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    try:
        answer_text = _query_llm(prompt, system_prompt, model=model)
    except Exception as exc:
        logger.error("QA LLM call failed: %s", exc)
        return {
            "error": f"LLM call failed: {exc}",
            "answer": "Answer generation failed due to model service error.",
            "sources": sources,
        }

    return {
        "question": question,
        "answer": answer_text,
        "sources": sources,
        "abstained": "cannot find information" in answer_text.lower(),
    }
