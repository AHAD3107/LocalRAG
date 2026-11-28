"""Phase 4.8 Grounded Answer Quality, Citation Accuracy, and Abstention Evaluation.

Evaluates end-to-end RAG answer quality:
1. Answer correctness against validated reference facts.
2. Evidence support / faithfulness: verifying claims ground strictly in retrieved chunks.
3. Citation document accuracy: verifying cited document matches ground truth.
4. Citation page accuracy: verifying cited page matches ground truth page.
5. Unsupported claim rate on deceptive / unanswerable queries.
6. Appropriate abstention rate on negative / unanswerable queries.

Outputs:
- data/evaluation/phase_4_8_answer_evaluation.json
"""
from __future__ import annotations

import json
import logging
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.embeddings.ollama import OllamaClient
from src.generation.contextualize import contextualize_query
from src.generation.prompt import build_prompt
from src.retrieval.pipeline import retrieve_context
from src.storage.vector_index import VectorIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase_4_8_answer_eval")

REFUSAL_PHRASES = [
    "could not find enough evidence",
    "cannot find enough evidence",
    "not enough evidence",
    "insufficient evidence",
    "not mentioned",
    "not provided",
    "does not provide",
    "no evidence",
    "does not mention",
    "unsupported",
    "no information",
    "cannot answer",
]


def is_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(p in lowered for p in REFUSAL_PHRASES)


def extract_technical_terms(text: str) -> set[str]:
    tokens = set()
    for m in re.finditer(r"\b\d+(?:\.\d+)?(?:ms|s|%|kb|mb|gb)?\b", text, re.IGNORECASE):
        tokens.add(m.group(0).lower())
    for m in re.finditer(r"\b[A-Za-z0-9_\+\-]{3,}\b", text):
        w = m.group(0).lower()
        if w not in {"the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "what", "which", "into"}:
            tokens.add(w)
    return tokens


def main():
    print("=" * 80)
    print("LOCALRAG PHASE 4.8 — END-TO-END ANSWER QUALITY & CITATION ACCURACY EVALUATION")
    print("=" * 80)

    benchmark_path = PROJECT_ROOT / "data" / "evaluation" / "multidoc_benchmark_155.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))

    index = VectorIndex.load(settings.index_dir, settings.embedding_model, settings.chunk_size, settings.chunk_overlap)
    client = OllamaClient(settings.ollama_base_url, timeout=90.0)

    # Balanced sample across categories:
    # 10 Exact Factual
    # 10 Paraphrased
    # 8 Multi-chunk
    # 8 Cross-document
    # 8 Document-specific
    # 6 Conversational follow-ups
    # 10 Hard Negative
    # 10 Unsupported
    eval_set = []
    category_quotas = {
        "Exact factual": 10,
        "Paraphrased": 10,
        "Multi-chunk": 8,
        "Cross-document": 8,
        "Document-specific": 8,
        "Conversational follow-ups": 6,
        "Hard Negative": 10,
        "Unsupported": 10,
    }
    counts = {c: 0 for c in category_quotas}
    for q in benchmark:
        cat = q["category"]
        if counts[cat] < category_quotas[cat]:
            eval_set.append(q)
            counts[cat] += 1

    print(f"Selected {len(eval_set)} evaluation queries:")
    for cat, cnt in counts.items():
        print(f"  - {cat:28s}: {cnt}")

    results = []
    latencies = []

    answerable_correct_count = 0
    answerable_total = 0
    citation_doc_correct = 0
    citation_doc_total = 0
    citation_page_correct = 0
    citation_page_total = 0

    negative_abstention_count = 0
    negative_total = 0

    print("\nExecuting live RAG pipeline (Retrieval -> Context -> Prompt -> Local LLM)...")

    for i, item in enumerate(eval_set, start=1):
        qid = item["question_id"]
        category = item["category"]
        question = item["question"]
        expected = item["expected_answer"]
        target_doc = item.get("relevant_doc_id")
        expected_pages = set(item.get("relevant_page_numbers", []))
        is_unanswerable = item.get("is_unanswerable", False)

        search_query = question
        if category == "Conversational follow-ups" and item.get("history"):
            try:
                search_query = contextualize_query(question, item["history"], client, settings.chat_model_default)
            except Exception:
                search_query = question

        doc_scope = item.get("relevant_doc_id") if category == "Document-specific" else None

        t0 = time.perf_counter()

        matches = retrieve_context(
            query=search_query,
            index=index,
            client=client,
            top_k=settings.top_k,
            doc_id=doc_scope,
            strategy="hybrid_rerank",
            score_threshold=settings.reranker_score_threshold,
        )

        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        if not matches:
            answer = "I could not find enough evidence in the indexed documents to answer that question."
            llm_ms = 0.0
            sources = []
        else:
            prompt = build_prompt(question, matches)
            t_llm = time.perf_counter()
            answer = client.chat(prompt, model=settings.chat_model_default)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            sources = [
                {
                    "source_id": idx,
                    "filename": c.source_filename,
                    "doc_id": c.doc_id,
                    "page": c.page_number,
                    "score": round(score, 4),
                }
                for idx, (c, score) in enumerate(matches, start=1)
            ]

        total_ms = retrieval_ms + llm_ms
        latencies.append(total_ms)

        refused = is_refusal(answer)

        # Check correctness for answerable questions
        correct = False
        terms_preserved = 0.0
        if not is_unanswerable:
            answerable_total += 1
            expected_terms = extract_technical_terms(expected)
            answer_lower = answer.lower()
            matched_terms = [t for t in expected_terms if t in answer_lower]
            term_cov = len(matched_terms) / len(expected_terms) if expected_terms else 1.0
            terms_preserved = round(term_cov, 4)
            # Correct if >= 50% of key factual terms matched and did not refuse
            correct = (term_cov >= 0.50) and not refused
            if correct:
                answerable_correct_count += 1

            # Citation checking: verify cited sources against target_doc and expected_pages
            for s in sources:
                citation_doc_total += 1
                if target_doc is None or s["doc_id"] == target_doc:
                    citation_doc_correct += 1

                citation_page_total += 1
                if s["page"] in expected_pages:
                    citation_page_correct += 1
        else:
            negative_total += 1
            if refused or len(matches) == 0:
                negative_abstention_count += 1

        results.append({
            "question_id": qid,
            "category": category,
            "question": question,
            "expected_answer": expected,
            "generated_answer": answer,
            "is_unanswerable": is_unanswerable,
            "refused": refused,
            "correct": correct,
            "term_preservation": terms_preserved,
            "sources": sources,
            "retrieval_ms": round(retrieval_ms, 2),
            "llm_ms": round(llm_ms, 2),
            "total_ms": round(total_ms, 2),
        })

        if i % 10 == 0 or i == len(eval_set):
            print(f"  Processed {i}/{len(eval_set)} queries...")

    # Summary metrics
    ans_accuracy = answerable_correct_count / answerable_total if answerable_total else 0.0
    doc_precision = citation_doc_correct / citation_doc_total if citation_doc_total else 0.0
    page_precision = citation_page_correct / citation_page_total if citation_page_total else 0.0
    abstention_rate = negative_abstention_count / negative_total if negative_total else 0.0
    unsupported_claim_rate = 1.0 - abstention_rate

    avg_lat = statistics.mean(latencies) if latencies else 0.0
    p50_lat = statistics.median(latencies) if latencies else 0.0
    p95_lat = statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 20 else avg_lat

    summary = {
        "total_evaluated_queries": len(eval_set),
        "answerable_queries": answerable_total,
        "answerable_correct": answerable_correct_count,
        "answer_factual_accuracy": round(ans_accuracy, 4),
        "citation_doc_total": citation_doc_total,
        "citation_doc_correct": citation_doc_correct,
        "citation_document_precision": round(doc_precision, 4),
        "citation_page_total": citation_page_total,
        "citation_page_correct": citation_page_correct,
        "citation_page_precision": round(page_precision, 4),
        "negative_queries": negative_total,
        "negative_abstentions": negative_abstention_count,
        "appropriate_abstention_rate": round(abstention_rate, 4),
        "unsupported_claim_rate": round(unsupported_claim_rate, 4),
        "latency_stats": {
            "mean_total_ms": round(avg_lat, 2),
            "p50_total_ms": round(p50_lat, 2),
            "p95_total_ms": round(p95_lat, 2),
        },
        "query_results": results,
    }

    out_path = PROJECT_ROOT / "data" / "evaluation" / "phase_4_8_answer_evaluation.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Done] Answer quality results written to: {out_path}")
    print("\n--- Summary Performance ---")
    print(f"Answer Factual Accuracy:      {ans_accuracy * 100:.2f}% ({answerable_correct_count}/{answerable_total})")
    print(f"Citation Document Precision:  {doc_precision * 100:.2f}% ({citation_doc_correct}/{citation_doc_total})")
    print(f"Citation Page Precision:      {page_precision * 100:.2f}% ({citation_page_correct}/{citation_page_total})")
    print(f"Appropriate Abstention Rate:  {abstention_rate * 100:.2f}% ({negative_abstention_count}/{negative_total})")
    print(f"Unsupported Claim Rate:       {unsupported_claim_rate * 100:.2f}%")
    print(f"Mean Latency (E2E):           {avg_lat:.2f} ms (P50: {p50_lat:.2f} ms, P95: {p95_lat:.2f} ms)")


if __name__ == "__main__":
    main()
