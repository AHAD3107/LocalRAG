"""Phase 4.8 Retrieval Evaluation across 5 Strategies on 155-Query Multi-Document Benchmark.

Evaluates 5 strategies on the multi-document corpus:
1. Dense Retrieval (nomic-embed-text, cosine similarity)
2. BM25 Retrieval (Okapi BM25, k1=1.5, b=0.75)
3. Hybrid Retrieval (Dense + BM25 with Reciprocal Rank Fusion k=60)
4. BM25 + Cross-Encoder Reranking (tau = -4.0)
5. Hybrid + Cross-Encoder Reranking (tau = -4.0)

Measures:
- MRR
- Recall@k for k in [1, 3, 5]
- Precision@k for k in [1, 3, 5]
- nDCG@k for k in [1, 3, 5]
- DocHit@k for k in [1, 3, 5] (Document-level hit rate)
- PageHit@k for k in [1, 3, 5] (Page-level citation hit rate)
- Defensive metrics: FAR, FRR, Unsupported Rejection, Hard Negative Rejection
- Latency (Mean, P50, P95)

Outputs:
- data/evaluation/phase_4_8_retrieval_results.json
"""
from __future__ import annotations

import json
import logging
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from config import settings
from src.embeddings.ollama import OllamaClient
from src.generation.contextualize import contextualize_query
from src.retrieval.bm25_search import BM25Index
from src.retrieval.hybrid_search import hybrid_search
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.search import search as dense_search
from src.storage.vector_index import VectorIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase_4_8_eval")


def compute_ndcg_at_k(retrieved_cids: list[str], expected_cids: set[str], k: int) -> float:
    if not expected_cids:
        return 0.0
    dcg = 0.0
    for i, cid in enumerate(retrieved_cids[:k], start=1):
        rel = 1.0 if cid in expected_cids else 0.0
        dcg += rel / math.log2(i + 1)

    ideal_hits = min(k, len(expected_cids))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_query_results(
    retrieved_chunks: list[tuple[Any, float]],
    item: dict[str, Any],
    chunk_map: dict[str, Any],
    k_values: list[int] = [1, 3, 5],
) -> dict[str, Any]:
    expected_cids = set(item.get("relevant_chunk_ids", []))
    target_doc_id = item.get("relevant_doc_id")
    expected_pages = set(item.get("relevant_page_numbers", []))
    is_unanswerable = item.get("is_unanswerable", False)

    retrieved_cids = [chunk.chunk_id for chunk, _ in retrieved_chunks]
    retrieved_docs = [chunk.doc_id for chunk, _ in retrieved_chunks]
    retrieved_pages = [chunk.page_number for chunk, _ in retrieved_chunks]
    actually_rejected = len(retrieved_chunks) == 0

    if is_unanswerable:
        return {
            "mrr": None,
            "p_at_k": {k: 0.0 if retrieved_cids[:k] else 1.0 for k in k_values},
            "r_at_k": {k: 1.0 if actually_rejected else 0.0 for k in k_values},
            "ndcg_at_k": {k: 0.0 for k in k_values},
            "doc_hit_at_k": {k: 0.0 for k in k_values},
            "page_hit_at_k": {k: 0.0 for k in k_values},
            "is_correctly_rejected": actually_rejected,
            "is_relevant": False,
        }

    # Answerable query
    rr = 0.0
    for rank_idx, cid in enumerate(retrieved_cids, start=1):
        if cid in expected_cids:
            rr = 1.0 / rank_idx
            break

    p_at_k = {}
    r_at_k = {}
    ndcg_at_k = {}
    doc_hit_at_k = {}
    page_hit_at_k = {}

    for k in k_values:
        top_cids = set(retrieved_cids[:k])
        hits = len(top_cids & expected_cids)
        p_at_k[k] = hits / k
        r_at_k[k] = hits / len(expected_cids) if expected_cids else 0.0
        ndcg_at_k[k] = compute_ndcg_at_k(retrieved_cids, expected_cids, k)

        top_docs = set(retrieved_docs[:k])
        doc_hit_at_k[k] = 1.0 if target_doc_id and target_doc_id in top_docs else (1.0 if hits > 0 else 0.0)

        top_pages = set(retrieved_pages[:k])
        page_hit_at_k[k] = 1.0 if len(top_pages & expected_pages) > 0 else 0.0

    return {
        "mrr": rr,
        "p_at_k": p_at_k,
        "r_at_k": r_at_k,
        "ndcg_at_k": ndcg_at_k,
        "doc_hit_at_k": doc_hit_at_k,
        "page_hit_at_k": page_hit_at_k,
        "is_correctly_rejected": False,
        "is_relevant": True,
        "actually_rejected": actually_rejected,
    }


def aggregate_metrics(results: list[dict], latencies: list[float] | None = None) -> dict[str, Any]:
    relevant = [r for r in results if r["eval"]["is_relevant"]]
    unanswerable = [r for r in results if not r["eval"]["is_relevant"]]
    unsupported = [r for r in results if r["item"]["category"] == "Unsupported"]
    hard_negatives = [r for r in results if r["item"]["category"] == "Hard Negative"]

    valid_mrrs = [r["eval"]["mrr"] for r in relevant if r["eval"]["mrr"] is not None]
    mean_mrr = statistics.mean(valid_mrrs) if valid_mrrs else 0.0

    k_values = [1, 3, 5]
    p_at_k = {}
    r_at_k = {}
    ndcg_at_k = {}
    doc_hit_at_k = {}
    page_hit_at_k = {}

    for k in k_values:
        p_at_k[k] = statistics.mean([r["eval"]["p_at_k"][k] for r in relevant]) if relevant else 0.0
        r_at_k[k] = statistics.mean([r["eval"]["r_at_k"][k] for r in relevant]) if relevant else 0.0
        ndcg_at_k[k] = statistics.mean([r["eval"]["ndcg_at_k"][k] for r in relevant]) if relevant else 0.0
        doc_hit_at_k[k] = statistics.mean([r["eval"]["doc_hit_at_k"][k] for r in relevant]) if relevant else 0.0
        page_hit_at_k[k] = statistics.mean([r["eval"]["page_hit_at_k"][k] for r in relevant]) if relevant else 0.0

    # Defensive metrics
    unsupported_rejections = sum(1 for r in unsupported if r["eval"]["is_correctly_rejected"])
    unsupported_rate = unsupported_rejections / len(unsupported) if unsupported else 0.0

    hard_neg_rejections = sum(1 for r in hard_negatives if r["eval"]["is_correctly_rejected"])
    hard_neg_rate = hard_neg_rejections / len(hard_negatives) if hard_negatives else 0.0

    false_rejections = sum(1 for r in relevant if r["eval"]["actually_rejected"])
    frr = false_rejections / len(relevant) if relevant else 0.0

    false_acceptances = sum(1 for r in unanswerable if not r["eval"]["is_correctly_rejected"])
    far = false_acceptances / len(unanswerable) if unanswerable else 0.0

    latency_stats = {}
    if latencies:
        sorted_l = sorted(latencies)
        latency_stats = {
            "mean_ms": round(statistics.mean(latencies), 2),
            "p50_ms": round(statistics.median(latencies), 2),
            "p95_ms": round(float(np.percentile(sorted_l, 95)), 2),
        }

    return {
        "query_count": len(results),
        "relevant_count": len(relevant),
        "unanswerable_count": len(unanswerable),
        "mrr": round(mean_mrr, 4),
        "recall_at_1": round(r_at_k[1], 4),
        "recall_at_3": round(r_at_k[3], 4),
        "recall_at_5": round(r_at_k[5], 4),
        "precision_at_1": round(p_at_k[1], 4),
        "precision_at_3": round(p_at_k[3], 4),
        "precision_at_5": round(p_at_k[5], 4),
        "ndcg_at_1": round(ndcg_at_k[1], 4),
        "ndcg_at_3": round(ndcg_at_k[3], 4),
        "ndcg_at_5": round(ndcg_at_k[5], 4),
        "doc_hit_at_1": round(doc_hit_at_k[1], 4),
        "doc_hit_at_3": round(doc_hit_at_k[3], 4),
        "doc_hit_at_5": round(doc_hit_at_k[5], 4),
        "page_hit_at_1": round(page_hit_at_k[1], 4),
        "page_hit_at_3": round(page_hit_at_k[3], 4),
        "page_hit_at_5": round(page_hit_at_k[5], 4),
        "unsupported_rejection_rate": round(unsupported_rate, 4),
        "hard_neg_rejection_rate": round(hard_neg_rate, 4),
        "false_rejection_rate": round(frr, 4),
        "false_acceptance_rate": round(far, 4),
        "latency": latency_stats,
    }


def execute_strategy(
    strategy: str,
    item: dict[str, Any],
    index: VectorIndex,
    bm25_idx: BM25Index,
    reranker: CrossEncoderReranker,
    client: OllamaClient,
    query_embeddings: dict[str, list[float]],
    first_stage_depth: int = 10,
    score_threshold: float = -4.0,
    top_k: int = 5,
) -> tuple[list[tuple[Any, float]], float]:
    question = item["question"]
    category = item["category"]
    doc_id = item.get("relevant_doc_id") if category == "Document-specific" else None

    # Contextualize follow-ups if needed
    search_query = question
    if category == "Conversational follow-ups" and item.get("history"):
        try:
            search_query = contextualize_query(question, item["history"], client, settings.chat_model_default)
        except Exception:
            search_query = question

    t0 = time.perf_counter()

    try:
        if strategy == "dense":
            query_vec = query_embeddings.get(search_query) or client.embed(search_query, settings.embedding_model)
            matches = dense_search(
                index=index,
                query_vector=query_vec,
                top_k=top_k,
                threshold=settings.similarity_threshold,
                doc_id=doc_id,
            )
        elif strategy == "bm25":
            matches = bm25_idx.search(
                query=search_query,
                top_k=top_k,
                min_score=3.0,
                doc_id=doc_id,
            )
        elif strategy == "hybrid":
            query_vec = query_embeddings.get(search_query) or client.embed(search_query, settings.embedding_model)
            matches, _ = hybrid_search(
                index=index,
                query=search_query,
                query_vector=query_vec,
                bm25_index=bm25_idx,
                top_k=top_k,
                dense_threshold=settings.similarity_threshold,
                bm25_min_score=3.0,
                doc_id=doc_id,
                rrf_k=60,
            )
        elif strategy == "bm25_rerank":
            cands = bm25_idx.search(
                query=search_query,
                top_k=first_stage_depth,
                min_score=3.0,
                doc_id=doc_id,
            )
            if cands:
                matches = reranker.rerank(
                    query=search_query,
                    candidates=cands,
                    top_k=top_k,
                    score_threshold=score_threshold,
                )
            else:
                matches = []
        elif strategy == "hybrid_rerank":
            query_vec = query_embeddings.get(search_query) or client.embed(search_query, settings.embedding_model)
            cands, _ = hybrid_search(
                index=index,
                query=search_query,
                query_vector=query_vec,
                bm25_index=bm25_idx,
                top_k=first_stage_depth,
                dense_threshold=settings.similarity_threshold,
                bm25_min_score=3.0,
                doc_id=doc_id,
                rrf_k=60,
            )
            if cands:
                matches = reranker.rerank(
                    query=search_query,
                    candidates=cands,
                    top_k=top_k,
                    score_threshold=score_threshold,
                )
            else:
                matches = []
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
    except ValueError as exc:
        if "not found in the index" in str(exc):
            matches = []
        else:
            raise

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return matches, elapsed_ms


def main():
    print("=" * 80)
    print("LOCALRAG PHASE 4.8 — COMPREHENSIVE MULTI-DOCUMENT RETRIEVAL EVALUATION")
    print("=" * 80)

    benchmark_path = PROJECT_ROOT / "data" / "evaluation" / "multidoc_benchmark_155.json"
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    print(f"Loaded benchmark with {len(benchmark)} queries.")

    index = VectorIndex.load(settings.index_dir, settings.embedding_model, settings.chunk_size, settings.chunk_overlap)
    bm25_idx = BM25Index(index.chunks, k1=1.5, b=0.75)
    reranker = CrossEncoderReranker(settings.reranker_model, device="cpu", lazy_load=False)
    client = OllamaClient(settings.ollama_base_url, timeout=90.0)

    chunk_map = {c.chunk_id: c for c in index.chunks}

    # Step 1: Precompute query embeddings
    print("\n[Step 1/3] Precomputing embeddings for all benchmark queries...")
    query_embeddings = {}
    unique_queries = list(set(q["question"] for q in benchmark))
    batch_size = 32
    for i in range(0, len(unique_queries), batch_size):
        batch = unique_queries[i : i + batch_size]
        vecs = client.embed_batch(batch, settings.embedding_model)
        for q_text, vec in zip(batch, vecs):
            query_embeddings[q_text] = vec
    print(f"Precomputed {len(query_embeddings)} query embeddings successfully.")

    # Step 2: Evaluate 5 Strategies
    strategies = ["dense", "bm25", "hybrid", "bm25_rerank", "hybrid_rerank"]
    overall_results = {}

    for strat in strategies:
        print(f"\n[Step 2/3] Evaluating strategy: '{strat}'...")
        all_evals = []
        latencies = []

        for item in benchmark:
            matches, lat_ms = execute_strategy(
                strategy=strat,
                item=item,
                index=index,
                bm25_idx=bm25_idx,
                reranker=reranker,
                client=client,
                query_embeddings=query_embeddings,
                first_stage_depth=10,
                score_threshold=-4.0,
                top_k=5,
            )
            latencies.append(lat_ms)
            ev = evaluate_query_results(matches, item, chunk_map, k_values=[1, 3, 5])
            all_evals.append({"item": item, "eval": ev})

        # Slices
        test_slice = [x for x in all_evals if x["item"]["split"] == "test"]
        cal_slice = [x for x in all_evals if x["item"]["split"] == "calibration"]
        dev_slice = [x for x in all_evals if x["item"]["split"] == "dev"]

        # Latency slices
        test_lats = [latencies[i] for i, x in enumerate(all_evals) if x["item"]["split"] == "test"]
        cal_lats = [latencies[i] for i, x in enumerate(all_evals) if x["item"]["split"] == "calibration"]
        dev_lats = [latencies[i] for i, x in enumerate(all_evals) if x["item"]["split"] == "dev"]

        strat_metrics = {
            "held_out_test": aggregate_metrics(test_slice, test_lats),
            "calibration": aggregate_metrics(cal_slice, cal_lats),
            "development": aggregate_metrics(dev_slice, dev_lats),
            "full_benchmark": aggregate_metrics(all_evals, latencies),
        }

        # Category breakdown on full benchmark
        by_category = {}
        for cat in set(x["item"]["category"] for x in all_evals):
            cat_slice = [x for x in all_evals if x["item"]["category"] == cat]
            cat_lats = [latencies[i] for i, x in enumerate(all_evals) if x["item"]["category"] == cat]
            by_category[cat] = aggregate_metrics(cat_slice, cat_lats)
        strat_metrics["by_category"] = by_category

        overall_results[strat] = strat_metrics

        test_m = strat_metrics["held_out_test"]
        print(f"  --> HELD-OUT TEST: MRR={test_m['mrr']:.4f} | R@1={test_m['recall_at_1']:.4f} | R@3={test_m['recall_at_3']:.4f} | R@5={test_m['recall_at_5']:.4f} | nDCG@5={test_m['ndcg_at_5']:.4f} | DocHit@1={test_m['doc_hit_at_1']:.4f} | PageHit@1={test_m['page_hit_at_1']:.4f} | FAR={test_m['false_acceptance_rate']:.4f} | FRR={test_m['false_rejection_rate']:.4f} | Lat={test_m['latency']['mean_ms']}ms")

    # Step 3: Save results
    out_path = PROJECT_ROOT / "data" / "evaluation" / "phase_4_8_retrieval_results.json"
    out_path.write_text(json.dumps(overall_results, indent=2), encoding="utf-8")
    print(f"\n[Step 3/3] Complete evaluation results saved to: {out_path}")


if __name__ == "__main__":
    main()
