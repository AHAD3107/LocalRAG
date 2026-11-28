"""Phase 4.8 Hardware Performance, Latency, and Throughput Profiler.

Measures:
1. Cold startup vs warm retrieval latencies:
   - Index load
   - BM25 build
   - Cross-Encoder initialization
   - Cold first query
2. Warm isolated component latencies (30 iterations):
   - Embedding generation (nomic-embed-text)
   - BM25 lexical search
   - Dense cosine similarity
   - Reciprocal Rank Fusion
   - Cross-Encoder scoring
   - Rejection threshold filtering
   - End-to-end retrieval
3. LLM generation streaming metrics:
   - Time To First Token (TTFT in ms)
   - Tokens per second (tok/s)
   - Total generation latency (ms)
4. Hardware resource telemetry:
   - CPU % (psutil)
   - RAM used & % (psutil)
   - GPU VRAM & Temperature (nvidia-smi)

Outputs:
- data/evaluation/phase_4_8_performance_results.json
"""
from __future__ import annotations

import json
import logging
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import psutil

from config import settings
from src.embeddings.ollama import OllamaClient
from src.generation.prompt import build_prompt
from src.monitoring.system_monitor import get_gpu_metrics
from src.retrieval.bm25_search import BM25Index
from src.retrieval.hybrid_search import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.search import search as dense_search
from src.storage.vector_index import VectorIndex

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main():
    print("=" * 80)
    print("LOCALRAG PHASE 4.8 — PERFORMANCE, LATENCY & RESOURCE PROFILER")
    print("=" * 80)

    # 1. Cold Startup
    t0 = time.perf_counter()
    index = VectorIndex.load(settings.index_dir, settings.embedding_model, settings.chunk_size, settings.chunk_overlap)
    cold_index_load_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    bm25_idx = BM25Index(index.chunks, k1=1.5, b=0.75)
    cold_bm25_build_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    reranker = CrossEncoderReranker(settings.reranker_model, device="cpu", lazy_load=False)
    cold_reranker_load_ms = (time.perf_counter() - t0) * 1000.0

    client = OllamaClient(settings.ollama_base_url, timeout=90.0)

    test_query = "What is the ARIES recovery algorithm in database systems?"
    t0 = time.perf_counter()
    cold_qvec = client.embed(test_query, settings.embedding_model)
    cold_embed_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    b_cands = bm25_idx.search(test_query, top_k=10, min_score=3.0)
    _ = reranker.rerank(test_query, b_cands, top_k=4, score_threshold=-4.0)
    cold_rerank_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Cold Index Load:        {cold_index_load_ms:8.2f} ms")
    print(f"Cold BM25 Build:        {cold_bm25_build_ms:8.2f} ms")
    print(f"Cold Reranker Load:     {cold_reranker_load_ms:8.2f} ms")
    print(f"Cold First Embedding:   {cold_embed_ms:8.2f} ms")
    print(f"Cold First Rerank:      {cold_rerank_ms:8.2f} ms")

    # 2. Warm iterations across components
    print("\nWarming up components (5 iterations)...")
    for _ in range(5):
        _ = client.embed(test_query, settings.embedding_model)
        c1 = bm25_idx.search(test_query, top_k=10, min_score=3.0)
        c2 = dense_search(index, cold_qvec, top_k=10, threshold=0.55)
        c_rrf, _ = reciprocal_rank_fusion(c2, c1, rrf_k=60, top_k=10)
        _ = reranker.rerank(test_query, c_rrf, top_k=4, score_threshold=-4.0)

    num_reps = 30
    print(f"\nRunning {num_reps} warm repetitions across components...")
    queries = [
        "What is the ARIES recovery algorithm in database systems?",
        "What is the default value for Prior Knowledge P(L0) in BKT?",
        "What is the minimum encapsulation header overhead of an Ethernet packet?",
        "What memory size threshold determines when PyMalloc delegates to system malloc?",
        "What background engine streams outbox records from PostgreSQL WAL to Kafka?",
    ]

    embed_times = []
    bm25_times = []
    dense_times = []
    rrf_times = []
    rerank_times = []
    e2e_retrieval_times = []

    for i in range(num_reps):
        q = queries[i % len(queries)]

        # Embedding
        t_0 = time.perf_counter()
        q_vec = client.embed(q, settings.embedding_model)
        embed_times.append((time.perf_counter() - t_0) * 1000.0)

        # BM25
        t_0 = time.perf_counter()
        c_bm25 = bm25_idx.search(q, top_k=10, min_score=3.0)
        bm25_times.append((time.perf_counter() - t_0) * 1000.0)

        # Dense
        t_0 = time.perf_counter()
        c_dense = dense_search(index, q_vec, top_k=10, threshold=settings.similarity_threshold)
        dense_times.append((time.perf_counter() - t_0) * 1000.0)

        # RRF Fusion
        t_0 = time.perf_counter()
        c_rrf, _ = reciprocal_rank_fusion(c_dense, c_bm25, rrf_k=60, top_k=10)
        rrf_times.append((time.perf_counter() - t_0) * 1000.0)

        # Cross-Encoder
        t_0 = time.perf_counter()
        _ = reranker.rerank(q, c_rrf, top_k=4, score_threshold=-4.0)
        rerank_times.append((time.perf_counter() - t_0) * 1000.0)

        # Full E2E Hybrid + Rerank
        t_e2e_0 = time.perf_counter()
        qv_e2e = client.embed(q, settings.embedding_model)
        cb = bm25_idx.search(q, top_k=10, min_score=3.0)
        cd = dense_search(index, qv_e2e, top_k=10, threshold=settings.similarity_threshold)
        crrf, _ = reciprocal_rank_fusion(cd, cb, rrf_k=60, top_k=10)
        _ = reranker.rerank(q, crrf, top_k=4, score_threshold=-4.0)
        e2e_retrieval_times.append((time.perf_counter() - t_e2e_0) * 1000.0)

    # 3. LLM Generation Profiling (TTFT, tok/s, total)
    print("\nMeasuring LLM token generation throughput and TTFT (5 runs)...")
    ttft_list = []
    tokens_per_sec_list = []
    total_gen_list = []

    for i in range(5):
        q = queries[i]
        cands = bm25_idx.search(q, top_k=4, min_score=3.0)
        prompt = build_prompt(q, cands)

        t_gen_0 = time.perf_counter()
        first_token_time = None
        token_count = 0

        for token in client.chat_stream(prompt, model=settings.chat_model_default):
            if first_token_time is None and token:
                first_token_time = time.perf_counter()
            token_count += 1

        t_gen_end = time.perf_counter()
        total_gen_ms = (t_gen_end - t_gen_0) * 1000.0

        if first_token_time:
            ttft_ms = (first_token_time - t_gen_0) * 1000.0
            gen_duration = t_gen_end - first_token_time
            tps = token_count / gen_duration if gen_duration > 0 else 0.0
            ttft_list.append(ttft_ms)
            tokens_per_sec_list.append(tps)
            total_gen_list.append(total_gen_ms)

    # 4. Hardware Resources
    cpu_pct = psutil.cpu_percent(interval=0.1)
    vm = psutil.virtual_memory()
    gpu_data = get_gpu_metrics() or {}

    results = {
        "cold_latencies_ms": {
            "index_load": round(cold_index_load_ms, 2),
            "bm25_build": round(cold_bm25_build_ms, 2),
            "reranker_load": round(cold_reranker_load_ms, 2),
            "first_embedding": round(cold_embed_ms, 2),
            "first_reranking": round(cold_rerank_ms, 2),
        },
        "warm_retrieval_components_ms": {
            "embedding": {
                "mean": round(statistics.mean(embed_times), 2),
                "p50": round(statistics.median(embed_times), 2),
                "p95": round(float(np.percentile(embed_times, 95)), 2),
            },
            "bm25_search": {
                "mean": round(statistics.mean(bm25_times), 2),
                "p50": round(statistics.median(bm25_times), 2),
                "p95": round(float(np.percentile(bm25_times, 95)), 2),
            },
            "dense_search": {
                "mean": round(statistics.mean(dense_times), 2),
                "p50": round(statistics.median(dense_times), 2),
                "p95": round(float(np.percentile(dense_times, 95)), 2),
            },
            "rrf_fusion": {
                "mean": round(statistics.mean(rrf_times), 2),
                "p50": round(statistics.median(rrf_times), 2),
                "p95": round(float(np.percentile(rrf_times, 95)), 2),
            },
            "cross_encoder": {
                "mean": round(statistics.mean(rerank_times), 2),
                "p50": round(statistics.median(rerank_times), 2),
                "p95": round(float(np.percentile(rerank_times, 95)), 2),
            },
            "end_to_end_retrieval": {
                "mean": round(statistics.mean(e2e_retrieval_times), 2),
                "p50": round(statistics.median(e2e_retrieval_times), 2),
                "p95": round(float(np.percentile(e2e_retrieval_times, 95)), 2),
            },
        },
        "llm_generation_metrics": {
            "model": settings.chat_model_default,
            "ttft_ms": {
                "mean": round(statistics.mean(ttft_list), 2) if ttft_list else 0.0,
                "p50": round(statistics.median(ttft_list), 2) if ttft_list else 0.0,
            },
            "tokens_per_second": {
                "mean": round(statistics.mean(tokens_per_sec_list), 2) if tokens_per_sec_list else 0.0,
                "p50": round(statistics.median(tokens_per_sec_list), 2) if tokens_per_sec_list else 0.0,
            },
            "total_generation_latency_ms": {
                "mean": round(statistics.mean(total_gen_list), 2) if total_gen_list else 0.0,
                "p50": round(statistics.median(total_gen_list), 2) if total_gen_list else 0.0,
            },
        },
        "system_telemetry": {
            "cpu_percent": cpu_pct,
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_percent": vm.percent,
            "gpu": gpu_data,
        },
    }

    out_file = PROJECT_ROOT / "data" / "evaluation" / "phase_4_8_performance_results.json"
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved performance results to: {out_file}")

    print("\n--- Summary Performance Highlights ---")
    print(f"Warm E2E Retrieval: Mean {results['warm_retrieval_components_ms']['end_to_end_retrieval']['mean']} ms (P95: {results['warm_retrieval_components_ms']['end_to_end_retrieval']['p95']} ms)")
    print(f"LLM TTFT:          Mean {results['llm_generation_metrics']['ttft_ms']['mean']} ms")
    print(f"LLM Tok/Sec:       Mean {results['llm_generation_metrics']['tokens_per_second']['mean']} tokens/s")
    print(f"System RAM:        {results['system_telemetry']['ram_used_gb']} / {results['system_telemetry']['ram_total_gb']} GB ({results['system_telemetry']['ram_percent']}%)")
    if gpu_data.get("available"):
        print(f"GPU VRAM:          {gpu_data.get('vram_used_gb')} / {gpu_data.get('vram_total_gb')} GB ({gpu_data.get('vram_pct')}%)")
        print(f"GPU Temp:          {gpu_data.get('temperature_c')} °C")


if __name__ == "__main__":
    main()

