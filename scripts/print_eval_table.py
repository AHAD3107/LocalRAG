import json

data = json.load(open("data/evaluation/phase_4_8_retrieval_results.json"))

print(f"{'Strategy':16s} | {'Split':14s} | {'MRR':6s} | {'R@1':6s} | {'R@3':6s} | {'R@5':6s} | {'nDCG@5':7s} | {'DocHit@1':8s} | {'PageHit@1':9s} | {'FAR':6s} | {'FRR':6s} | {'Latency':8s}")
print("-" * 125)
for strat in ["dense", "bm25", "hybrid", "bm25_rerank", "hybrid_rerank"]:
    for split in ["held_out_test", "calibration", "full_benchmark"]:
        m = data[strat][split]
        print(f"{strat:16s} | {split:14s} | {m['mrr']:0.4f} | {m['recall_at_1']:0.4f} | {m['recall_at_3']:0.4f} | {m['recall_at_5']:0.4f} | {m['ndcg_at_5']:0.4f} | {m['doc_hit_at_1']:0.4f} | {m['page_hit_at_1']:0.4f} | {m['false_acceptance_rate']:0.4f} | {m['false_rejection_rate']:0.4f} | {m['latency']['mean_ms']:7.2f}ms")

