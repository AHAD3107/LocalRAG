"""Enriches and stratifies the 155-query multi-document benchmark for LocalRAG Phase 4.8.

Enriches each benchmark query with:
- relevant_page_numbers: List of exact page numbers containing the evidence
- evidence_passages: List of text passages from the ground-truth chunks
- is_unanswerable: Explicit boolean flag (True for unanswerable/negative queries)
- split: Partitioned into 'dev' (20%), 'calibration' (40%), and 'test' (40%) sets
  stratified across all 8 query categories.

Outputs:
- data/evaluation/multidoc_benchmark_155.json
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from src.storage.vector_index import VectorIndex


def main():
    raw_path = PROJECT_ROOT / "data" / "evaluation" / "multidoc_benchmark.json"
    raw_data = json.loads(raw_path.read_text(encoding="utf-8"))

    index = VectorIndex.load(
        settings.index_dir,
        settings.embedding_model,
        settings.chunk_size,
        settings.chunk_overlap,
    )
    chunk_map = {c.chunk_id: c for c in index.chunks}

    # Stratified split: Dev (~20%), Calibration (~40%), Test (~40%)
    by_cat = defaultdict(list)
    for q in raw_data:
        by_cat[q["category"]].append(q)

    enriched_items = []
    split_counts = defaultdict(lambda: defaultdict(int))

    for cat, items in sorted(by_cat.items()):
        sorted_items = sorted(items, key=lambda x: x["question_id"])
        n = len(sorted_items)
        # Ratio: 20% dev, 40% cal, 40% test
        # Rounding indices:
        # For n=25: dev=5 (0..4), cal=10 (5..14), test=10 (15..24)
        # For n=20: dev=4 (0..3), cal=8 (4..11), test=8 (12..19)
        # For n=15: dev=3 (0..2), cal=6 (3..8), test=6 (9..14)
        n_dev = round(n * 0.20)
        n_cal = round(n * 0.40)
        # Remainder to test
        n_test = n - n_dev - n_cal

        for i, item in enumerate(sorted_items):
            if i < n_dev:
                split = "dev"
            elif i < n_dev + n_cal:
                split = "calibration"
            else:
                split = "test"

            split_counts[split][cat] += 1

            cids = item.get("relevant_chunk_ids", [])
            page_numbers = sorted(list(set(chunk_map[cid].page_number for cid in cids if cid in chunk_map)))
            evidence_passages = [chunk_map[cid].text for cid in cids if cid in chunk_map]

            is_unanswerable = item.get("should_reject", False) or item.get("category") in ("Unsupported", "Hard Negative")

            enriched_items.append({
                "question_id": item["question_id"],
                "question": item["question"],
                "category": item["category"],
                "expected_answer": item["expected_answer"],
                "relevant_doc_id": item.get("relevant_doc_id"),
                "relevant_chunk_ids": cids,
                "relevant_page_numbers": page_numbers,
                "evidence_passages": evidence_passages,
                "is_unanswerable": is_unanswerable,
                "should_reject": item.get("should_reject", False),
                "history": item.get("history", []),
                "split": split,
            })

    # Sort final items by question_id
    enriched_items.sort(key=lambda x: x["question_id"])

    out_path = PROJECT_ROOT / "data" / "evaluation" / "multidoc_benchmark_155.json"
    out_path.write_text(json.dumps(enriched_items, indent=2), encoding="utf-8")

    print(f"Enriched benchmark written to {out_path}")
    print(f"Total queries: {len(enriched_items)}")
    print("Split summary:")
    for s in ["dev", "calibration", "test"]:
        total_in_split = sum(split_counts[s].values())
        print(f"  {s.upper()}: {total_in_split} queries ({dict(split_counts[s])})")


if __name__ == "__main__":
    main()
