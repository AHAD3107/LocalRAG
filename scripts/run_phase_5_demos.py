"""Phase 5 demonstration runner across the 7 mandated EIA and technical workflows."""
from __future__ import annotations

import json
import logging
import sys
import time

from src.agent.agent_config import AgentConfig
from src.agent.orchestrator import AgentOrchestrator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("phase_5_demo")

DEMO_WORKFLOWS = [
    {
        "id": "demo_1",
        "title": "Basic Retrieval",
        "query": "What are the main objectives of EIA?",
        "session_id": "demo_session_1",
    },
    {
        "id": "demo_2",
        "title": "Multi-Document Comparison",
        "query": "Compare the objectives of EIA in Unit 1 with the purpose of EMP in Unit 3.",
        "session_id": "demo_session_2",
    },
    {
        "id": "demo_3",
        "title": "Document Summary",
        "query": "Summarize the main topics covered in Unit 2.",
        "session_id": "demo_session_3",
    },
    {
        "id": "demo_4",
        "title": "Study Assistant",
        "query": "Generate 5 difficult conceptual questions from Unit 1 and Unit 2.",
        "session_id": "demo_session_4",
    },
    {
        "id": "demo_5",
        "title": "Follow-up Conversation",
        "query": "Explain the concept of scoping in detail.",
        "session_id": "demo_session_4",  # Continuous session with demo 4
    },
    {
        "id": "demo_6",
        "title": "Evidence Verification",
        "query": "Which pages support the difference between screening and scoping?",
        "session_id": "demo_session_6",
    },
    {
        "id": "demo_7",
        "title": "Unanswerable Question",
        "query": "According to Unit 1, what is the annual budget of the EIA department?",
        "session_id": "demo_session_7",
    },
]


def run_demos():
    config = AgentConfig(
        model="llama3.2:1b",
        retrieval_strategy="hybrid_rerank",
        max_iterations=5,
        timeout_seconds=90.0,
    )
    orchestrator = AgentOrchestrator(config=config)

    results = []
    print("\n" + "=" * 80)
    print("EXECUTING LOCALRAG PHASE 5 AGENT DEMONSTRATION WORKFLOWS")
    print("=" * 80 + "\n")

    for wf in DEMO_WORKFLOWS:
        print(f"\n[{wf['id'].upper()}] {wf['title']}")
        print(f"Query: \"{wf['query']}\"")
        start = time.perf_counter()

        state = orchestrator.run(
            user_query=wf["query"],
            session_id=wf["session_id"],
        )
        elapsed = time.perf_counter() - start

        print(f"Latency: {elapsed:.2f}s | Steps: {state.step_count} | Abstained: {state.abstained}")
        print("Activity:")
        for act in state.activity_log:
            print(f"  -> {act}")
        print("Citations:")
        for c in state.citations:
            print(f"  * {c}")
        print(f"Answer snippet: {state.final_answer[:200]}...")

        results.append({
            "id": wf["id"],
            "title": wf["title"],
            "query": wf["query"],
            "session_id": wf["session_id"],
            "step_count": state.step_count,
            "latency_ms": state.total_latency_ms,
            "abstained": state.abstained,
            "activity_log": state.activity_log,
            "citations": state.citations,
            "final_answer": state.final_answer,
            "records_count": len(state.records),
        })

    with open("data/evaluation/phase_5_demo_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved demo results to data/evaluation/phase_5_demo_results.json\n")


if __name__ == "__main__":
    run_demos()

