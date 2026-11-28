"""Offline Terminal CLI for LocalRAG Agentic AI.

Runs 100% locally with zero internet connection, zero cloud telemetry, and zero browser dependency.
"""
from __future__ import annotations

import os
import sys
import time

# Ensure project root is in sys.path
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.agent.agent_config import AgentConfig
from src.agent.orchestrator import AgentOrchestrator
from src.tools.document_tools import list_documents


def print_banner():
    print("=" * 70)
    print("  LOCALRAG — 100% OFFLINE AGENTIC AI TERMINAL")
    print("  Hardware Accelerated • Zero Cloud Dependency • Full Tool Suite")
    print("=" * 70)
    print("Commands:")
    print("  'exit' or 'quit' -> Exit the terminal")
    print("  'clear'          -> Clear conversation session memory")
    print("  'docs'           -> List all locally indexed PDF documents")
    print("=" * 70)


def show_documents():
    try:
        docs = list_documents()
        if not docs:
            print("\n[!] No documents indexed yet. Place PDFs in data/documents and index them.\n")
            return
        print("\n--- LOCALLY INDEXED DOCUMENTS ---")
        for i, doc in enumerate(docs, 1):
            print(f" {i}. {doc['filename']} (ID: {doc['document_id'][:12]}..., Chunks: {doc['chunk_count']}, Pages: {doc['page_count']})")
        print("---------------------------------\n")
    except Exception as exc:
        print(f"\n[!] Error listing documents: {exc}\n")


def main():
    print_banner()
    show_documents()

    config = AgentConfig(
        model=os.getenv("CHAT_MODEL_DEFAULT", "llama3.2:1b"),
        retrieval_strategy="hybrid_rerank",
        max_iterations=5,
        timeout_seconds=60.0,
    )
    orchestrator = AgentOrchestrator(config=config)
    session_id = f"cli_session_{int(time.time())}"

    print(f"[*] Agent initialized with model '{config.model}' and strategy '{config.retrieval_strategy}'.")
    print("[*] Ready. Type your question or task below:\n")

    while True:
        try:
            user_input = input("\nYou > ").strip()
            if not user_input:
                continue

            cmd = user_input.lower()
            if cmd in ("exit", "quit", "q"):
                print("\n[*] Exiting LocalRAG. Goodbye!\n")
                break
            elif cmd == "clear":
                session_id = f"cli_session_{int(time.time())}"
                print("\n[*] Conversation session memory cleared.\n")
                continue
            elif cmd == "docs":
                show_documents()
                continue

            print("\n[*] Agent thinking and selecting tools...")
            start_t = time.perf_counter()
            state = orchestrator.run(
                user_query=user_input,
                session_id=session_id,
            )
            elapsed = time.perf_counter() - start_t

            # Display agent activity log
            if state.activity_log:
                print("\n--- Agent Execution Trace ---")
                for act in state.activity_log:
                    print(f"  * {act}")
                print("-----------------------------")

            # Display final answer
            print(f"\nAgent:\n{state.final_answer}\n")

            # Display citations
            if state.citations:
                print("Sources & Citations:")
                for citation in state.citations:
                    print(f"  [+] {citation}")

            print(f"\n(Completed in {elapsed:.2f}s across {state.step_count} step(s))\n" + "-" * 70)

        except KeyboardInterrupt:
            print("\n\n[*] Interrupted by user. Exiting...")
            break
        except Exception as err:
            print(f"\n[!] Error during agent execution: {err}\n")


if __name__ == "__main__":
    main()
