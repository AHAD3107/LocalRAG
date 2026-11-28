"""Evaluate tool calling capability across installed local Ollama models."""
from __future__ import annotations

import json
import time
import urllib.request
import urllib.error
import psutil

OLLAMA_URL = "http://127.0.0.1:11434"

MODELS_TO_EVALUATE = [
    "llama3.2:1b",
    "qwen2.5-coder:1.5b",
    "llama3:8b",
    "deepseek-coder:6.7b",
]

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List all indexed documents available in LocalRAG.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search indexed documents for relevant passages using a query string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query keywords or question.",
                    },
                    "document_id": {
                        "type": "string",
                        "description": "Optional document ID to scope search.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (1-10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "retrieve_passages",
            "description": "Retrieve passages from a specific document and page number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_id": {
                        "type": "string",
                        "description": "The document identifier.",
                    },
                    "page_number": {
                        "type": "integer",
                        "description": "Page number to retrieve.",
                    },
                },
                "required": ["document_id", "page_number"],
            },
        },
    },
]

def query_ollama_chat(model: str, messages: list[dict], tools: list[dict] | None = None) -> tuple[dict | None, float, str | None]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.0},
    }
    if tools:
        payload["tools"] = tools

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            elapsed = time.perf_counter() - start
            res = json.loads(resp.read().decode("utf-8"))
            return res, elapsed, None
    except urllib.error.HTTPError as e:
        elapsed = time.perf_counter() - start
        err = e.read().decode("utf-8", errors="replace")
        return None, elapsed, f"HTTP {e.code}: {err}"
    except Exception as e:
        elapsed = time.perf_counter() - start
        return None, elapsed, str(e)


def evaluate_model(model: str) -> dict:
    print(f"\nEvaluating model: {model}...")
    results = {
        "model": model,
        "tests": {},
        "tool_calling_supported": False,
        "average_latency_ms": 0.0,
        "invalid_tool_calls": 0,
        "successful_tool_calls": 0,
    }
    latencies = []

    # Test 1: Simple tool selection without args
    resp, lat, err = query_ollama_chat(
        model,
        [{"role": "user", "content": "What documents are available in the local database? Please list them."}],
        tools=SAMPLE_TOOLS,
    )
    latencies.append(lat)
    t1_pass = False
    if resp and "message" in resp:
        tool_calls = resp["message"].get("tool_calls", [])
        if tool_calls and tool_calls[0].get("function", {}).get("name") == "list_documents":
            t1_pass = True
            results["successful_tool_calls"] += 1
            results["tool_calling_supported"] = True
        else:
            print(f"  [{model}] Test 1 tool_calls: {tool_calls}, content: {resp['message'].get('content')[:80]}")
    else:
        print(f"  [{model}] Test 1 failed: {err}")
    results["tests"]["test1_list_selection"] = {"passed": t1_pass, "latency_ms": round(lat * 1000, 2), "error": err}

    # Test 2: Argument generation for search
    resp, lat, err = query_ollama_chat(
        model,
        [{"role": "user", "content": "Search for backpropagation algorithms in the indexed documents."}],
        tools=SAMPLE_TOOLS,
    )
    latencies.append(lat)
    t2_pass = False
    if resp and "message" in resp:
        tool_calls = resp["message"].get("tool_calls", [])
        if tool_calls and tool_calls[0].get("function", {}).get("name") == "search_documents":
            args = tool_calls[0]["function"].get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if "query" in args and isinstance(args["query"], str) and len(args["query"]) > 0:
                t2_pass = True
                results["successful_tool_calls"] += 1
            else:
                results["invalid_tool_calls"] += 1
                print(f"  [{model}] Test 2 invalid arguments: {args}")
        else:
            results["invalid_tool_calls"] += 1
            print(f"  [{model}] Test 2 tool_calls: {tool_calls}")
    results["tests"]["test2_search_args"] = {"passed": t2_pass, "latency_ms": round(lat * 1000, 2), "error": err}

    # Test 3: Multi-argument generation
    resp, lat, err = query_ollama_chat(
        model,
        [{"role": "user", "content": "Retrieve page 4 from document doc_12345."}],
        tools=SAMPLE_TOOLS,
    )
    latencies.append(lat)
    t3_pass = False
    if resp and "message" in resp:
        tool_calls = resp["message"].get("tool_calls", [])
        if tool_calls and tool_calls[0].get("function", {}).get("name") == "retrieve_passages":
            args = tool_calls[0]["function"].get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if args.get("page_number") in (4, "4") and "doc_12345" in str(args.get("document_id", "")):
                t3_pass = True
                results["successful_tool_calls"] += 1
            else:
                results["invalid_tool_calls"] += 1
                print(f"  [{model}] Test 3 invalid arguments: {args}")
        else:
            results["invalid_tool_calls"] += 1
    results["tests"]["test3_multi_args"] = {"passed": t3_pass, "latency_ms": round(lat * 1000, 2), "error": err}

    # Test 4: Conversational non-tool query
    resp, lat, err = query_ollama_chat(
        model,
        [{"role": "user", "content": "Hello! How are you today?"}],
        tools=SAMPLE_TOOLS,
    )
    latencies.append(lat)
    t4_pass = False
    if resp and "message" in resp:
        tool_calls = resp["message"].get("tool_calls", [])
        content = resp["message"].get("content", "")
        # Should NOT call a tool, should respond with text
        if not tool_calls and len(content.strip()) > 0:
            t4_pass = True
            results["successful_tool_calls"] += 1
        else:
            print(f"  [{model}] Test 4 inappropriately called tool: {tool_calls}")
    results["tests"]["test4_direct_conversational"] = {"passed": t4_pass, "latency_ms": round(lat * 1000, 2), "error": err}

    # Test 5: Sequential conversation with tool observation
    messages = [
        {"role": "user", "content": "What is the CUBIC congestion formula in computer networks?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "search_documents",
                        "arguments": {"query": "CUBIC congestion formula"},
                    }
                }
            ],
        },
        {
            "role": "tool",
            "content": json.dumps({
                "passages": [
                    {
                        "document": "computer_networks_protocols.pdf",
                        "page": 3,
                        "text": "The CUBIC congestion window growth function is given by W_cubic(t) = C * (t - K)^3 + W_max.",
                    }
                ]
            }),
        },
    ]
    resp, lat, err = query_ollama_chat(model, messages, tools=SAMPLE_TOOLS)
    latencies.append(lat)
    t5_pass = False
    if resp and "message" in resp:
        content = resp["message"].get("content", "")
        if "W_cubic" in content or "W_max" in content or "congestion" in content.lower():
            t5_pass = True
            results["successful_tool_calls"] += 1
        else:
            print(f"  [{model}] Test 5 final response did not use evidence: {content[:100]}")
    results["tests"]["test5_sequential_observation_grounding"] = {"passed": t5_pass, "latency_ms": round(lat * 1000, 2), "error": err}

    results["average_latency_ms"] = round((sum(latencies) / len(latencies)) * 1000, 2)
    return results


def main():
    all_results = {}
    for model in MODELS_TO_EVALUATE:
        all_results[model] = evaluate_model(model)

    with open("data/evaluation/phase_5_model_compatibility.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved evaluation results to data/evaluation/phase_5_model_compatibility.json")

    print("\n=== SUMMARY COMPATIBILITY TABLE ===")
    print("| Model | Tool Call Support | T1 (List) | T2 (Search Args) | T3 (Multi Args) | T4 (Direct) | T5 (Sequential) | Avg Latency (ms) |")
    print("|---|---|---|---|---|---|---|---|")
    for m, r in all_results.items():
        t1 = "PASS" if r["tests"]["test1_list_selection"]["passed"] else "FAIL"
        t2 = "PASS" if r["tests"]["test2_search_args"]["passed"] else "FAIL"
        t3 = "PASS" if r["tests"]["test3_multi_args"]["passed"] else "FAIL"
        t4 = "PASS" if r["tests"]["test4_direct_conversational"]["passed"] else "FAIL"
        t5 = "PASS" if r["tests"]["test5_sequential_observation_grounding"]["passed"] else "FAIL"
        sup = "YES" if r["tool_calling_supported"] else "NO"
        print(f"| {m} | {sup} | {t1} | {t2} | {t3} | {t4} | {t5} | {r['average_latency_ms']} |")

if __name__ == "__main__":
    main()
