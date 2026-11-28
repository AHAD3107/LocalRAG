"""Gradio frontend that calls the LocalRAG API."""
from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Iterator

# Ensure project root is in sys.path for direct script execution
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import gradio as gr
import gradio_client.utils as _client_utils
import httpx

# Patch gradio_client bug where boolean JSON schemas (e.g. additionalProperties: True) cause TypeError in api_info
_orig_json_schema_to_python_type = _client_utils._json_schema_to_python_type


def _safe_json_schema_to_python_type(schema, defs):
    if isinstance(schema, bool):
        return "bool"
    return _orig_json_schema_to_python_type(schema, defs)


_client_utils._json_schema_to_python_type = _safe_json_schema_to_python_type

from src.monitoring.system_monitor import format_resource_visualization


def get_api_url() -> str:
    """Resolve API URL with environment precedence: API_URL > http://{API_HOST}:{API_PORT} > http://127.0.0.1:8000."""
    url = os.getenv("API_URL")
    if url and url.strip():
        return url.strip().rstrip("/")
    host = os.getenv("API_HOST", "127.0.0.1").strip()
    port = os.getenv("API_PORT", "8000").strip()
    return f"http://{host}:{port}".rstrip("/")


API_URL = get_api_url()
DEFAULT_CHAT_MODEL = os.getenv("CHAT_MODEL_DEFAULT", "llama3.2:1b")
ADVANCED_CHAT_MODEL = os.getenv("CHAT_MODEL_ADVANCED", "llama3:8b")
AVAILABLE_MODELS = [DEFAULT_CHAT_MODEL, ADVANCED_CHAT_MODEL]

DocumentChoice = tuple[str, str]


def _document_choices() -> tuple[list[DocumentChoice], str | None]:
    try:
        response = httpx.get(f"{API_URL}/documents", timeout=2.0)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict):
            payload = payload.get("value")
        if not isinstance(payload, list):
            return [], "Document service returned an invalid response."
        choices: list[DocumentChoice] = []
        for item in payload:
            if not isinstance(item, dict):
                return [], "Document service returned an invalid document entry."
            filename = item.get("filename")
            document_id = item.get("document_id")
            if not isinstance(filename, str) or not isinstance(document_id, str):
                return [], "Document service returned an invalid document entry."
            choices.append((filename, document_id))
        return choices, None
    except httpx.HTTPStatusError as exc:
        return [], f"Could not load documents (HTTP {exc.response.status_code})."
    except (httpx.HTTPError, ValueError) as exc:
        return [], f"Could not load documents: {exc}. Ensure FastAPI backend is running at {API_URL}."


def _dropdown_update(
    choices: list[DocumentChoice],
    selected_value: str | None = None,
) -> dict[str, object]:
    valid_values = {value for _, value in choices}
    if selected_value not in valid_values:
        selected_value = choices[0][1] if choices else None
    return gr.update(choices=choices, value=selected_value, type="value")


def _scope_choices(choices: list[DocumentChoice]) -> list[tuple[str, str]]:
    return [("All Documents", "")] + [(name, doc_id) for name, doc_id in choices]


def list_documents() -> list[DocumentChoice]:
    """Return valid label/value choices for the initial dropdown state."""
    choices, _ = _document_choices()
    return choices


def refresh_documents() -> tuple[str, dict[str, object]]:
    choices, error = _document_choices()
    if error:
        return error, _dropdown_update([])
    if not choices:
        return "No indexed documents.", _dropdown_update([])
    return f"Loaded {len(choices)} indexed document(s).", _dropdown_update(choices)


def refresh_ui() -> tuple[str, dict[str, object], dict[str, object]]:
    status, doc_update = refresh_documents()
    choices, _ = _document_choices()
    scope_update = gr.update(choices=_scope_choices(choices), value="")
    return status, doc_update, scope_update


def upload_pdf(file: str | None) -> tuple[str, dict[str, object]]:
    if not file:
        status, update = refresh_documents()
        return f"Choose a PDF first. {status}", update
    try:
        with open(file, "rb") as handle:
            response = httpx.post(
                f"{API_URL}/upload",
                files={"file": (os.path.basename(file), handle, "application/pdf")},
                timeout=120,
            )
        response.raise_for_status()
        data = response.json()
        refresh_status, update = refresh_documents()
        return f"Indexed {data['filename']} ({data['chunks']} chunks). {refresh_status}", update
    except httpx.HTTPStatusError as exc:
        refresh_status, update = refresh_documents()
        if exc.response.status_code == 409:
            return (
                "This document is already indexed. Select it from the indexed collection instead of uploading it again. "
                f"{refresh_status}",
                update,
            )
        detail = ""
        try:
            body = exc.response.json()
            if isinstance(body, dict) and "detail" in body:
                detail = f": {body['detail']}"
        except Exception:
            pass
        return f"Upload failed (HTTP {exc.response.status_code}{detail}). {refresh_status}", update
    except (OSError, httpx.HTTPError, ValueError) as exc:
        refresh_status, update = refresh_documents()
        return f"Upload failed: {exc}. {refresh_status}", update


def upload_ui(file: str | None) -> tuple[str, dict[str, object], dict[str, object]]:
    status, doc_update = upload_pdf(file)
    choices, _ = _document_choices()
    scope_update = gr.update(choices=_scope_choices(choices), value="")
    return status, doc_update, scope_update


def ask(question: str, model: str | None = None) -> tuple[str, str]:
    """Single-turn query helper for backwards compatibility."""
    if not question.strip():
        return "", "Enter a question."
    payload: dict[str, str] = {"question": question}
    if model:
        payload["model"] = model
    try:
        response = httpx.post(f"{API_URL}/query", json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        sources = "\n".join(f"- {item['filename']} page {item['page']} (score {item['score']:.3f})" for item in data["sources"])
        return data["answer"], sources or "No supporting sources."
    except (httpx.HTTPError, ValueError) as exc:
        return "", f"Query failed: {exc}"


def chat(
    message: str,
    history: list[list[str]] | None,
    model: str = DEFAULT_CHAT_MODEL,
    selected_doc_id: str | None = None,
) -> tuple[str, list[list[str]], str]:
    """Synchronous conversational query handler maintaining chat history and source citations."""
    current_history = history or []
    query_text = message.strip()
    if not query_text:
        return "", current_history, "Please enter a valid question."

    payload: dict[str, object] = {
        "question": query_text,
        "model": model,
        "history": current_history,
    }
    if selected_doc_id and str(selected_doc_id).strip():
        payload["doc_id"] = str(selected_doc_id).strip()

    try:
        response = httpx.post(f"{API_URL}/query", json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        answer = data.get("answer", "No response generated.")
        sources_list = data.get("sources", [])

        if sources_list:
            sources_md = "\n".join(
                f"- **{s['filename']}** — Page {s['page']} (similarity: {s['score']:.3f})"
                for s in sources_list
            )
        else:
            sources_md = "No supporting document evidence found."

        updated_history = current_history + [[query_text, answer]]
        return "", updated_history, sources_md
    except httpx.HTTPStatusError as exc:
        error_msg = f"API Error (HTTP {exc.response.status_code}): {exc.response.text}"
        return "", current_history + [[query_text, error_msg]], error_msg
    except (httpx.HTTPError, ValueError) as exc:
        error_msg = f"Service unavailable: {exc}"
        return "", current_history + [[query_text, error_msg]], error_msg


def chat_stream(
    message: str,
    history: list[list[str]] | None,
    model: str = DEFAULT_CHAT_MODEL,
    selected_doc_id: str | None = None,
    interaction_mode: str = "Mode 1: Direct RAG",
    agent_strategy: str = "hybrid_rerank",
    max_tool_calls: int = 5,
    request: gr.Request | None = None,
) -> Iterator[tuple[str, list[list[str]], str]]:
    """Token-streaming conversational query handler supporting Direct RAG and Agent Assistant."""
    current_history = history or []
    query_text = message.strip()
    if not query_text:
        yield "", current_history, "Please enter a valid question."
        return

    # Route to Mode 2: Agent Assistant if selected
    if interaction_mode == "Mode 2: Agent Assistant":
        from src.agent.orchestrator import AgentOrchestrator
        from src.agent.agent_config import AgentConfig

        yield "", current_history + [[query_text, "*Reading your documents and planning a response...*"]], "Getting things ready..."

        try:
            config = AgentConfig(
                model=model,
                retrieval_strategy=agent_strategy,
                max_iterations=int(max_tool_calls),
                timeout_seconds=60.0,
            )
            orchestrator = AgentOrchestrator(config=config)
            state = orchestrator.run(
                user_query=query_text,
                session_id=request.session_hash if request is not None else uuid.uuid4().hex,
                model=model,
                retrieval_strategy=agent_strategy,
                document_scope=selected_doc_id,
            )

            activity_lines = [f"- {act}" for act in state.activity_log]
            activity_md = "\n".join(activity_lines) if activity_lines else "- Completed execution"

            citations_lines = [f"- **{c}**" for c in state.citations]
            citations_md = "\n".join(citations_lines) if citations_lines else "No direct citations retrieved."

            sources_panel = (
                f"### What I looked at\n{activity_md}\n\n"
                f"### Sources\n{citations_md}\n\n"
                f"*Finished in {state.total_latency_ms:.1f}ms, using {state.step_count} step(s).*"
            )

            final_history = current_history + [[query_text, state.final_answer]]
            yield "", final_history, sources_panel
            return
        except Exception as exc:
            err_msg = f"Agent Assistant execution error: {exc}"
            yield "", current_history + [[query_text, err_msg]], err_msg
            return

    # Mode 1: Legacy Direct RAG via FastAPI Streaming
    payload: dict[str, object] = {
        "question": query_text,
        "model": model,
        "history": current_history,
    }
    if selected_doc_id and str(selected_doc_id).strip():
        payload["doc_id"] = str(selected_doc_id).strip()

    accumulated_answer = ""
    sources_md = "Retrieving relevant context..."
    yield "", current_history + [[query_text, ""]], sources_md

    try:
        with httpx.stream("POST", f"{API_URL}/query/stream", json=payload, timeout=120) as response:
            response.raise_for_status()
            current_event = None
            for line in response.iter_lines():
                if not line:
                    continue
                if line.startswith("event:"):
                    current_event = line.replace("event:", "").strip()
                    continue
                if line.startswith("data:"):
                    raw_data = line.replace("data:", "", 1).strip()
                    try:
                        data = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue

                    if current_event == "sources":
                        sources_list = data.get("sources", [])
                        if sources_list:
                            sources_md = "\n".join(
                                f"- **{s['filename']}** — Page {s['page']} (similarity: {s['score']:.3f})"
                                for s in sources_list
                            )
                        else:
                            sources_md = "No supporting document evidence found."
                        yield "", current_history + [[query_text, accumulated_answer]], sources_md

                    elif current_event == "token":
                        accumulated_answer += data.get("token", "")
                        yield "", current_history + [[query_text, accumulated_answer]], sources_md

                    elif current_event == "error":
                        err_text = data.get("error", "An error occurred.")
                        yield "", current_history + [[query_text, f"Error: {err_text}"]], err_text
                        return

                    elif current_event == "done":
                        break

            final_history = current_history + [[query_text, accumulated_answer or "No response generated."]]
            yield "", final_history, sources_md
    except httpx.HTTPStatusError as exc:
        err_msg = f"API Error (HTTP {exc.response.status_code})"
        yield "", current_history + [[query_text, err_msg]], err_msg
    except (httpx.HTTPError, ValueError) as exc:
        err_msg = f"Service unavailable: {exc}"
        yield "", current_history + [[query_text, err_msg]], err_msg


def clear_chat() -> tuple[str, list[list[str]], str]:
    """Clear chat conversation and sources display."""
    return "", [], ""


def delete_document(document_id: str | None, confirmed: bool) -> tuple[str, dict[str, object]]:
    if not document_id:
        status, update = refresh_documents()
        return f"Select a document first. {status}", update
    if not confirmed:
        status, update = refresh_documents()
        return f"Check the confirmation box before deleting. {status}", update
    try:
        response = httpx.delete(f"{API_URL}/documents/{document_id}", timeout=30)
        response.raise_for_status()
        status, update = refresh_documents()
        return f"Document deleted. {status}", update
    except httpx.HTTPStatusError as exc:
        status, update = refresh_documents()
        return f"Delete failed (HTTP {exc.response.status_code}). {status}", update
    except httpx.HTTPError as exc:
        status, update = refresh_documents()
        return f"Delete failed: {exc}. {status}", update


def delete_ui(document_id: str | None, confirmed: bool) -> tuple[str, dict[str, object], dict[str, object]]:
    status, doc_update = delete_document(document_id, confirmed)
    choices, _ = _document_choices()
    scope_update = gr.update(choices=_scope_choices(choices), value="")
    return status, doc_update, scope_update


CUSTOM_CSS = """
:root {
    --paper: #f7f3eb;
    --paper-deep: #eee8dc;
    --ink: #2f332f;
    --muted-ink: #6f766e;
    --line: #d8d0c2;
    --terracotta: #b85c43;
    --terracotta-dark: #924934;
    --sage: #788b72;
    --ink-soft: #596057;
}

:root,
:host {
    color-scheme: light !important;
}

body,
html,
gradio-app,
.gradio-container {
    background: var(--paper) !important;
    color: var(--ink) !important;
    font-family: Georgia, "Times New Roman", serif !important;
    --body-text-color: var(--ink) !important;
    --body-text-color-subdued: var(--muted-ink) !important;
    --block-label-text-color: var(--ink) !important;
    --input-color: var(--ink) !important;
    --input-placeholder-color: var(--muted-ink) !important;
    --block-background-fill: #fffdf8 !important;
    --block-border-color: var(--line) !important;
    --input-background-fill: #fffdf8 !important;
    --button-secondary-background-fill: var(--paper-deep) !important;
    --button-secondary-text-color: var(--ink) !important;
}

/* Gradio's component classes can retain dark-theme values even after a custom
   stylesheet is added.  Declare the actual surface and text colors locally for
   every interactive and labeled state instead of inheriting theme defaults. */
.gradio-container,
.gradio-container .main,
.gradio-container .contain,
.gradio-container .block,
.gradio-container .form,
.gradio-container .panel,
.gradio-container .wrap,
.gradio-container .wrap-inner,
.gradio-container .wrap-label,
.gradio-container .block-label,
.gradio-container .label-wrap,
.gradio-container details,
.gradio-container summary,
.gradio-container .accordion,
.gradio-container .accordion-button {
    background: #fffdf8 !important;
    color: #30352f !important;
    border-color: #d8d0c2 !important;
}

.gradio-container details,
.gradio-container summary,
.gradio-container .accordion,
.gradio-container .accordion-button {
    background: #f7f3eb !important;
}

.gradio-container details[open] {
    background: #fffdf8 !important;
}

.gradio-container .label-wrap,
.gradio-container .block-label,
.gradio-container .block-label span,
.gradio-container summary,
.gradio-container summary span,
.gradio-container .accordion *,
.gradio-container .wrap label,
.gradio-container .wrap label span,
.gradio-container .info,
.gradio-container .info span {
    color: #30352f !important;
    -webkit-text-fill-color: #30352f !important;
}

.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container [role="combobox"],
.gradio-container [role="radiogroup"],
.gradio-container [role="radio"] {
    background: #fffdf8 !important;
    color: #30352f !important;
    -webkit-text-fill-color: #30352f !important;
}

.gradio-container [role="radio"] span,
.gradio-container [role="radio"] p,
.gradio-container [role="radiogroup"] label,
.gradio-container [role="radiogroup"] label span {
    color: #30352f !important;
}

.gradio-container .file-wrap,
.gradio-container .file-preview,
.gradio-container .upload-container,
.gradio-container [data-testid="upload-dropzone"],
.gradio-container [data-testid="file"] {
    background: #fffdf8 !important;
    color: #30352f !important;
    border-color: #d8d0c2 !important;
}

.gradio-container .file-wrap *,
.gradio-container .file-preview *,
.gradio-container .upload-container *,
.gradio-container [data-testid="upload-dropzone"] *,
.gradio-container [data-testid="file"] * {
    color: #30352f !important;
    -webkit-text-fill-color: #30352f !important;
}

.gradio-container .dropdown-menu,
.gradio-container .dropdown-arrow,
.gradio-container [role="listbox"],
.gradio-container [role="option"] {
    background: #fffdf8 !important;
    color: #30352f !important;
}

.gradio-container [role="option"] * {
    color: #30352f !important;
}

body {
    margin: 0 !important;
}

.gradio-container {
    width: 100vw !important;
    max-width: none !important;
    box-sizing: border-box !important;
}

.gradio-container {
    min-height: 100vh !important;
    padding: 28px clamp(24px, 5vw, 78px) 48px !important;
    background-image: radial-gradient(rgba(120, 139, 114, 0.11) 0.7px, transparent 0.7px) !important;
    background-size: 15px 15px !important;
}

.gradio-container,
.gradio-container .prose,
.gradio-container label,
.gradio-container label span,
.gradio-container .wrap,
.gradio-container .wrap span,
.gradio-container .wrap p,
.gradio-container .wrap strong,
.gradio-container .block-label,
.gradio-container .markdown,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container p {
    color: var(--ink) !important;
}

.gradio-container .secondary,
.gradio-container .secondary span,
.gradio-container button:not(.primary-button),
.gradio-container button:not(.primary-button) span,
.gradio-container .options,
.gradio-container .option {
    color: var(--ink) !important;
}

.gradio-container .options,
.gradio-container .option {
    background: #fffdf8 !important;
}

button,
input,
textarea,
select,
.gradio-container .label,
.gradio-container .wrap,
.gradio-container .info,
.gradio-container .secondary {
    font-family: "Segoe UI", Arial, sans-serif !important;
}

.gradio-container button {
    border-radius: 7px !important;
    box-shadow: none !important;
    transition: background-color 0.18s ease, border-color 0.18s ease, transform 0.18s ease !important;
}

.gradio-container button:hover {
    transform: translateY(-1px);
}

.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container .wrap,
.gradio-container .block {
    background: #fffdf8 !important;
    color: var(--ink) !important;
    border-color: var(--line) !important;
    border-radius: 7px !important;
    box-shadow: none !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
    color: var(--muted-ink) !important;
    opacity: 1 !important;
}

.gradio-container input[type="text"],
.gradio-container input[type="number"],
.gradio-container textarea {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
}

.gradio-container .chatbot,
.gradio-container .chatbot *,
.gradio-container .message,
.gradio-container .message * {
    color: var(--ink) !important;
}

.gradio-container .chatbot .message.user {
    background: #e7eee2 !important;
}

.gradio-container .chatbot .message.bot {
    background: #fffdf8 !important;
}

.gradio-container .block,
.gradio-container .form,
.gradio-container .panel,
.gradio-container .gap {
    background: transparent !important;
    color: var(--ink) !important;
}

.gradio-container .block:not(.chatbot),
.gradio-container .form {
    border-color: var(--line) !important;
}

.gradio-container .secondary {
    background: var(--paper-deep) !important;
    color: var(--ink) !important;
    border-color: var(--line) !important;
}

.gradio-container input:focus,
.gradio-container textarea:focus {
    border-color: var(--terracotta) !important;
    box-shadow: 0 0 0 2px rgba(184, 92, 67, 0.12) !important;
}

/* A brief, understated welcome rather than a product splash screen. */
.splash-overlay {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    background: var(--paper);
    z-index: 999999;
    display: flex;
    justify-content: center;
    align-items: center;
    animation: splashFade 1.4s ease-out forwards;
    pointer-events: none;
    font-family: Georgia, "Times New Roman", serif;
}

@keyframes splashFade {
    0% { opacity: 1; visibility: visible; }
    72% { opacity: 1; visibility: visible; }
    100% { opacity: 0; visibility: hidden; display: none; }
}

.splash-content {
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    animation: splashContentRise 0.8s ease-out forwards;
}

@keyframes splashContentRise {
    0% { transform: translateY(10px); opacity: 0; }
    100% { transform: translateY(0); opacity: 1; }
}

.splash-title {
    font-size: 38px;
    font-weight: 400;
    letter-spacing: -1px;
    color: var(--ink);
    margin: 0 0 8px;
}

.splash-title span {
    color: var(--terracotta);
}

.splash-subtitle {
    font-size: 14px;
    color: var(--muted-ink);
    margin: 0;
}

.splash-status-bar {
    width: 46px;
    height: 1px;
    background: var(--terracotta);
    margin-top: 22px;
}

.hero-banner {
    background: rgba(255, 253, 248, 0.72);
    border: 1px solid var(--line);
    border-radius: 9px;
    padding: 24px 28px;
    margin-bottom: 16px;
    box-shadow: 0 8px 24px rgba(79, 63, 45, 0.06);
    position: relative;
    overflow: hidden;
}

.hero-banner::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    width: 7px;
    height: 100%;
    background: var(--terracotta);
}

.hero-banner::after {
    content: "FIELD NOTES";
    position: absolute;
    right: 24px;
    bottom: 12px;
    color: var(--sage);
    font: 10px/1 "Segoe UI", Arial, sans-serif;
    letter-spacing: 2px;
    opacity: 0.7;
    transform: rotate(-4deg);
}

.hero-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    margin-bottom: 12px;
}

.hero-title {
    font-size: 29px;
    font-weight: 400;
    letter-spacing: -0.8px;
    margin: 0;
    color: var(--ink);
    display: flex;
    align-items: center;
    gap: 10px;
}

.hero-title .highlight {
    color: var(--terracotta);
}

.hero-version-tag {
    font-size: 11px;
    font-weight: 400;
    letter-spacing: 0.4px;
    padding: 3px 8px;
    border-radius: 4px;
    background: var(--paper-deep);
    color: var(--muted-ink);
    border: 1px solid var(--line);
}

.hero-desc {
    font-size: 14px;
    color: var(--muted-ink);
    margin: 5px 0 0;
}

.system-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 5px;
    background: #edf2e9;
    border: 1px solid #cbd8c5;
    color: #52674d;
    font-size: 12px;
    font-weight: 500;
}

.live-pulse {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--sage);
}

.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.tech-chip {
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    font-size: 12px;
    font-weight: 400;
    border-radius: 4px;
    background: var(--paper-deep);
    color: var(--muted-ink);
    border: 1px solid var(--line);
}

.section-heading {
    color: var(--ink);
    font-size: 18px;
    font-weight: 400;
    margin: 4px 0 12px;
}

.primary-button {
    background: var(--terracotta) !important;
    border-color: var(--terracotta) !important;
    color: white !important;
}

.primary-button:hover {
    background: var(--terracotta-dark) !important;
}

.workspace {
    align-items: stretch !important;
    gap: 24px !important;
    width: 100% !important;
    margin: 0 !important;
}

.shelf-panel,
.conversation-panel {
    background: rgba(255, 253, 248, 0.72) !important;
    border: 1px solid var(--line) !important;
    border-radius: 9px !important;
    box-shadow: 0 8px 24px rgba(79, 63, 45, 0.05) !important;
    padding: 22px !important;
    box-sizing: border-box !important;
    position: relative;
}

.gradio-container .shelf-panel,
.gradio-container .conversation-panel {
    background: rgba(255, 253, 248, 0.88) !important;
}

.gradio-container .shelf-panel {
    border-top: 4px solid var(--terracotta) !important;
}

.gradio-container .conversation-panel {
    border-top: 4px solid var(--sage) !important;
}

.power-console {
    position: relative;
    overflow: hidden;
    padding: 18px 20px 16px;
    margin: 0 0 18px;
    border: 1px solid #bfc8b6;
    border-radius: 18px 18px 18px 4px;
    background:
        linear-gradient(135deg, rgba(255, 255, 255, 0.92), rgba(232, 240, 227, 0.82)),
        repeating-linear-gradient(135deg, transparent 0 14px, rgba(120, 139, 114, 0.08) 14px 15px);
    box-shadow: 8px 8px 0 #dde5d7, 0 12px 28px rgba(79, 63, 45, 0.08);
    font-family: "Segoe UI", Arial, sans-serif;
}

.power-console::after {
    content: "✦";
    position: absolute;
    right: 18px;
    top: 14px;
    color: #d9a7b3;
    font-size: 26px;
    opacity: 0.75;
    transform: rotate(10deg);
}

.power-console-title {
    display: flex;
    align-items: end;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 14px;
    padding-right: 24px;
}

.power-console-title h3 {
    margin: 3px 0 0;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 21px;
    letter-spacing: -0.4px;
    color: #30352f !important;
}

.console-kicker {
    color: #788b72;
    font-size: 10px;
    letter-spacing: 2.2px;
    font-weight: 800;
}

.console-status {
    flex: 0 0 auto;
    padding: 5px 9px;
    border: 1px solid #d2d9cc;
    border-radius: 999px;
    background: #fffdf8;
    color: #596057;
    font-size: 11px;
    white-space: nowrap;
}

.power-gauges {
    display: grid;
    grid-template-columns: repeat(4, minmax(120px, 1fr));
    gap: 12px;
}

.spirit-gauge {
    min-width: 0;
    padding: 10px 10px 12px;
    border-left: 3px solid #b85c43;
    border-radius: 6px 12px 12px 6px;
    background: rgba(255, 253, 248, 0.86);
}

.gauge-heading {
    display: grid;
    grid-template-columns: 24px minmax(0, 1fr) auto;
    align-items: center;
    gap: 6px;
    margin-bottom: 9px;
    color: #30352f;
}

.gauge-mark {
    display: grid;
    place-items: center;
    width: 24px;
    height: 24px;
    border-radius: 50% 50% 46% 54%;
    background: #30352f;
    color: #fffdf8;
    font-size: 8px;
    font-weight: 800;
    transform: rotate(-5deg);
}

.gauge-heading strong {
    font-size: 11px;
    letter-spacing: 1.2px;
}

.gauge-heading b {
    color: #924934;
    font-size: 11px;
    white-space: nowrap;
}

.gauge-track {
    height: 8px;
    overflow: hidden;
    border: 1px solid #d5d7c9;
    border-radius: 999px;
    background:
        repeating-linear-gradient(90deg, #edf0e7 0 7px, #dfe5d7 7px 8px);
}

.gauge-fill {
    display: block;
    height: 100%;
    min-width: 2px;
    border-radius: 999px;
    background: linear-gradient(90deg, #788b72 0%, #aebd96 52%, #b85c43 100%);
    box-shadow: 0 0 8px rgba(184, 92, 67, 0.28);
    transition: width 0.45s ease;
}

@media (max-width: 850px) {
    .power-gauges {
        grid-template-columns: repeat(2, minmax(120px, 1fr));
    }

    .power-console-title {
        align-items: start;
    }
}

.shelf-panel {
    min-width: 280px !important;
}

.conversation-panel {
    min-width: 0 !important;
}

.workspace > .shelf-panel,
.workspace > .conversation-panel {
    align-self: stretch !important;
}

.workspace .row {
    width: 100% !important;
}

.shelf-panel > .block,
.conversation-panel > .block {
    width: 100% !important;
}

.workspace .section-heading {
    border-bottom: 1px solid var(--line);
    padding-bottom: 12px;
    margin-bottom: 20px;
}

.conversation-panel .chatbot {
    min-height: 52vh !important;
}

.conversation-panel .chatbot .message {
    font-family: Georgia, "Times New Roman", serif !important;
    font-size: 16px !important;
    line-height: 1.65 !important;
}

.conversation-panel .chat-actions {
    align-items: end !important;
    margin-top: 12px;
}

.conversation-panel .chat-actions textarea {
    min-height: 54px !important;
}

.quiet-note textarea,
.quiet-note input {
    color: var(--muted-ink) !important;
    background: rgba(247, 243, 235, 0.55) !important;
}

@media (max-width: 850px) {
    .gradio-container {
        padding: 18px 14px 32px !important;
    }

    .workspace {
        flex-direction: column !important;
    }

    .shelf-panel {
        min-width: 0 !important;
    }
}
"""

WELCOME_HTML = """
<div id="welcome-splash" class="splash-overlay">
    <div class="splash-content">
        <h1 class="splash-title">Local<span>RAG</span></h1>
        <p class="splash-subtitle">A quiet place for your documents.</p>
        <div class="splash-status-bar"></div>
    </div>
</div>

<div class="hero-banner">
    <div class="hero-header">
        <div class="hero-title-group">
            <h1 class="hero-title">Local<span class="highlight">RAG</span></h1>
            <p class="hero-desc">Keep your PDFs close. Ask a question, and we will help you find the passage that answers it.</p>
        </div>
        <div class="hero-indicators">
            <div class="system-status-pill">
                <span class="live-pulse"></span>
                <span>Ready on this computer</span>
            </div>
        </div>
    </div>
    <div class="hero-tags">
        <span class="tech-chip">Private by default</span>
        <span class="tech-chip">Answers linked to pages</span>
        <span class="tech-chip">Works with your local files</span>
    </div>
</div>
"""


with gr.Blocks(
    title="LocalRAG",
    css=CUSTOM_CSS,
    theme=gr.themes.Soft(primary_hue="orange", neutral_hue="stone"),
    fill_width=True,
) as demo:
    gr.HTML(WELCOME_HTML)

    resource_visual = gr.HTML(value=format_resource_visualization())

    with gr.Row(elem_classes="workspace"):
        with gr.Column(scale=3, elem_classes="shelf-panel"):
            gr.Markdown("### Your reading shelf", elem_classes="section-heading")
            gr.Markdown("Add a PDF, then choose where you would like me to look.", elem_classes="quiet-note")
            upload = gr.File(label="Add a PDF", file_types=[".pdf"], type="filepath")
            upload_status = gr.Textbox(label="Upload note", interactive=False, elem_classes="quiet-note")
            initial_docs = list_documents()
            document_list = gr.Dropdown(label="Documents on the shelf", choices=initial_docs, type="value", value=None)

            refresh = gr.Button("Look for changes")
            refresh_status = gr.Textbox(label="Shelf note", interactive=False, elem_classes="quiet-note")

            confirm_delete = gr.Checkbox(label="I really want to remove this document")
            delete_status = gr.Textbox(label="Removal note", interactive=False, elem_classes="quiet-note")
            delete = gr.Button("Remove selected document")

        with gr.Column(scale=7, elem_classes="conversation-panel"):
            gr.Markdown("### Ask about your reading", elem_classes="section-heading")
            with gr.Row():
                mode_selector = gr.Radio(
                    label="How should I help?",
                    choices=[
                        ("Answer directly", "Mode 1: Direct RAG"),
                        ("Take a closer look", "Mode 2: Agent Assistant"),
                    ],
                    value="Mode 1: Direct RAG",
                    scale=2,
                )
                model_selector = gr.Dropdown(
                    label="Writing style",
                    choices=AVAILABLE_MODELS,
                    value=DEFAULT_CHAT_MODEL,
                    interactive=True,
                    scale=1,
                )
                search_scope = gr.Dropdown(
                    label="Look through",
                    choices=_scope_choices(initial_docs),
                    value="",
                    type="value",
                    scale=2,
                )

            with gr.Accordion("More careful search settings", open=False):
                with gr.Row():
                    agent_strategy = gr.Dropdown(
                        label="Search approach",
                        choices=["hybrid_rerank", "bm25_rerank", "hybrid", "bm25", "dense"],
                        value="hybrid_rerank",
                        scale=2,
                    )
                    max_tool_calls = gr.Slider(
                        label="How many checks to make",
                        minimum=1,
                        maximum=5,
                        value=5,
                        step=1,
                        scale=1,
                    )

            chatbot = gr.Chatbot(label="Our conversation", type="tuples", height=500, elem_classes="chatbot")
            with gr.Row(elem_classes="chat-actions"):
                question = gr.Textbox(label="Your question", placeholder="What would you like to find?", scale=5)
                ask_btn = gr.Button("Send", variant="primary", elem_classes="primary-button", scale=1)

            clear_btn = gr.Button("Start over", scale=1)
            sources = gr.Markdown(label="Notes from the documents", elem_classes="quiet-note")

            # Document management UI interactions
            upload.change(upload_ui, inputs=upload, outputs=[upload_status, document_list, search_scope])
            refresh.click(refresh_ui, outputs=[refresh_status, document_list, search_scope])
            delete.click(delete_ui, inputs=[document_list, confirm_delete], outputs=[delete_status, document_list, search_scope])

            # Streaming chat interaction with Mode 1 / Mode 2 routing
            chat_inputs = [question, chatbot, model_selector, search_scope, mode_selector, agent_strategy, max_tool_calls]
            ask_btn.click(chat_stream, inputs=chat_inputs, outputs=[question, chatbot, sources])
            question.submit(chat_stream, inputs=chat_inputs, outputs=[question, chatbot, sources])
            clear_btn.click(clear_chat, outputs=[question, chatbot, sources])

    # Live system resource monitoring updates
    monitor_timer = gr.Timer(value=2.0)
    monitor_timer.tick(
        fn=format_resource_visualization,
        inputs=[],
        outputs=resource_visual,
    )
    demo.load(
        fn=format_resource_visualization,
        inputs=[],
        outputs=resource_visual,
    )


if __name__ == "__main__":
    host = os.getenv("FRONTEND_HOST", "127.0.0.1")
    port = int(os.getenv("FRONTEND_PORT", "7860"))
    demo.launch(server_name=host, server_port=port)
