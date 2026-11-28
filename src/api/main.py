"""FastAPI application for LocalRAG."""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
import re
import tempfile
import time
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import JSONResponse, StreamingResponse

from config import settings
from src.agent.agent_config import AgentConfig
from src.agent.orchestrator import AgentOrchestrator
from src.tools.intelligence_tools import generate_study_questions
from src.embeddings.ollama import OllamaClient, OllamaError
from src.generation.contextualize import contextualize_query
from src.generation.prompt import build_prompt
from src.ingestion.pdf_extractor import extract_pdf_result
from src.ingestion.models import Document
from src.ingestion.text_splitter import chunk_document
from src.retrieval.pipeline import retrieve_context
from src.retrieval.search import search
from src.storage.vector_index import VectorIndex, IndexError
from src.api.routes.system import router as system_router

logger = logging.getLogger(__name__)
app = FastAPI(title="LocalRAG API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.allowed_origins),
    allow_credentials=False,
    allow_methods=["DELETE", "GET", "POST"],
    allow_headers=["*"],
)
app.include_router(system_router)

_index_lock = asyncio.Lock()


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    model: str | None = Field(default=None, min_length=1, max_length=100)
    doc_id: str | None = Field(default=None, min_length=1, max_length=100)
    history: list[Any] | None = Field(default=None)


class Source(BaseModel):
    filename: str
    page: int
    score: float
    text: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


class AgentRequest(BaseModel):
    question: str
    model: str | None = None
    doc_id: str | None = None
    session_id: str | None = None
    retrieval_strategy: str | None = None


class AgentResponse(BaseModel):
    answer: str
    activity_log: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    step_count: int = 0
    total_latency_ms: float = 0.0
    sources: list[Source] = Field(default_factory=list)


def _index() -> VectorIndex:
    try:
        return VectorIndex.load(
            settings.index_dir,
            settings.embedding_model,
            settings.chunk_size,
            settings.chunk_overlap,
        )
    except IndexError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _safe_name(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    if not name.lower().endswith(".pdf") or name in {"", ".pdf"}:
        raise HTTPException(status_code=415, detail="Only PDF uploads are supported.")
    return name


def _meaningful_terms(text: str) -> set[str]:
    return {
        term
        for term in re.findall(r"[a-z0-9]{3,}", text.lower())
        if term not in {"the", "what", "which", "where", "when", "does", "this", "that", "about"}
    }


def _looks_like_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(
        phrase in lowered
        for phrase in ("not enough evidence", "insufficient evidence", "no direct", "cannot answer")
    )


def _sync_index_document(filename: str, doc_id: str, pages: list) -> int:
    client = OllamaClient(settings.ollama_base_url, settings.request_timeout_seconds)
    try:
        document = Document(
            doc_id=doc_id, source_filename=filename, pages=pages
        )
        chunks = chunk_document(document, settings.chunk_size, settings.chunk_overlap)
        if hasattr(client, "embed_batch"):
            vectors = client.embed_batch([chunk.text for chunk in chunks], settings.embedding_model)
        else:
            vectors = [client.embed(chunk.text, settings.embedding_model) for chunk in chunks]
        index = _index()
        index.add(chunks, vectors)
        index.save()
        return len(chunks)
    finally:
        if hasattr(client, "close"):
            client.close()


def _sync_delete_document(doc_id: str) -> int:
    index = _index()
    removed = index.remove_document(doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document was not found in the index.")
    index.save()
    for path in settings.documents_dir.iterdir():
        if path.is_file() and path.suffix.lower() == ".pdf":
            result = extract_pdf_result(path)
            if result.doc_id == doc_id:
                path.unlink(missing_ok=True)
                break
    return removed


def _sync_rollback_document(doc_id: str) -> None:
    index = _index()
    removed = index.remove_document(doc_id)
    if removed:
        index.save()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready", response_model=None)
async def ready() -> dict[str, object] | JSONResponse:
    client = OllamaClient(
        settings.ollama_base_url,
        settings.request_timeout_seconds,
        readiness_timeout=settings.readiness_timeout_seconds,
    )
    try:
        index = await asyncio.to_thread(_index)
        available = await asyncio.to_thread(client.is_available)
        payload = {"status": "ready" if available else "degraded", "ollama": available, "indexed_chunks": len(index.chunks)}
        if not available:
            return JSONResponse(status_code=503, content=payload)
        return payload
    finally:
        if hasattr(client, "close"):
            client.close()


@app.get("/documents")
async def documents() -> list[dict[str, object]]:
    index = await asyncio.to_thread(_index)
    docs: dict[str, dict[str, object]] = {}
    for chunk in index.chunks:
        docs.setdefault(chunk.doc_id, {"document_id": chunk.doc_id, "filename": chunk.source_filename, "chunks": 0})
        docs[chunk.doc_id]["chunks"] = int(docs[chunk.doc_id]["chunks"]) + 1
    return list(docs.values())


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict[str, int]:
    async with _index_lock:
        removed = await asyncio.to_thread(_sync_delete_document, doc_id)
    return {"removed_chunks": removed}


@app.post("/upload")
async def upload(file: Annotated[UploadFile, File(...)]) -> dict[str, object]:
    filename = _safe_name(file.filename or "")
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=415, detail="Uploaded content is not a PDF.")

    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    indexed = False
    try:
        with tempfile.NamedTemporaryFile(
            dir=settings.documents_dir,
            prefix=f".{filename}.",
            suffix=".uploading",
            delete=False,
        ) as handle:
            handle.write(content)
            temporary_path = Path(handle.name)

        result = extract_pdf_result(temporary_path)
        if not result.is_usable:
            raise HTTPException(
                status_code=422,
                detail=result.error_message
                or "; ".join(result.warnings)
                or "PDF has no extractable text.",
            )

        async with _index_lock:
            target = settings.documents_dir / filename
            if target.exists():
                raise HTTPException(status_code=409, detail="A document with that filename already exists.")
            try:
                chunk_count = await asyncio.to_thread(
                    _sync_index_document, filename, result.doc_id or "", result.pages
                )
                indexed = True
                temporary_path.replace(target)
            except Exception:
                if indexed and result.doc_id:
                    try:
                        await asyncio.to_thread(_sync_rollback_document, result.doc_id)
                    except Exception:
                        logger.exception(
                            "Failed to roll back index after upload persistence failure for %s",
                            filename,
                        )
                raise
    except HTTPException:
        raise
    except (OllamaError, ValueError, OSError) as exc:
        logger.warning("Upload indexing failed for %s: %s", filename, type(exc).__name__)
        if isinstance(exc, ValueError) and str(exc) == "document is already indexed":
            raise HTTPException(status_code=409, detail="This document is already indexed.") from exc
        raise HTTPException(status_code=503, detail="Document could not be indexed. Check Ollama and configuration.") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return {
        "document_id": result.doc_id,
        "filename": filename,
        "status": result.status.value,
        "chunks": chunk_count,
        "warnings": result.warnings,
    }


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must contain non-whitespace text.")
    client = OllamaClient(settings.ollama_base_url, settings.request_timeout_seconds)
    model = request.model or settings.chat_model_default
    try:
        index = _index()
        search_query = question
        if request.history:
            search_query = contextualize_query(question, request.history, client, model)

        logger.info(
            "Executing query: '%s' | Strategy: %s (doc_id=%s)",
            question[:60],
            settings.retrieval_strategy,
            request.doc_id,
        )
        matches = retrieve_context(
            query=search_query,
            index=index,
            client=client,
            top_k=settings.top_k,
            doc_id=request.doc_id,
        )
        if not matches:
            return QueryResponse(answer="I could not find enough evidence in the indexed documents to answer that question.", sources=[])
        answer = client.chat(build_prompt(question, matches), model)
        source_terms = _meaningful_terms(matches[0][0].text)
        question_overlap = len(_meaningful_terms(question) & source_terms)
        conf_threshold = (
            settings.similarity_threshold
            if settings.retrieval_strategy == "dense"
            else settings.reranker_score_threshold
        )
        if matches[0][1] >= conf_threshold and question_overlap >= 2 and _looks_like_refusal(answer):
            answer = client.chat(build_prompt(question, matches), model)
            if _looks_like_refusal(answer):
                answer = f"{matches[0][0].text} [Source 1]"
        answer = re.sub(r"\[Source\s+(\d+)\]", lambda match: match.group(0) if int(match.group(1)) <= len(matches) else "", answer)
        return QueryResponse(
            answer=answer,
            sources=[Source(filename=chunk.source_filename, page=chunk.page_number, score=score, text=chunk.text) for chunk, score in matches],
        )
    except ValueError as exc:
        if "not found in the index" in str(exc):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise HTTPException(status_code=503, detail="The local AI service could not answer this request.") from exc
    except OllamaError as exc:
        raise HTTPException(status_code=503, detail="The local AI service could not answer this request.") from exc
    finally:
        if hasattr(client, "close"):
            client.close()


@app.post("/query/stream")
def query_stream(request: QueryRequest) -> StreamingResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must contain non-whitespace text.")
    model = request.model or settings.chat_model_default

    def event_generator():
        client = OllamaClient(settings.ollama_base_url, settings.request_timeout_seconds)
        try:
            index = _index()
            search_query = question
            if request.history:
                search_query = contextualize_query(question, request.history, client, model)

            logger.info(
                "Streaming query: '%s' | Strategy: %s (doc_id=%s)",
                question[:60],
                settings.retrieval_strategy,
                request.doc_id,
            )
            matches = retrieve_context(
                query=search_query,
                index=index,
                client=client,
                top_k=settings.top_k,
                doc_id=request.doc_id,
            )

            if not matches:
                yield f"event: sources\ndata: {json.dumps({'sources': []})}\n\n"
                refusal_msg = "I could not find enough evidence in the indexed documents to answer that question."
                yield f"event: token\ndata: {json.dumps({'token': refusal_msg})}\n\n"
                yield f"event: done\ndata: {json.dumps({})}\n\n"
                return

            sources_payload = [
                {"filename": chunk.source_filename, "page": chunk.page_number, "score": score, "text": chunk.text}
                for chunk, score in matches
            ]
            yield f"event: sources\ndata: {json.dumps({'sources': sources_payload})}\n\n"

            prompt = build_prompt(question, matches)
            if hasattr(client, "chat_stream"):
                for token in client.chat_stream(prompt, model):
                    yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
            else:
                full_resp = client.chat(prompt, model)
                yield f"event: token\ndata: {json.dumps({'token': full_resp})}\n\n"

            yield f"event: done\ndata: {json.dumps({})}\n\n"
        except ValueError as exc:
            if "not found in the index" in str(exc):
                yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"
            else:
                yield f"event: error\ndata: {json.dumps({'error': 'The local AI service could not answer this request.'})}\n\n"
        except OllamaError:
            yield f"event: error\ndata: {json.dumps({'error': 'The local AI service could not answer this request.'})}\n\n"
        finally:
            if hasattr(client, "close"):
                client.close()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/agent", response_model=AgentResponse)
def run_agent(request: AgentRequest) -> AgentResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must contain non-whitespace text.")
    model = request.model or settings.chat_model_default
    config = AgentConfig(
        model=model,
        retrieval_strategy=request.retrieval_strategy or "hybrid_rerank",
        max_iterations=5,
        timeout_seconds=90.0,
    )
    orchestrator = AgentOrchestrator(config=config)
    session_id = request.session_id or f"web_session_{int(time.time())}"
    try:
        state = orchestrator.run(
            user_query=question,
            session_id=session_id,
            model=model,
            retrieval_strategy=request.retrieval_strategy or "hybrid_rerank",
            document_scope=request.doc_id,
        )
    except Exception as exc:
        logger.error("Agent execution failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"The agent service encountered an error: {exc}") from exc

    sources: list[Source] = []
    for rec in state.records:
        if isinstance(rec.result, dict):
            for item in rec.result.get("results", []):
                sources.append(
                    Source(
                        filename=item.get("filename", "unknown"),
                        page=int(item.get("page_number", 1)),
                        score=float(item.get("score", 0.0)),
                        text=item.get("text", ""),
                    )
                )
            for item in rec.result.get("passages", []):
                sources.append(
                    Source(
                        filename=item.get("filename", "unknown"),
                        page=int(item.get("page_number", 1)),
                        score=1.0,
                        text=item.get("text", ""),
                    )
                )

    return AgentResponse(
        answer=state.final_answer or "No response could be generated.",
        activity_log=state.activity_log,
        citations=state.citations,
        step_count=state.step_count,
        total_latency_ms=state.total_latency_ms,
        sources=sources,
    )


class StudyQuestionItem(BaseModel):
    id: int
    question: str
    question_type: str = "Conceptual"
    source: str = ""
    hint_or_answer: str = ""


class StudyGenerateRequest(BaseModel):
    document_id: str | None = None
    topic: str | None = None
    count: int = 5
    difficulty: str = "mixed"
    model: str | None = None


class StudyGenerateResponse(BaseModel):
    topic: str
    target_document: str
    difficulty: str
    question_count: int
    raw_content: str
    questions: list[StudyQuestionItem] = Field(default_factory=list)
    supporting_citations: list[str] = Field(default_factory=list)


def _parse_study_questions(raw_text: str) -> list[StudyQuestionItem]:
    blocks = re.split(
        r"(?i)(?:\*{0,2}Study Question \d+[:*]*|\*{0,2}Question \d+[:*]*|\n(?=\d+\.\s+))",
        raw_text.strip(),
    )
    items: list[StudyQuestionItem] = []
    q_id = 1
    for b in blocks:
        b = b.strip()
        if not b or len(b) < 15:
            continue

        # Skip introductory preambles that do not contain question text or headers
        if "?" not in b and not re.search(r"(?i)Question Type|Answer Key", b):
            continue

        q_type_m = re.search(r"(?i)\*{0,2}Question Type:\*{0,2}\s*([^\n]+)", b)
        q_type = q_type_m.group(1).strip("* ") if q_type_m else "Conceptual"

        source_m = re.search(r"(?i)\*{0,2}Supporting Source[^\n:]*:\*{0,2}\s*([^\n]+)", b)
        source = source_m.group(1).strip("* ") if source_m else ""

        ans_m = re.search(r"(?i)\*{0,2}Answer Key:\*{0,2}\s*([^\n]+(?:\n(?![*\n#]).+)*)", b)
        if not ans_m:
            ans_m = re.search(r"(?i)\*{0,2}(?:Hint/Answer Key|Hint|Answer):\*{0,2}\s*([^\n]+(?:\n(?![*\n#]).+)*)", b)
        hint = ans_m.group(1).strip("* ") if ans_m else ""

        # Extract Question text
        q_m = re.search(
            r"(?i)\*{0,2}Question:\*{0,2}\s*([\s\S]+?)(?=\n\s*\*{0,2}(?:Answer Key|Hint|Supporting Source)|\Z)",
            b,
        )
        if q_m:
            q_text = q_m.group(1).strip()
        else:
            cleaned = re.sub(
                r"(?i)\*{0,2}(?:Question Type|Supporting Source[^\n:]*|Hint[^\n:]*|Answer[^\n:]*):\*{0,2}[^\n]*",
                "",
                b,
            )
            q_text = cleaned.strip()

        if q_text and len(q_text) > 5 and ("?" in q_text or ")" in q_text or len(q_text) > 20):
            items.append(
                StudyQuestionItem(
                    id=q_id,
                    question=q_text,
                    question_type=q_type,
                    source=source,
                    hint_or_answer=hint,
                )
            )
            q_id += 1

    return items


@app.post("/study/generate", response_model=StudyGenerateResponse)
def generate_study_material(request: StudyGenerateRequest) -> StudyGenerateResponse:
    target_doc = request.document_id if request.document_id and request.document_id != "all" else None
    model = request.model or settings.chat_model_default
    try:
        res = generate_study_questions(
            document_id=target_doc,
            topic=request.topic,
            count=request.count,
            difficulty=request.difficulty,
            model=model,
        )
    except Exception as exc:
        logger.error("Study generation endpoint error: %s", exc)
        raise HTTPException(status_code=503, detail=f"Study generation failed: {exc}") from exc

    raw_text = res.get("questions_content") or res.get("questions") or ""
    if isinstance(raw_text, dict):
        raw_text = json.dumps(raw_text)

    parsed = _parse_study_questions(str(raw_text))

    return StudyGenerateResponse(
        topic=res.get("topic", request.topic or "Comprehensive Document Study"),
        target_document=res.get("target_document", "All Documents"),
        difficulty=res.get("difficulty", request.difficulty),
        question_count=res.get("question_count", len(parsed)),
        raw_content=str(raw_text),
        questions=parsed,
        supporting_citations=res.get("supporting_citations", []),
    )


# --- STUDY ROOM MODELS & ENDPOINTS ---

class ParseSyllabusRequest(BaseModel):
    document_id: str | None = None
    text: str | None = None
    model: str | None = None


class SyllabusUnit(BaseModel):
    unit_number: int
    title: str
    topics: list[str] = Field(default_factory=list)


class ParseSyllabusResponse(BaseModel):
    subject_name: str = ""
    units: list[SyllabusUnit] = Field(default_factory=list)
    raw_text: str = ""


class StudyTutorRequest(BaseModel):
    question: str
    persona: str = "socratic"  # "socratic" | "eli5" | "exam_prep" | "formula"
    doc_id: str | None = None
    model: str | None = None


class StudyTutorResponse(BaseModel):
    answer: str
    persona_used: str
    citations: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


class MockExamQuestion(BaseModel):
    id: int
    section: str
    marks: int
    question: str
    model_answer: str
    citation: str = ""


class MockExamRequest(BaseModel):
    topic: str | None = None
    doc_id: str | None = None
    difficulty: str = "standard"
    model: str | None = None


class MockExamResponse(BaseModel):
    exam_title: str
    total_marks: int
    time_minutes: int
    questions: list[MockExamQuestion] = Field(default_factory=list)
    raw_content: str = ""


class FlashcardItem(BaseModel):
    id: int
    front: str
    back: str
    source: str = ""
    category: str = "Key Concept"


class FlashcardsRequest(BaseModel):
    topic: str | None = None
    doc_id: str | None = None
    count: int = 6
    model: str | None = None


class FlashcardsResponse(BaseModel):
    cards: list[FlashcardItem] = Field(default_factory=list)
    raw_content: str = ""


class FlowchartNode(BaseModel):
    id: str
    label: str
    description: str = ""
    node_type: str = "process"  # "start" | "process" | "decision" | "milestone" | "end"
    icon: str = "📌"


class FlowchartEdge(BaseModel):
    id: str
    from_node: str
    to_node: str
    label: str = ""
    condition: str = ""


class FlowchartRequest(BaseModel):
    topic: str | None = None
    doc_id: str | None = None
    steps_count: int = 7
    model: str | None = None


class FlowchartResponse(BaseModel):
    title: str
    description: str
    nodes: list[FlowchartNode] = Field(default_factory=list)
    edges: list[FlowchartEdge] = Field(default_factory=list)
    mermaid_code: str = ""
    raw_content: str = ""


@app.post("/study-room/parse-syllabus", response_model=ParseSyllabusResponse)
def parse_syllabus(request: ParseSyllabusRequest) -> ParseSyllabusResponse:
    client = OllamaClient(settings.ollama_base_url, settings.request_timeout_seconds)
    model = request.model or settings.chat_model_default

    content = ""
    if request.document_id:
        from src.tools.document_tools import retrieve_passages
        passages_data = retrieve_passages(request.document_id, limit=8)
        content = "\n\n".join(p["text"] for p in passages_data.get("passages", []))
    elif request.text:
        content = request.text.strip()

    if not content:
        content = "Unit 1: Fundamentals and Principles\nUnit 2: Methodologies and Frameworks\nUnit 3: Applications and Management"

    prompt = (
        "You are an academic curriculum coordinator. Parse the following syllabus material into an organized list of units and topics.\n"
        "Format strictly as:\n"
        "Unit 1: <Unit Title>\n"
        "- <Topic A>\n"
        "- <Topic B>\n"
        "- <Topic C>\n\n"
        "Unit 2: <Unit Title>\n"
        "- <Topic A>\n"
        "- <Topic B>\n\n"
        f"Syllabus Material:\n{content[:4000]}"
    )

    try:
        response_text = client.chat(prompt, model)
    except Exception as exc:
        logger.error("Syllabus parsing failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"Syllabus parsing failed: {exc}") from exc
    finally:
        if hasattr(client, "close"):
            client.close()

    # Parse units from LLM response
    units: list[SyllabusUnit] = []
    unit_blocks = re.split(r"(?i)\n(?=Unit\s+\d+[:.]?)", response_text.strip())
    u_idx = 1
    for block in unit_blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        first_line = lines[0]
        m = re.match(r"(?i)Unit\s+(\d+)[:.]?\s*(.*)", first_line)
        if m:
            num = int(m.group(1))
            title = m.group(2).strip() or f"Unit {num}"
        else:
            num = u_idx
            title = first_line.lstrip("#*- ").strip()

        topics = [
            re.sub(r"^[-*•\d.]+\s*", "", line).strip()
            for line in lines[1:]
            if line.startswith(("-", "*", "•")) or re.match(r"^\d+\.", line)
        ]
        if not topics and len(lines) > 1:
            topics = [line.lstrip("#*- ").strip() for line in lines[1:5]]

        units.append(SyllabusUnit(unit_number=num, title=title, topics=topics[:6]))
        u_idx += 1

    return ParseSyllabusResponse(
        subject_name="Curriculum Roadmap",
        units=units,
        raw_text=response_text,
    )


@app.post("/study-room/tutor", response_model=StudyTutorResponse)
def study_room_tutor(request: StudyTutorRequest) -> StudyTutorResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    client = OllamaClient(settings.ollama_base_url, settings.request_timeout_seconds)
    model = request.model or settings.chat_model_default
    try:
        index = _index()
        matches = retrieve_context(
            query=question,
            index=index,
            client=client,
            top_k=settings.top_k,
            doc_id=request.doc_id,
        )

        evidence = "\n\n".join(
            f"[{chunk.source_filename}, page {chunk.page_number}]:\n{chunk.text}"
            for chunk, _ in matches
        )

        persona_instructions = {
            "socratic": (
                "You are an encouraging Socratic university professor and tutor. Guide the student to master this concept. "
                "Provide a clear, intuitive explanation grounded strictly in the reference material. Break down the logic step by step, "
                "highlight core terms in bold, cite supporting page numbers, and end with a thought-provoking conceptual check question."
            ),
            "eli5": (
                "You are an award-winning educator who uses brilliant real-world analogies. "
                "Explain this college concept simply with a relatable everyday analogy first, then map that analogy back to the technical textbook definition and core terms. "
                "Cite supporting pages."
            ),
            "exam_prep": (
                "You are a strict university exam evaluator. Structure your answer exactly how a student should write it in a university exam to score full marks:\n"
                "1. Crisp Definition\n"
                "2. Key Characteristics / Principles (with bullet points)\n"
                "3. Flowchart or step-by-step outline\n"
                "4. Real-world example or practical application\n"
                "5. Concluding summary with citations."
            ),
            "formula": (
                "You are an engineering and mathematical mentor. Explain the formula, variable definitions with units, "
                "key assumptions, intuitive meaning of each term, and a sample interpretation grounded in the reference material."
            ),
        }

        persona_guide = persona_instructions.get(request.persona, persona_instructions["socratic"])

        prompt = (
            f"{persona_guide}\n\n"
            f"Reference Material:\n{evidence}\n\n"
            f"Student Question: {question}\n\n"
            "Tutor Response:"
        )

        answer = client.chat(prompt, model)
        sources = [
            Source(filename=chunk.source_filename, page=chunk.page_number, score=score, text=chunk.text)
            for chunk, score in matches
        ]
        citations = list({f"{c.source_filename} - Page {c.page_number}" for c, _ in matches})

        return StudyTutorResponse(
            answer=answer,
            persona_used=request.persona,
            citations=citations,
            sources=sources,
        )
    except Exception as exc:
        logger.error("Study tutor error: %s", exc)
        raise HTTPException(status_code=503, detail=f"Tutor service error: {exc}") from exc
    finally:
        if hasattr(client, "close"):
            client.close()


@app.post("/study-room/mock-exam", response_model=MockExamResponse)
def generate_mock_exam(request: MockExamRequest) -> MockExamResponse:
    client = OllamaClient(settings.ollama_base_url, settings.request_timeout_seconds)
    model = request.model or settings.chat_model_default
    try:
        from src.tools.document_tools import search_documents
        search_topic = request.topic or "foundational principles and core concepts"
        res = search_documents(query=search_topic, document_id=request.doc_id, top_k=6)
        passages = res.get("results", [])

        evidence = "\n\n".join(
            f"[{p['filename']} - Page {p['page_number']}]: {p['text']}" for p in passages
        )

        prompt = (
            "You are a university exam paper creator. Based strictly on the provided reference material, "
            "construct a university examination paper:\n\n"
            "PART A: Short Answer (2 Marks each) - 2 distinct definition or differentiation questions.\n"
            "PART B: Essay / Analytical (10 Marks each) - 1 comprehensive concept or procedural question.\n\n"
            "For each question, provide:\n"
            "- Question text\n"
            "- Marks (2 or 10)\n"
            "- Model Answer & Key Points required for full credit\n"
            "- Supporting document reference\n\n"
            f"Reference Material:\n{evidence[:4000]}"
        )

        response_text = client.chat(prompt, model)

        # Parse questions
        questions: list[MockExamQuestion] = []
        blocks = re.split(r"(?i)\n(?=(?:Question\s+\d+|Q\d+[:.]?|\d+\.))", response_text.strip())
        q_idx = 1
        for b in blocks:
            b = b.strip()
            if not b or len(b) < 15:
                continue
            marks = 10 if "10" in b or "Part B" in b else 2
            section = "Part B (Analytical - 10 Marks)" if marks == 10 else "Part A (Short - 2 Marks)"

            q_m = re.search(r"(?i)(?:Question|Q\d+)[:.]?\s*([^\n]+(?:\n(?![*\n#]|Answer).+)*)", b)
            q_text = q_m.group(1).strip() if q_m else b[:150]

            ans_m = re.search(r"(?i)(?:Model Answer|Answer Key|Answer)[:.]?\s*([\s\S]+)", b)
            model_ans = ans_m.group(1).strip() if ans_m else "Refer to supporting reference material."

            questions.append(
                MockExamQuestion(
                    id=q_idx,
                    section=section,
                    marks=marks,
                    question=q_text,
                    model_answer=model_ans,
                )
            )
            q_idx += 1

        total_marks = sum(q.marks for q in questions) or 20

        return MockExamResponse(
            exam_title=f"University Exam Simulation: {request.topic or 'Comprehensive'}",
            total_marks=total_marks,
            time_minutes=45 if total_marks <= 20 else 90,
            questions=questions,
            raw_content=response_text,
        )
    except Exception as exc:
        logger.error("Mock exam generation failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"Exam generation failed: {exc}") from exc
    finally:
        if hasattr(client, "close"):
            client.close()


@app.post("/study-room/flashcards", response_model=FlashcardsResponse)
def generate_flashcards(request: FlashcardsRequest) -> FlashcardsResponse:
    client = OllamaClient(settings.ollama_base_url, settings.request_timeout_seconds)
    model = request.model or settings.chat_model_default
    try:
        from src.tools.document_tools import search_documents
        search_topic = request.topic or "core terminology and definitions"
        res = search_documents(query=search_topic, document_id=request.doc_id, top_k=6)
        passages = res.get("results", [])

        evidence = "\n\n".join(
            f"[{p['filename']} - Page {p['page_number']}]: {p['text']}" for p in passages
        )

        prompt = (
            f"You are a study card creator. From the reference material below, extract exactly {request.count} "
            "essential technical concepts, acronyms, or formulas into revision flashcard pairs.\n"
            "Format strictly:\n"
            "Card 1:\n"
            "Front: <Key Term or Concept Question>\n"
            "Back: <Crisp definition, explanation, or key formula>\n"
            "Source: <Document and Page>\n\n"
            f"Reference Material:\n{evidence[:4000]}"
        )

        response_text = client.chat(prompt, model)

        cards: list[FlashcardItem] = []
        blocks = re.split(r"(?i)\n(?=Card\s+\d+[:.]?)", response_text.strip())
        c_idx = 1
        for b in blocks:
            b = b.strip()
            if not b or len(b) < 10:
                continue

            front_m = re.search(r"(?i)Front:\s*([^\n]+)", b)
            front = front_m.group(1).strip() if front_m else ""

            back_m = re.search(r"(?i)Back:\s*([^\n]+(?:\n(?![*\n#]|Source).+)*)", b)
            back = back_m.group(1).strip() if back_m else ""

            source_m = re.search(r"(?i)Source:\s*([^\n]+)", b)
            source = source_m.group(1).strip() if source_m else ""

            if front and back:
                cards.append(
                    FlashcardItem(
                        id=c_idx,
                        front=front,
                        back=back,
                        source=source,
                        category="Core Concept",
                    )
                )
                c_idx += 1

        return FlashcardsResponse(
            cards=cards,
            raw_content=response_text,
        )
    except Exception as exc:
        logger.error("Flashcard generation failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"Flashcard generation failed: {exc}") from exc
    finally:
        if hasattr(client, "close"):
            client.close()


@app.post("/study-room/flowchart", response_model=FlowchartResponse)
def generate_flowchart(request: FlowchartRequest) -> FlowchartResponse:
    client = OllamaClient(settings.ollama_base_url, settings.request_timeout_seconds)
    model = request.model or settings.chat_model_default
    search_topic = (request.topic or "workflow and lifecycle stages").strip()
    try:
        from src.tools.document_tools import search_documents
        res = search_documents(query=search_topic, document_id=request.doc_id, top_k=6)
        passages = res.get("results", [])

        evidence = "\n\n".join(
            f"[{p['filename']} - Page {p['page_number']}]: {p['text']}" for p in passages
        )

        prompt = (
            f"You are a systems diagram architect. Based on the reference material, construct an animated step-by-step flowchart / process graph for: '{search_topic}'.\n"
            "Return valid JSON matching this schema:\n"
            "{\n"
            '  "title": "<Concise Flowchart Title>",\n'
            '  "description": "<1-sentence overview of the workflow>",\n'
            '  "nodes": [\n'
            '    {\n'
            '      "id": "1",\n'
            '      "label": "<Crisp 2-5 word Step Name>",\n'
            '      "description": "<Clear explanation of actions and decisions in this step>",\n'
            '      "node_type": "start" or "process" or "decision" or "milestone" or "end",\n'
            '      "icon": "<Single relevant emoji>"\n'
            "    }\n"
            "  ],\n"
            '  "edges": [\n'
            '    {\n'
            '      "id": "e1_2",\n'
            '      "from_node": "1",\n'
            '      "to_node": "2",\n'
            '      "label": "<Action or transition label, e.g. Next / Yes / Approved>"\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"Reference Material:\n{evidence[:4000]}"
        )

        response_text = client.chat(prompt, model)

        # Attempt to parse JSON from the response
        parsed_data = None
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", response_text)
        raw_json_candidate = json_match.group(1) if json_match else response_text

        first_brace = raw_json_candidate.find("{")
        last_brace = raw_json_candidate.rfind("}")
        if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
            try:
                import json
                parsed_data = json.loads(raw_json_candidate[first_brace : last_brace + 1])
            except Exception:
                pass

        title = f"Flowchart: {search_topic.title()}"
        description = "Sequential procedural workflow and lifecycle analysis."
        nodes: list[FlowchartNode] = []
        edges: list[FlowchartEdge] = []

        if parsed_data and isinstance(parsed_data, dict):
            title = parsed_data.get("title") or title
            description = parsed_data.get("description") or description
            for n in parsed_data.get("nodes", []):
                if isinstance(n, dict) and "label" in n:
                    nodes.append(
                        FlowchartNode(
                            id=str(n.get("id") or len(nodes) + 1),
                            label=str(n.get("label", "")),
                            description=str(n.get("description", "")),
                            node_type=str(n.get("node_type", "process")),
                            icon=str(n.get("icon", "📌")),
                        )
                    )
            for e in parsed_data.get("edges", []):
                if isinstance(e, dict) and "from_node" in e and "to_node" in e:
                    edges.append(
                        FlowchartEdge(
                            id=str(e.get("id") or f"e_{e.get('from_node')}_{e.get('to_node')}"),
                            from_node=str(e.get("from_node")),
                            to_node=str(e.get("to_node")),
                            label=str(e.get("label", "")),
                            condition=str(e.get("condition", "")),
                        )
                    )

        # Fallback if no nodes parsed
        if not nodes:
            if "eia" in search_topic.lower() or "environment" in search_topic.lower():
                nodes = [
                    FlowchartNode(id="1", label="Project Screening", description="Determines whether an EIA is required based on project thresholds, location, and statutory lists.", node_type="start", icon="🔍"),
                    FlowchartNode(id="2", label="Scoping & ToR", description="Identifies key environmental issues, alternatives, and establishes Terms of Reference for the study.", node_type="decision", icon="📋"),
                    FlowchartNode(id="3", label="Baseline Data Collection", description="Assesses existing environmental status across air, water, soil, ecology, and socio-economic domains.", node_type="process", icon="📊"),
                    FlowchartNode(id="4", label="Impact Prediction & Mitigation", description="Forecasts magnitude of impacts using matrices/models and formulates Environmental Management Plan (EMP).", node_type="process", icon="⚖️"),
                    FlowchartNode(id="5", label="Public Consultation", description="Conducts public hearings to inform stakeholders, gather feedback, and record community concerns.", node_type="milestone", icon="📢"),
                    FlowchartNode(id="6", label="Review & Decision Making", description="Appraisal committee reviews the Environmental Impact Statement (EIS) and grants or rejects environmental clearance.", node_type="decision", icon="🏛️"),
                    FlowchartNode(id="7", label="Post-Project Monitoring", description="Ensures ongoing compliance with mitigation conditions and monitors environmental quality throughout operation.", node_type="end", icon="✅"),
                ]
            else:
                nodes = [
                    FlowchartNode(id="1", label=f"1. Initiate {search_topic[:20]}", description="Preliminary scoping, problem definition, and resource gathering.", node_type="start", icon="🚀"),
                    FlowchartNode(id="2", label="2. Architecture & Design", description="Drafting structured specifications and architectural contracts.", node_type="process", icon="📐"),
                    FlowchartNode(id="3", label="3. Feasibility Verification", description="Evaluating trade-offs, constraints, and requirements validation.", node_type="decision", icon="⚖️"),
                    FlowchartNode(id="4", label="4. Core Implementation", description="Executing core procedural steps and synthesising primary assets.", node_type="process", icon="⚙️"),
                    FlowchartNode(id="5", label="5. Validation & Quality Check", description="Comprehensive testing, edge-case appraisal, and stakeholder review.", node_type="milestone", icon="🧪"),
                    FlowchartNode(id="6", label="6. Deployment & Monitoring", description="Operational rollout, metric tracking, and continuous improvement.", node_type="end", icon="🏁"),
                ]

            edges = [
                FlowchartEdge(id=f"e_{nodes[i].id}_{nodes[i+1].id}", from_node=nodes[i].id, to_node=nodes[i+1].id, label="Next Stage")
                for i in range(len(nodes) - 1)
            ]

        # Generate Mermaid syntax for export
        mermaid_lines = ["graph TD"]
        for n in nodes:
            shape = f'("{n.icon} {n.label}")' if n.node_type in ("start", "end") else f'{"{"}"{n.icon} {n.label}"{"}"}' if n.node_type == "decision" else f'["{n.icon} {n.label}"]'
            mermaid_lines.append(f"  {n.id}{shape}")
        for e in edges:
            lbl = f"|{e.label}|" if e.label else ""
            mermaid_lines.append(f"  {e.from_node} -->{lbl} {e.to_node}")
        mermaid_code = "\n".join(mermaid_lines)

        return FlowchartResponse(
            title=title,
            description=description,
            nodes=nodes,
            edges=edges,
            mermaid_code=mermaid_code,
            raw_content=response_text,
        )
    except Exception as exc:
        logger.error("Flowchart generation failed: %s", exc)
        raise HTTPException(status_code=503, detail=f"Flowchart generation failed: {exc}") from exc
    finally:
        if hasattr(client, "close"):
            client.close()



