"""FastAPI service: GET /health and POST /ask, following API_CONTRACT.md.

Run:   python -m app.main            (port from $PORT, default 8000)
or:    uvicorn app.main:app --port 8000
Docs:  http://localhost:8000/docs    (Swagger UI, try POST /ask there)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import config
from app.answer import PolicyQA
from app.ingest import load_chunks
from app.llm import ClaudeClient, LLMError
from app.retrieve import HuggingFaceEmbedder, HybridRetriever
from app.schemas import AskRequest, AskResponse, CitationOut, ErrorResponse, HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("policy_qa")


def build_pipeline() -> PolicyQA:
    """Load the documents, build both indexes and the Claude client (done once at startup)."""
    chunks = load_chunks(config.POLICY_DIR)
    log.info("Loaded %d chunks from %s", len(chunks), config.POLICY_DIR)
    retriever = HybridRetriever(
        chunks,
        HuggingFaceEmbedder(config.EMBEDDING_MODEL),
        cache_dir=config.CACHE_DIR,
        candidates_per_retriever=config.CANDIDATES_PER_RETRIEVER,
        top_k=config.TOP_K,
        rrf_k=config.RRF_K,
        dense_gate_threshold=config.DENSE_GATE_THRESHOLD,
    )
    if not os.getenv("ANTHROPIC_API_KEY"):
        log.warning("ANTHROPIC_API_KEY is not set. /ask will return 500 until you add it to .env.")
    model = ClaudeClient(config.ANTHROPIC_MODEL, config.LLM_TIMEOUT_SECONDS, effort=config.ANTHROPIC_EFFORT)
    log.info("Ready: LLM=%s, embeddings=%s", config.ANTHROPIC_MODEL, config.EMBEDDING_MODEL)
    return PolicyQA(retriever, model)


def create_app(qa: PolicyQA | None = None) -> FastAPI:
    """Build the app. Tests pass in their own PolicyQA with fake models."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.qa = qa or build_pipeline()
        yield

    app = FastAPI(
        title="Company Policy Q&A Assistant",
        description="Answers employee questions from Kestrel Nova's policy documents, with citations.",
        lifespan=lifespan,
    )

    # --- Errors always come back as {"error": "..."} -----------------------

    @app.exception_handler(RequestValidationError)
    async def bad_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Missing, empty or too-long question, or a body that is not JSON.
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        message = f"{where}: {first.get('msg', 'invalid request')}" if where else first.get("msg", "invalid request")
        return JSONResponse(status_code=422, content={"error": message})

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})

    @app.exception_handler(LLMError)
    async def llm_error(request: Request, exc: LLMError) -> JSONResponse:
        # Never answer 200 + answered:false when something broke; that would
        # look like a correct refusal.
        log.error("LLM failure: %s", exc)
        return JSONResponse(status_code=500, content={"error": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.exception("Unexpected error")
        return JSONResponse(status_code=500, content={"error": "internal error"})

    # --- Routes -------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.post(
        "/ask",
        response_model=AskResponse,
        responses={422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
    )
    def ask(body: AskRequest, request: Request) -> AskResponse:
        # A plain (non-async) function: FastAPI runs it in a worker thread,
        # so the slow embedding + Claude calls don't block the server.
        result = request.app.state.qa.ask(body.question)
        r = result.retrieval
        log.info(
            "answered=%s reason=%s dense=%.3f matched_terms=%d sections=%s",
            result.answered,
            result.refusal_reason or "-",
            r.top_dense_score if r else 0.0,
            r.matched_terms if r else 0,
            r.hybrid_ranking if r else [],
        )
        return AskResponse(
            question=body.question,
            answered=result.answered,
            answer=result.answer,
            citations=[CitationOut(doc_id=c.doc_id, section=c.section, quote=c.quote) for c in result.citations],
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=config.PORT)
