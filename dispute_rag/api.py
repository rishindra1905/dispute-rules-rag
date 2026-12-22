"""HTTP API and web page: uvicorn dispute_rag.api:app

GET  /healthz     liveness, with the number of indexed chunks
POST /api/ask     {"question": "...", "network": "visa" | null}
GET  /            the React page, when web/dist has been built
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import store
from .answer import get_answerer
from .backend import retriever_factory
from .config import REPO_ROOT, get_settings
from .embed import get_embedder
from .pipeline import build


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    network: Literal["visa", "mastercard", "amex", "stripe"] | None = None


class Source(BaseModel):
    number: int
    title: str
    section: str
    text: str
    cited: bool


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    confidence: float
    network: str | None
    model: str
    sources: list[Source]


def create_app(settings=None, web_dir: Path | None = None) -> FastAPI:
    settings = settings or get_settings()
    web_dir = web_dir or Path(os.getenv("WEB_DIR", str(REPO_ROOT / "web" / "dist")))
    # A public URL must not be able to spend money unless that is switched on deliberately.
    if settings.answerer == "claude" and os.getenv("ALLOW_PAID_API") != "1":
        raise RuntimeError("ANSWERER=claude costs money per request. Set ALLOW_PAID_API=1 to allow it.")

    state: dict = {}
    lock = threading.Lock()  # one DuckDB connection is shared by the request threads

    @asynccontextmanager
    async def lifespan(_app):
        embedder = get_embedder(settings)
        with store.connect(settings.duckdb_path) as con:
            build(con, settings, embedder)
            with retriever_factory(con, settings, embedder) as make:
                state["retriever"] = make(settings.retriever, settings.network_filter)
                state["answerer"] = get_answerer(settings)
                yield
        state.clear()

    app = FastAPI(title="Dispute Rules RAG", lifespan=lifespan)

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "chunks": len(state["retriever"].chunks),
            "embedder": state["retriever"].embedder.id,
            "backend": "postgres" if settings.database_url else "duckdb",
        }

    @app.post("/api/ask", response_model=AskResponse)
    def ask(request: AskRequest):
        question = request.question.strip()
        if len(question) < 3:
            raise HTTPException(422, "Question is too short")
        retriever = state["retriever"]
        with lock:
            retrieval = retriever.search(question, k=settings.top_k, network=request.network)
        answer = state["answerer"].answer(retrieval, idf=retriever.bm25.weight)
        return AskResponse(
            answer=answer.text,
            abstained=answer.abstained,
            confidence=round(retrieval.confidence, 2),
            network=retrieval.network,
            model=answer.model,
            sources=[
                Source(
                    number=n,
                    title=hit.title,
                    section=hit.heading_path,
                    text=hit.text,
                    cited=hit.chunk_id in answer.citations,
                )
                for n, hit in enumerate(retrieval.hits, start=1)
            ],
        )

    if web_dir.is_dir():
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


def __getattr__(name: str):
    # Build the app only when uvicorn asks for it, so importing this module has no side effects.
    if name == "app":
        return create_app()
    raise AttributeError(name)
