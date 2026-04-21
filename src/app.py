"""
FastAPI service for the Financial Research RAG Challenge.

Endpoints:
    GET  /health
    POST /query
    GET  /info    (optional, debug)
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import rag

load_dotenv()

VERSION      = "1.0.0"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "6"))


# ── Schema ────────────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=TOP_K_DEFAULT, ge=1, le=20)


class CitationModel(BaseModel):
    company: str
    document: str
    page: int | None = None
    section: str
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationModel]
    confidence: float
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    model: str
    version: str


class ErrorResponse(BaseModel):
    error: str
    code: str


# ── App ───────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_: FastAPI):
    # Preload the index + embedding model + LLM client so the first /query
    # hits warm caches. Render's free tier spins down, so this still helps.
    rag.warmup()
    yield


app = FastAPI(title="FinanceBench RAG", version=VERSION, lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model=GEMINI_MODEL, version=VERSION)


@app.post(
    "/query",
    response_model=QueryResponse,
    responses={500: {"model": ErrorResponse}},
)
def query(req: QueryRequest) -> QueryResponse:
    try:
        result = rag.answer_question(req.question, top_k=req.top_k)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return QueryResponse(
        answer=result.answer,
        citations=[CitationModel(**c.__dict__) for c in result.citations],
        confidence=result.confidence,
        latency_ms=result.latency_ms,
    )


@app.get("/info")
def info() -> dict:
    return {
        "version":     VERSION,
        "model":       GEMINI_MODEL,
        "embed_model": os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        "index_dir":   os.getenv("INDEX_DIR", "data/index"),
    }
