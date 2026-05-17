from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DocumentInfo(BaseModel):
    id: str
    knowledge_base: str
    filename: str
    stored_path: str
    content_type: str | None = None
    size_bytes: int
    status: str
    chunk_count: int = 0
    error: str | None = None
    created_at: datetime


class UploadResponse(BaseModel):
    documents: list[DocumentInfo]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    knowledge_base: str = "default"
    top_k: int = Field(default=5, ge=1, le=30)
    doc_ids: list[str] | None = None


class SourceChunk(BaseModel):
    chunk_id: str | None = None
    doc_id: str | None = None
    filename: str | None = None
    page: int | None = None
    chunk_index: int | None = None
    score: float | None = None
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    query: str
    knowledge_base: str
    results: list[SourceChunk]


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(system|user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    knowledge_base: str = "default"
    session_id: str | None = None
    top_k: int = Field(default=3, ge=1, le=10)
    doc_ids: list[str] | None = None
    history: list[ChatMessage] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: list[SourceChunk]


class DeleteResponse(BaseModel):
    id: str
    deleted_chunks: int
    ok: bool


# -------- Evaluation --------
class EvalSample(BaseModel):
    question: str
    ground_truth: str
    answer: str = ""
    retrieved_contexts: list[str] = []
    source_doc_ids: list[str] = []


class EvalRequest(BaseModel):
    knowledge_base: str = "default"
    samples: list[EvalSample]
    top_k: int = Field(default=5, ge=1, le=30)
    doc_ids: list[str] | None = None


class EvalMetric(BaseModel):
    name: str
    value: float


class EvalReport(BaseModel):
    metrics: list[EvalMetric]
    samples: list[EvalSample]
    detail: dict[str, float] = Field(default_factory=dict)
