from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.security import normalize_knowledge_base
from app.models.schemas import SourceChunk
from app.services.embeddings import create_embeddings


def collection_name_for(knowledge_base: str) -> str:
    normalized = normalize_knowledge_base(knowledge_base)
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]
    return f"kb_{digest}"


@lru_cache(maxsize=1)
def get_embedding_function():
    return create_embeddings(get_settings())


def get_vector_store(knowledge_base: str) -> Chroma:
    settings = get_settings()
    kb = normalize_knowledge_base(knowledge_base)
    return Chroma(
        collection_name=collection_name_for(kb),
        embedding_function=get_embedding_function(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine", "knowledge_base": kb},
    )


def add_chunks(knowledge_base: str, chunks: list[Document], ids: list[str]) -> None:
    if not chunks:
        return
    store = get_vector_store(knowledge_base)
    store.add_documents(chunks, ids=ids)


def delete_chunks(knowledge_base: str, chunk_ids: list[str]) -> int:
    if not chunk_ids:
        return 0
    store = get_vector_store(knowledge_base)
    store.delete(ids=chunk_ids)
    return len(chunk_ids)


def similarity_search(
    *,
    knowledge_base: str,
    query: str,
    top_k: int,
    doc_ids: list[str] | None = None,
) -> list[SourceChunk]:
    store = get_vector_store(knowledge_base)
    filter_: dict[str, Any] | None = None
    if doc_ids:
        filter_ = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}

    docs_and_scores = store.similarity_search_with_score(query, k=top_k, filter=filter_)
    return [_to_source_chunk(doc, score) for doc, score in docs_and_scores]


def _to_source_chunk(doc: Document, score: float | None) -> SourceChunk:
    metadata = dict(doc.metadata or {})
    return SourceChunk(
        chunk_id=metadata.get("chunk_id"),
        doc_id=metadata.get("doc_id"),
        filename=metadata.get("filename"),
        page=_as_int(metadata.get("page")),
        chunk_index=_as_int(metadata.get("chunk_index")),
        score=score,
        content=doc.page_content,
        metadata=metadata,
    )


def _as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
