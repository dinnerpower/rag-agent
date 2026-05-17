from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import Settings


# -------- Abstract interfaces --------
class DocumentParser(ABC):
    @abstractmethod
    def parse(self, path: Path, *, filename: str, document_id: str, knowledge_base: str) -> list[Document]: ...


class TextSplitter(ABC):
    @abstractmethod
    def split(self, documents: list[Document], settings: Settings) -> list[Document]: ...


class EmbeddingProvider(ABC):
    @abstractmethod
    def get_embeddings(self) -> Embeddings: ...


class VectorStoreProvider(ABC):
    @abstractmethod
    def get_collection_name(self, knowledge_base: str) -> str: ...


class QueryRewriter(ABC):
    @abstractmethod
    async def rewrite(self, question: str, settings: Settings) -> list[str]: ...


class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, docs: list, top_n: int) -> list: ...


class Retriever(ABC):
    @abstractmethod
    def search(self, query: str, *, knowledge_base: str, top_k: int, doc_ids: list[str] | None) -> list: ...


# -------- Registry --------
_registry: dict[str, dict[str, type]] = {}


def register(category: str, name: str, cls: type) -> None:
    _registry.setdefault(category, {})[name] = cls


def create(category: str, name: str, **kwargs) -> Any:
    cat = _registry.get(category)
    if not cat or name not in cat:
        msg = f"No registered {category} named '{name}'. Available: {list(cat) if cat else 'none'}"
        raise ValueError(msg)
    return cat[name](**kwargs)


def list_implementations(category: str) -> list[str]:
    return list(_registry.get(category, {}).keys())


# -------- Default implementations (wrappers around existing code) --------
class DefaultParser(DocumentParser):
    def parse(self, path, *, filename, document_id, knowledge_base):
        from app.services.document_loader import load_document
        return load_document(path, filename=filename, document_id=document_id, knowledge_base=knowledge_base)


class DefaultSplitter(TextSplitter):
    def split(self, documents, settings):
        from app.services.splitter import split_documents
        return split_documents(documents, settings)


class OllamaEmbeddingProvider(EmbeddingProvider):
    def __init__(self, settings: Settings):
        self.settings = settings

    def get_embeddings(self):
        from app.services.embeddings import create_embeddings
        return create_embeddings(self.settings)


class ChromaVectorStoreProvider(VectorStoreProvider):
    def __init__(self, settings: Settings):
        self.settings = settings

    def get_collection_name(self, knowledge_base: str):
        from app.services.vector_store import collection_name_for
        return collection_name_for(knowledge_base)


class OpenAIQueryRewriter(QueryRewriter):
    async def rewrite(self, question, settings):
        from app.services.rag_service import RagService
        svc = RagService(settings)
        return await svc.rewrite_queries(question)


class CrossEncoderReranker(Reranker):
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.settings.reranker_model)
        return self._model

    def rerank(self, query, docs, top_n):
        if not docs:
            return []
        from app.models.schemas import SourceChunk
        candidates = docs[:top_n * 3]
        model = self._get_model()
        pairs = [(query, d.content if isinstance(d, SourceChunk) else d) for d in candidates]
        scores = model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        results = []
        for doc, score in ranked[:top_n]:
            doc.score = float(score)
            results.append(doc)
        return results


class HybridRetrieverImpl(Retriever):
    def __init__(self, settings: Settings, repo=None):
        self.settings = settings
        self.repo = repo

    def search(self, query, *, knowledge_base, top_k, doc_ids=None):
        from app.services.hybrid_retriever import HybridRetriever
        hr = HybridRetriever(self.settings, self.repo)
        return hr.search(query, knowledge_base, doc_ids)


# -------- Register defaults --------
register("parser", "default", DefaultParser)
register("splitter", "default", DefaultSplitter)
register("embedding", "ollama", OllamaEmbeddingProvider)
register("vector_store", "chroma", ChromaVectorStoreProvider)
register("rewriter", "openai", OpenAIQueryRewriter)
register("reranker", "cross_encoder", CrossEncoderReranker)
register("retriever", "hybrid", HybridRetrieverImpl)
