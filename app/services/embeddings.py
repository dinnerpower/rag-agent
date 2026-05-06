from __future__ import annotations

from langchain_core.embeddings import Embeddings
from langchain_ollama import OllamaEmbeddings

from app.core.config import Settings


def create_embeddings(settings: Settings) -> Embeddings:
    """Create the only embedding backend used by the MVP: local Ollama."""

    return OllamaEmbeddings(
        model=settings.ollama_embedding_model,
        base_url=settings.ollama_base_url,
    )
