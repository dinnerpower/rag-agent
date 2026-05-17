from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Enterprise RAG Knowledge Base"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    data_dir: Path = Path("./data")
    upload_dir: Path = Path("./data/uploads")
    chroma_dir: Path = Path("./data/chroma")
    cache_dir: Path = Path("./data/cache")
    sqlite_path: Path = Path("./data/knowledge_base.db")
    max_upload_mb: int = 100

    # Document processing
    chunk_size: int = 900
    chunk_overlap: int = 150
    default_top_k: int = 5

    # OpenAI
    openai_api_key: str = "sk-996dad807661430d86144fdf390fa24f"
    openai_base_url: str | None = None
    openai_chat_model: str | None = None

    # Ollama embedding
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "qwen3-embedding:8b"

    # Hybrid retrieval
    query_rewrite_enabled: bool = True
    query_rewrite_count: int = 2
    bm25_top_k: int = 15
    vector_top_k: int = 15
    hybrid_candidate_k: int = 30
    rerank_top_n: int = 3
    reranker_model: str = "BAAI/bge-reranker-base"

    # Low-confidence secondary retrieval
    secondary_retrieval_enabled: bool = True
    secondary_retrieval_threshold: float = 0.35
    secondary_expand_count: int = 3

    # OCR / VLM
    ocr_enabled: bool = True
    ocr_engine: str = "easyocr"
    vlm_enabled: bool = True
    vlm_model: str = "gpt-4o-mini"

    # Cache
    cache_enabled: bool = True
    cache_ttl_seconds: int = 3600
    cache_max_size: int = 512

    # Factory — active implementations
    factory_parser: str = "default"
    factory_splitter: str = "default"
    factory_embedding: str = "ollama"
    factory_vector_store: str = "chroma"
    factory_rewriter: str = "openai"
    factory_reranker: str = "cross_encoder"
    factory_retriever: str = "hybrid"

    system_prompt: str = (
        "你是企业内部知识库助手。请仅基于给定资料回答；如果资料不足，请明确说明无法从知识库中确认。"
        "回答要结构清晰、准确，并在适当位置引用来源。"
    )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        for d in (self.data_dir, self.upload_dir, self.chroma_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
