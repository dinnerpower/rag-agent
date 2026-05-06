from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """MVP 配置。

    固定方案：
    - OpenAI Chat Model：负责最终对话回答
    - Ollama Embedding Model：负责本地文档向量化与检索
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Enterprise RAG Knowledge Base MVP"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    data_dir: Path = Path("./data")
    upload_dir: Path = Path("./data/uploads")
    chroma_dir: Path = Path("./data/chroma")
    sqlite_path: Path = Path("./data/knowledge_base.db")
    max_upload_mb: int = 100

    chunk_size: int = 900
    chunk_overlap: int = 150
    default_top_k: int = 5

    # OpenAI：大语言模型
    openai_api_key: str = "sk-996dad807661430d86144fdf390fa24f"
    openai_base_url: str | None = None
    openai_chat_model: str | None = None

    # Ollama：本地 embedding
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "qwen3-embedding:8b"
    #rerank
    # Hybrid retrieval
    query_rewrite_enabled: bool = True
    query_rewrite_count: int = 2
    bm25_top_k: int = 15
    vector_top_k: int = 15
    hybrid_candidate_k: int = 30
    rerank_top_n: int = 3
    reranker_model: str = "BAAI/bge-reranker-base"

    system_prompt: str = (
        "你是企业内部知识库助手。请仅基于给定资料回答；如果资料不足，请明确说明无法从知识库中确认。"
        "回答要结构清晰、准确，并在适当位置引用来源。"
    )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
