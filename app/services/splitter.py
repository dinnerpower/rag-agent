from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings


def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    """Split documents into retrieval-friendly chunks.

    Separators include Chinese punctuation so Chinese enterprise documents are
    less likely to be cut mid-sentence.
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            "。", "！", "？",
            "；", ";",
            "，", ",",
            " ",
            "",
        ],
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks
