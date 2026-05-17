from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile
from langchain_core.documents import Document

from app.core.config import Settings
from app.core.security import normalize_knowledge_base, safe_filename
from app.models.schemas import DeleteResponse, DocumentInfo
from app.services.cache import LayeredCache
from app.services.document_loader import SUPPORTED_EXTENSIONS, load_document
from app.services.factory import create as factory_create
from app.services.repository import MetadataRepository
from app.services.splitter import split_documents
from app.services.vector_store import add_chunks, delete_chunks


class DocumentService:
    def __init__(self, settings: Settings, repo: MetadataRepository):
        self.settings = settings
        self.repo = repo
        self.cache = LayeredCache(settings)

    def _compute_hash(self, path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    async def save_and_index_upload(self, file: UploadFile, knowledge_base: str) -> DocumentInfo:
        kb = normalize_knowledge_base(knowledge_base)
        filename = safe_filename(file.filename or "upload.bin")
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"文件 {filename} 类型不受支持：{ext}")

        doc_id = uuid.uuid4().hex
        kb_dir = self.settings.upload_dir / kb
        kb_dir.mkdir(parents=True, exist_ok=True)
        stored_path = kb_dir / f"{doc_id}_{filename}"
        size_bytes = await self._save_upload(file, stored_path)

        file_hash = self._compute_hash(stored_path)

        existing = self.repo.find_by_hash(file_hash, kb)
        if existing and existing.status == "indexed":
            Path(stored_path).unlink(missing_ok=True)
            return existing

        self.repo.create_document(
            doc_id=doc_id,
            knowledge_base=kb,
            filename=filename,
            stored_path=str(stored_path),
            content_type=file.content_type,
            size_bytes=size_bytes,
            file_hash=file_hash,
            status="uploaded",
        )

        try:
            parser = factory_create("parser", self.settings.factory_parser)
            parsed_docs = parser.parse(stored_path, filename=filename, document_id=doc_id, knowledge_base=kb)
            if not parsed_docs:
                raise ValueError("未能从文档中解析出可索引文本")
            chunks = split_documents(parsed_docs, self.settings)
            chunk_ids = [f"{doc_id}:{index}" for index in range(len(chunks))]
            sanitized_chunks = [
                _prepare_chunk(chunk, chunk_id=chunk_ids[index], doc_id=doc_id, kb=kb, filename=filename, index=index)
                for index, chunk in enumerate(chunks)
            ]
            add_chunks(kb, sanitized_chunks, chunk_ids)
            self.repo.add_chunks(
                (
                    (
                        chunk_ids[index],
                        doc_id,
                        kb,
                        index,
                        _maybe_int(sanitized_chunks[index].metadata.get("page")),
                        sanitized_chunks[index].page_content,
                    )
                    for index in range(len(sanitized_chunks))
                )
            )
            self.repo.update_document_status(doc_id, status="indexed", chunk_count=len(chunks), error=None)
            self.cache.invalidate(f"qa:{kb}")
        except Exception as exc:
            self.repo.update_document_status(doc_id, status="failed", error=str(exc)[:1000])

        doc = self.repo.get_document(doc_id)
        assert doc is not None
        return doc

    async def _save_upload(self, file: UploadFile, destination: Path) -> int:
        total = 0
        with destination.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > self.settings.max_upload_bytes:
                    out.close()
                    destination.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"文件超过 {self.settings.max_upload_mb}MB 限制")
                out.write(chunk)
        return total

    def list_documents(self, knowledge_base: str | None = None) -> list[DocumentInfo]:
        kb = normalize_knowledge_base(knowledge_base) if knowledge_base else None
        return self.repo.list_documents(kb)

    def delete_document(self, doc_id: str) -> DeleteResponse:
        doc = self.repo.get_document(doc_id)
        if not doc:
            raise HTTPException(status_code=404, detail="文档不存在")
        chunk_ids = self.repo.list_chunk_ids(doc_id)
        deleted = delete_chunks(doc.knowledge_base, chunk_ids)
        Path(doc.stored_path).unlink(missing_ok=True)
        self.repo.delete_document(doc_id)
        self.cache.invalidate(f"qa:{doc.knowledge_base}")
        return DeleteResponse(id=doc_id, deleted_chunks=deleted, ok=True)


def _prepare_chunk(chunk: Document, *, chunk_id: str, doc_id: str, kb: str, filename: str, index: int) -> Document:
    metadata = _sanitize_metadata(chunk.metadata)
    metadata.update(
        {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "knowledge_base": kb,
            "filename": filename,
            "chunk_index": index,
        }
    )
    return Document(page_content=chunk.page_content, metadata=metadata)


def _sanitize_metadata(metadata: dict) -> dict[str, str | int | float | bool]:
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in (metadata or {}).items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            sanitized[str(key)] = value
        else:
            sanitized[str(key)] = str(value)
    return sanitized


def _maybe_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
