from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from app.models.schemas import DocumentInfo


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class MetadataRepository:
    """Small SQLite repository for document/chunk bookkeeping.

    Chroma stores vectors and chunk metadata; SQLite stores operational metadata
    so documents can be listed/deleted without scanning vector storage.
    """

    def __init__(self, sqlite_path: Path):
        self.sqlite_path = sqlite_path
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    knowledge_base TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    content_type TEXT,
                    size_bytes INTEGER NOT NULL,
                    file_hash TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    knowledge_base TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page INTEGER,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_documents_kb ON documents(knowledge_base);
                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
                CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_kb ON chunks(knowledge_base);
                """
            )
            for col in ("content", "file_hash"):
                try:
                    conn.execute(f"ALTER TABLE chunks ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")
                except sqlite3.OperationalError:
                    pass
            try:
                conn.execute("ALTER TABLE documents ADD COLUMN file_hash TEXT DEFAULT ''")
            except sqlite3.OperationalError:
                pass

    def create_document(
        self,
        *,
        doc_id: str,
        knowledge_base: str,
        filename: str,
        stored_path: str,
        content_type: str | None,
        size_bytes: int,
        file_hash: str = "",
        status: str = "uploaded",
    ) -> DocumentInfo:
        created_at = utcnow_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, knowledge_base, filename, stored_path, content_type,
                    size_bytes, file_hash, status, chunk_count, error, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)
                """,
                (doc_id, knowledge_base, filename, stored_path, content_type, size_bytes, file_hash, status, created_at),
            )
        doc = self.get_document(doc_id)
        assert doc is not None
        return doc

    def find_by_hash(self, file_hash: str, knowledge_base: str) -> DocumentInfo | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND knowledge_base = ? ORDER BY created_at DESC LIMIT 1",
                (file_hash, knowledge_base),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def update_document_status(
        self,
        doc_id: str,
        *,
        status: str,
        chunk_count: int | None = None,
        error: str | None = None,
    ) -> None:
        with self.connect() as conn:
            if chunk_count is None:
                conn.execute(
                    "UPDATE documents SET status = ?, error = ? WHERE id = ?",
                    (status, error, doc_id),
                )
            else:
                conn.execute(
                    "UPDATE documents SET status = ?, chunk_count = ?, error = ? WHERE id = ?",
                    (status, chunk_count, error, doc_id),
                )

    def add_chunks(self, chunks: Iterable[tuple[str, str, str, int, int | None, str]]) -> None:
        rows = [(cid, did, kb, idx, page, content, utcnow_iso()) for cid, did, kb, idx, page, content in chunks]
        if not rows:
            return
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks
                    (id, document_id, knowledge_base, chunk_index, page, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self, knowledge_base: str | None = None) -> list[DocumentInfo]:
        with self.connect() as conn:
            if knowledge_base:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE knowledge_base = ? ORDER BY created_at DESC",
                    (knowledge_base,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [self._row_to_document(row) for row in rows]

    def list_chunk_ids(self, doc_id: str) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT id FROM chunks WHERE document_id = ? ORDER BY chunk_index", (doc_id,)).fetchall()
        return [str(row["id"]) for row in rows]

    def delete_document(self, doc_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentInfo:
        return DocumentInfo(
            id=row["id"],
            knowledge_base=row["knowledge_base"],
            filename=row["filename"],
            stored_path=row["stored_path"],
            content_type=row["content_type"],
            size_bytes=row["size_bytes"],
            status=row["status"],
            chunk_count=row["chunk_count"],
            error=row["error"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def list_chunks(self, knowledge_base: str):
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, d.filename
                FROM chunks c
                         JOIN documents d ON c.document_id = d.id
                WHERE c.knowledge_base = ?
                ORDER BY c.created_at DESC
                """,
                (knowledge_base,),
            ).fetchall()
        return rows