from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from langchain_core.documents import Document

from app.core.config import get_settings


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".xls",
    ".csv",
    ".tsv",
    ".txt",
    ".md",
    ".markdown",
    ".html",
    ".htm",
    ".json",
}


class UnsupportedDocumentError(ValueError):
    pass


def load_document(path: Path, *, filename: str, document_id: str, knowledge_base: str) -> list[Document]:
    """Parse a file into LangChain Document objects.

    The loaders intentionally keep dependencies explicit and predictable for
    enterprise deployments. Each returned Document contains page/sheet/slide
    level metadata where available, then downstream splitting creates chunks.
    """

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(f"不支持的文件类型：{ext or '(无扩展名)'}")

    base_meta: dict[str, Any] = {
        "source": str(path),
        "filename": filename,
        "doc_id": document_id,
        "knowledge_base": knowledge_base,
        "file_type": ext.lstrip("."),
    }

    if ext == ".pdf":
        return _load_pdf(path, base_meta)
    if ext == ".docx":
        return _load_docx(path, base_meta)
    if ext == ".pptx":
        return _load_pptx(path, base_meta)
    if ext in {".xlsx", ".xls"}:
        return _load_excel(path, base_meta)
    if ext in {".csv", ".tsv"}:
        return _load_csv(path, base_meta, sep="\t" if ext == ".tsv" else ",")
    if ext in {".html", ".htm"}:
        return _load_html(path, base_meta)
    if ext == ".json":
        return _load_json(path, base_meta)
    return _load_text(path, base_meta)


def _load_pdf(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    documents: list[Document] = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(Document(page_content=text, metadata={**base_meta, "page": page_no}))
    if not documents:
        settings = get_settings()
        if settings.ocr_enabled or settings.vlm_enabled:
            from app.services.document_processor import DocumentProcessor
            processor = DocumentProcessor(settings)
            enhanced = processor.enhance_document_text(path, "")
            if enhanced.strip():
                documents.append(Document(page_content=enhanced, metadata={**base_meta, "page": 1, "source": "ocr"}))
    return documents


def _load_docx(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    import docx2txt

    text = docx2txt.process(str(path)) or ""
    if not text.strip():
        settings = get_settings()
        if settings.ocr_enabled or settings.vlm_enabled:
            from app.services.document_processor import DocumentProcessor
            processor = DocumentProcessor(settings)
            text = processor.enhance_document_text(path, "")
    return [Document(page_content=text, metadata=base_meta)] if text.strip() else []


def _load_pptx(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    from pptx import Presentation

    prs = Presentation(str(path))
    documents: list[Document] = []
    for slide_index, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                parts.append(shape.text)
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    parts.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(part for part in parts if part.strip())
        if text.strip():
            documents.append(Document(page_content=text, metadata={**base_meta, "page": slide_index, "slide": slide_index}))
    if not documents:
        settings = get_settings()
        if settings.ocr_enabled or settings.vlm_enabled:
            from app.services.document_processor import DocumentProcessor
            processor = DocumentProcessor(settings)
            enhanced = processor.enhance_document_text(path, "")
            if enhanced.strip():
                documents.append(Document(page_content=enhanced, metadata={**base_meta, "page": 1, "source": "ocr"}))
    return documents


def _load_excel(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    import pandas as pd

    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    documents: list[Document] = []
    for sheet_name, df in sheets.items():
        df = df.fillna("")
        text = f"Sheet: {sheet_name}\n" + df.to_csv(index=False)
        if text.strip():
            documents.append(Document(page_content=text, metadata={**base_meta, "sheet": str(sheet_name)}))
    return documents


def _load_csv(path: Path, base_meta: dict[str, Any], *, sep: str) -> list[Document]:
    import pandas as pd

    df = pd.read_csv(path, dtype=str, sep=sep).fillna("")
    text = df.to_csv(index=False, sep=sep)
    return [Document(page_content=text, metadata=base_meta)] if text.strip() else []


def _load_html(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    raw = _read_text(path)
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.extract()
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    text = soup.get_text("\n")
    page_content = "\n".join(part for part in [title, text] if part)
    return [Document(page_content=page_content, metadata=base_meta)] if page_content.strip() else []


def _load_json(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    raw = _read_text(path)
    obj = json.loads(raw)
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    return [Document(page_content=text, metadata=base_meta)] if text.strip() else []


def _load_text(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    text = _read_text(path)
    return [Document(page_content=text, metadata=base_meta)] if text.strip() else []


def _read_text(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(errors="ignore")
