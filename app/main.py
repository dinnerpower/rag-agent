from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import Settings, get_settings
from app.core.security import normalize_knowledge_base
from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentInfo,
    SearchRequest,
    SearchResponse,
    UploadResponse,
)
from app.services.document_service import DocumentService
from app.services.rag_service import RagService
from app.services.repository import MetadataRepository
from app.models.schemas import EvalRequest, EvalReport
from app.evaluation.runner import run_evaluation, evaluate_retrieval, evaluate_generation


def create_app() -> FastAPI:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)

    api = FastAPI(
        title=settings.app_name,
        description="基于 LangChain + Chroma 的企业级 RAG 知识库服务",
        version="0.1.0",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    static_dir = Path(__file__).parent / "static"
    api.mount("/static", StaticFiles(directory=static_dir), name="static")

    return api


app = create_app()


def get_repo(settings: Annotated[Settings, Depends(get_settings)]) -> MetadataRepository:
    return MetadataRepository(settings.sqlite_path)


def get_document_service(
    settings: Annotated[Settings, Depends(get_settings)],
    repo: Annotated[MetadataRepository, Depends(get_repo)],
) -> DocumentService:
    return DocumentService(settings, repo)


def get_rag_service(
        settings: Annotated[Settings, Depends(get_settings)],
        repo: Annotated[MetadataRepository, Depends(get_repo)],
) -> RagService:
    return RagService(settings, repo)


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/evaluation/run", response_model=dict, summary="运行检索与生成联合测评")
async def evaluation(
    request: EvalRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    repo: Annotated[MetadataRepository, Depends(get_repo)],
):
    from app.core.config import Settings
    return await run_evaluation(
        settings=settings,
        repo=repo,
        samples=request.samples,
        knowledge_base=request.knowledge_base,
        top_k=request.top_k,
        doc_ids=request.doc_ids,
    )


@app.post("/api/evaluation/retrieval", response_model=EvalReport, summary="仅测评检索链路（MRR/Hit/Precision/Recall）")
async def evaluation_retrieval(
    request: EvalRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    repo: Annotated[MetadataRepository, Depends(get_repo)],
):
    return await evaluate_retrieval(
        settings=settings,
        repo=repo,
        samples=request.samples,
        knowledge_base=request.knowledge_base,
        top_k=request.top_k,
        doc_ids=request.doc_ids,
    )


@app.post("/api/evaluation/generation", response_model=EvalReport, summary="仅测评生成链路（RAGAS指标）")
async def evaluation_generation(
    request: EvalRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    repo: Annotated[MetadataRepository, Depends(get_repo)],
):
    return await evaluate_generation(
        settings=settings,
        repo=repo,
        samples=request.samples,
        knowledge_base=request.knowledge_base,
        top_k=request.top_k,
        doc_ids=request.doc_ids,
    )


@app.get("/health")
async def health(settings: Annotated[Settings, Depends(get_settings)]):
    return {
        "ok": True,
        "app": settings.app_name,
        "llm": f"openai:{settings.openai_chat_model}",
        "apikey": f"key:{settings.openai_api_key}",
        "openai_base_url": settings.openai_base_url or "https://api.openai.com/v1",
        "embedding": f"ollama:{settings.ollama_embedding_model}",
        "ollama_base_url": settings.ollama_base_url,
    }


@app.post("/api/documents/upload", response_model=UploadResponse, summary="上传并索引文档")
async def upload_documents(
    service: Annotated[DocumentService, Depends(get_document_service)],
    files: Annotated[list[UploadFile], File(description="支持 PDF、DOCX、PPTX、Excel、CSV、Markdown、HTML、TXT、JSON")],
    knowledge_base: Annotated[str, Form()] = "default",
):
    if not files:
        raise HTTPException(status_code=400, detail="请至少上传一个文件")
    docs: list[DocumentInfo] = []
    for file in files:
        docs.append(await service.save_and_index_upload(file, knowledge_base))
    return UploadResponse(documents=docs)


@app.get("/api/documents", response_model=list[DocumentInfo], summary="列出文档")
async def list_documents(
    service: Annotated[DocumentService, Depends(get_document_service)],
    knowledge_base: Annotated[str | None, Query(description="不传则列出全部知识库文档")] = None,
):
    return service.list_documents(knowledge_base)


@app.delete("/api/documents/{doc_id}", response_model=DeleteResponse, summary="删除文档及向量")
async def delete_document(doc_id: str, service: Annotated[DocumentService, Depends(get_document_service)]):
    return service.delete_document(doc_id)


@app.post("/api/retrieval/search", response_model=SearchResponse, summary="语义检索")
async def search(request: SearchRequest, rag: Annotated[RagService, Depends(get_rag_service)]):
    kb = normalize_knowledge_base(request.knowledge_base)
    results = rag.retrieve(query=request.query, knowledge_base=kb, top_k=request.top_k, doc_ids=request.doc_ids)
    return SearchResponse(query=request.query, knowledge_base=kb, results=results)


@app.post("/api/chat", response_model=ChatResponse, summary="非流式 RAG 问答")
async def chat(request: ChatRequest, rag: Annotated[RagService, Depends(get_rag_service)]):
    return await rag.chat(request)


@app.post("/api/chat/stream", summary="流式 RAG 问答（Server-Sent Events）")
async def chat_stream(request: ChatRequest, rag: Annotated[RagService, Depends(get_rag_service)]):
    async def event_generator():
        try:
            async for event in rag.stream_chat(request):
                yield _sse(event.get("type", "message"), event)
        except Exception as exc:  # noqa: BLE001
            yield _sse("error", {"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"
