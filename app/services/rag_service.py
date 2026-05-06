from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from app.core.config import Settings
from app.core.security import normalize_knowledge_base
from app.models.schemas import ChatMessage, ChatRequest, ChatResponse, SourceChunk
from app.services.vector_store import similarity_search
from langchain_openai import ChatOpenAI
from app.services.hybrid_retriever import HybridRetriever, rrf_fuse


class RagService:
    """MVP RAG service.

    固定链路：
    1. 使用 Ollama embedding 在 Chroma 中语义召回
    2. 使用 OpenAI Chat Model 基于召回上下文生成答案
    """

    def __init__(self, settings: Settings, repo=None):
        self.settings = settings
        self.repo = repo

    async def retrieve(
        self,
        *,
        query: str,
        knowledge_base: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[SourceChunk]:
        kb = normalize_knowledge_base(knowledge_base)
        queries = await self.rewrite_queries(query)
        retriever = HybridRetriever(self.settings, self.repo)

        result_lists = []
        for q in queries:
            result_lists.append(
                retriever.search(
                    query=q,
                    knowledge_base=kb,
                    doc_ids=doc_ids,
                )
            )

        fused = rrf_fuse(result_lists)

        return fused[: self.settings.rerank_top_n]

    async def chat(self, request: ChatRequest) -> ChatResponse:
        session_id = request.session_id or uuid.uuid4().hex
        sources = await self.retrieve(
            query=request.message,
            knowledge_base=request.knowledge_base,
            top_k=request.top_k,
            doc_ids=request.doc_ids,
        )
        answer_parts: list[str] = []
        async for token in self._generate_answer(
            question=request.message,
            sources=sources,
            history=request.history,
        ):
            answer_parts.append(token)
        return ChatResponse(answer="".join(answer_parts), session_id=session_id, sources=sources)

    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        session_id = request.session_id or uuid.uuid4().hex
        sources = await self.retrieve(
            query=request.message,
            knowledge_base=request.knowledge_base,
            top_k=request.top_k,
            doc_ids=request.doc_ids,
        )

        yield {"type": "session", "session_id": session_id}
        yield {"type": "sources", "sources": [source.model_dump() for source in sources]}

        async for token in self._generate_answer(
            question=request.message,
            sources=sources,
            history=request.history,
        ):
            yield {"type": "token", "content": token}

        yield {"type": "done"}

    async def rewrite_queries(self, question: str) -> list[str]:
        if not self.settings.query_rewrite_enabled:
            return [question]

        llm = ChatOpenAI(
            model=self.settings.openai_chat_model,
            api_key="sk-996dad807661430d86144fdf390fa24f",
            base_url=self.settings.openai_base_url,
            temperature=0,
        )

        prompt = f"""
    请把用户问题改写成 {self.settings.query_rewrite_count} 个适合知识库检索的查询语句。
    要求：
    1. 保留原意
    2. 不要回答问题
    3. 每行一个查询

    用户问题：{question}
    """

        resp = await llm.ainvoke(prompt)
        queries = [
            line.strip("- 1234567890.、 ")
            for line in resp.content.splitlines()
            if line.strip()
        ]

        return [question] + queries[: self.settings.query_rewrite_count]

    async def _generate_answer(
        self,
        *,
        question: str,
        sources: list[SourceChunk],
        history: list[ChatMessage],
    ) -> AsyncIterator[str]:
        if not self.settings.openai_api_key:
            yield "缺少 OPENAI_API_KEY，请先在 .env 中填写你的 OpenAI API Key。"
            return
        print(self.settings.openai_api_key)
        llm = ChatOpenAI(
            model=self.settings.openai_chat_model,
            api_key="sk-996dad807661430d86144fdf390fa24f",
            base_url=self.settings.openai_base_url,
            temperature=0,
            streaming=True,
        )

        messages = self._build_messages(question=question, sources=sources, history=history)
        async for chunk in llm.astream(messages):
            text = _content_to_text(getattr(chunk, "content", ""))
            if text:
                yield text

    def _build_messages(
        self,
        *,
        question: str,
        sources: list[SourceChunk],
        history: list[ChatMessage],
    ) -> list[BaseMessage]:
        context = self._format_context(sources)
        messages: list[BaseMessage] = [SystemMessage(content=self.settings.system_prompt)]

        for item in history[-10:]:
            if item.role == "user":
                messages.append(HumanMessage(content=item.content))
            elif item.role == "assistant":
                messages.append(AIMessage(content=item.content))

        messages.append(
            HumanMessage(
                content=(
                    "请回答用户问题。\n\n"
                    f"用户问题：{question}\n\n"
                    "知识库检索资料：\n"
                    f"{context or '（未检索到相关资料）'}\n\n"
                    "回答要求：\n"
                    "1. 仅依据检索资料回答，不要编造。\n"
                    "2. 如果资料不足，说明缺少哪些信息。\n"
                    "3. 引用来源时使用 [来源序号]，例如 [1]。"
                )
            )
        )
        return messages

    @staticmethod
    def _format_context(sources: list[SourceChunk]) -> str:
        blocks = []
        for index, source in enumerate(sources, start=1):
            location = []
            if source.filename:
                location.append(source.filename)
            if source.page is not None:
                location.append(f"页/幻灯片 {source.page}")
            if source.chunk_index is not None:
                location.append(f"chunk {source.chunk_index}")
            header = "，".join(location) or source.chunk_id or f"source {index}"
            blocks.append(f"[{index}] {header}\n{source.content}")
        return "\n\n".join(blocks)


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content) if content is not None else ""
