from rank_bm25 import BM25Okapi
import jieba
from sentence_transformers import CrossEncoder
from app.models.schemas import SourceChunk
from app.services.vector_store import similarity_search


def tokenize(text: str) -> list[str]:
    return list(jieba.cut(text))


def rrf_fuse(result_lists, weights=None, k=60):
    if weights is None:
        weights = [1.0] * len(result_lists)

    scores = {}
    items = {}

    for results, weight in zip(result_lists, weights):
        for rank, item in enumerate(results, start=1):
            item_id = item.chunk_id or item.content[:100]
            items[item_id] = item
            scores[item_id] = scores.get(item_id, 0) + weight / (k + rank)

    return [items[i] for i in sorted(scores, key=scores.get, reverse=True)]


class HybridRetriever:
    def __init__(self, settings, repo):
        self.settings = settings
        self.repo = repo
        self.reranker = CrossEncoder(settings.reranker_model)

    def bm25_search(self, query: str, knowledge_base: str) -> list[SourceChunk]:
        rows = self.repo.list_chunks(knowledge_base)
        if not rows:
            return []

        docs = []
        corpus = []

        for row in rows:
            content = row["content"]
            corpus.append(tokenize(content))
            docs.append(
                SourceChunk(
                    chunk_id=row["id"],
                    doc_id=row["document_id"],
                    filename=row["filename"],
                    page=row["page"],
                    chunk_index=row["chunk_index"],
                    content=content,
                    metadata={
                        "chunk_id": row["id"],
                        "doc_id": row["document_id"],
                        "knowledge_base": row["knowledge_base"],
                        "filename": row["filename"],
                        "chunk_index": row["chunk_index"],
                        "page": row["page"],
                    },
                )
            )

        bm25 = BM25Okapi(corpus)
        scores = bm25.get_scores(tokenize(query))

        ranked = sorted(
            zip(docs, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        results = []
        for doc, score in ranked[: self.settings.bm25_top_k]:
            doc.score = float(score)
            results.append(doc)

        return results

    def vector_search(self, query: str, knowledge_base: str, doc_ids=None) -> list[SourceChunk]:
        return similarity_search(
            knowledge_base=knowledge_base,
            query=query,
            top_k=self.settings.vector_top_k,
            doc_ids=doc_ids,
        )

    def rerank(self, query: str, docs: list[SourceChunk]) -> list[SourceChunk]:
        if not docs:
            return []

        candidates = docs[: self.settings.hybrid_candidate_k]
        pairs = [(query, doc.content) for doc in candidates]
        scores = self.reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        results = []
        for doc, score in ranked[: self.settings.rerank_top_n]:
            doc.score = float(score)
            results.append(doc)

        return results

    def search(self, query: str, knowledge_base: str, doc_ids=None) -> list[SourceChunk]:
        bm25_docs = self.bm25_search(query, knowledge_base)
        vector_docs = self.vector_search(query, knowledge_base, doc_ids)

        fused = rrf_fuse(
            [bm25_docs, vector_docs],
            weights=[0.4, 0.6],
        )

        return self.rerank(query, fused)
