from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.core.config import Settings
from app.evaluation.metrics import hit_rate, mean_reciprocal_rank, precision_at_k, recall_at_k
from app.models.schemas import EvalMetric, EvalReport, EvalSample
from app.services.hybrid_retriever import HybridRetriever
from app.services.rag_service import RagService
from app.services.repository import MetadataRepository

logger = logging.getLogger(__name__)


def _compute_ragas_metrics(samples: list[EvalSample], settings: Settings) -> dict[str, float]:
    try:
        from datasets import Dataset
        from ragas import evaluate as ragas_evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError:
        logger.warning("ragas not installed, skipping RAGAS metrics")
        return {}

    qs = [s.question for s in samples if s.answer and s.retrieved_contexts]
    answers = [s.answer for s in samples if s.answer and s.retrieved_contexts]
    contexts = [s.retrieved_contexts for s in samples if s.answer and s.retrieved_contexts]
    ground_truths = [[s.ground_truth] for s in samples if s.answer and s.retrieved_contexts]

    if not qs:
        return {}

    ds = Dataset.from_dict({
        "question": qs,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    try:
        result = ragas_evaluate(
            dataset=ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
        return dict(result)
    except Exception as exc:
        logger.warning("RAGAS evaluation failed: %s", exc)
        return {}


async def evaluate_retrieval(
    settings: Settings,
    repo: MetadataRepository,
    samples: list[EvalSample],
    knowledge_base: str,
    top_k: int = 5,
    doc_ids: list[str] | None = None,
) -> EvalReport:
    retriever = HybridRetriever(settings, repo)
    updated_samples: list[EvalSample] = []

    for sample in samples:
        results = retriever.search(sample.question, knowledge_base, doc_ids)
        sample.retrieved_contexts = [r.content for r in results[:top_k]]
        sample.source_doc_ids = [r.doc_id or "" for r in results[:top_k]]
        updated_samples.append(sample)

    ranked_lists = [s.source_doc_ids for s in updated_samples]
    truth_lists = [[s.ground_truth] for s in updated_samples]

    mrr = mean_reciprocal_rank(ranked_lists, truth_lists)
    hr = hit_rate(ranked_lists, truth_lists, k=top_k)
    p_at_k = precision_at_k(ranked_lists, truth_lists, k=top_k)
    r_at_k = recall_at_k(ranked_lists, truth_lists, k=top_k)

    metrics = [
        EvalMetric(name="MRR", value=round(mrr, 4)),
        EvalMetric(name=f"Hit@{top_k}", value=round(hr, 4)),
        EvalMetric(name=f"Precision@{top_k}", value=round(p_at_k, 4)),
        EvalMetric(name=f"Recall@{top_k}", value=round(r_at_k, 4)),
    ]

    return EvalReport(metrics=metrics, samples=updated_samples)


async def evaluate_generation(
    settings: Settings,
    repo: MetadataRepository,
    samples: list[EvalSample],
    knowledge_base: str,
    top_k: int = 5,
    doc_ids: list[str] | None = None,
) -> EvalReport:
    rag = RagService(settings, repo)
    updated_samples: list[EvalSample] = []

    for sample in samples:
        request = type("Req", (), {
            "message": sample.question,
            "knowledge_base": knowledge_base,
            "top_k": top_k,
            "doc_ids": doc_ids,
            "session_id": None,
            "history": [],
        })()
        resp = await rag.chat(request)
        sample.answer = resp.answer
        sample.retrieved_contexts = [s.content for s in resp.sources]
        sample.source_doc_ids = [s.doc_id or "" for s in resp.sources]
        updated_samples.append(sample)

    ragas_metrics = _compute_ragas_metrics(updated_samples, settings)

    metrics = [EvalMetric(name=k, value=round(v, 4)) for k, v in ragas_metrics.items()]

    return EvalReport(metrics=metrics, samples=updated_samples, detail=ragas_metrics)


async def run_evaluation(
    settings: Settings,
    repo: MetadataRepository,
    samples: list[EvalSample],
    knowledge_base: str = "default",
    top_k: int = 5,
    doc_ids: list[str] | None = None,
) -> dict[str, Any]:
    retrieval_report = await evaluate_retrieval(settings, repo, samples, knowledge_base, top_k, doc_ids)
    gen_report = await evaluate_generation(settings, repo, samples, knowledge_base, top_k, doc_ids)

    combined_metrics = retrieval_report.metrics + gen_report.metrics

    return {
        "metrics": [m.model_dump() for m in combined_metrics],
        "metrics_detail": gen_report.detail,
        "sample_count": len(samples),
    }
