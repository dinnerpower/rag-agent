from __future__ import annotations


def mean_reciprocal_rank(ranked_lists: list[list[str]], ground_truth: list[list[str]]) -> float:
    if not ranked_lists or len(ranked_lists) != len(ground_truth):
        return 0.0
    total = 0.0
    for ranks, truth in zip(ranked_lists, ground_truth):
        truth_set = set(truth)
        for i, doc_id in enumerate(ranks):
            if doc_id in truth_set:
                total += 1.0 / (i + 1)
                break
    return total / len(ranked_lists)


def hit_rate(ranked_lists: list[list[str]], ground_truth: list[list[str]], k: int = 5) -> float:
    if not ranked_lists or len(ranked_lists) != len(ground_truth):
        return 0.0
    hits = 0
    for ranks, truth in zip(ranked_lists, ground_truth):
        truth_set = set(truth)
        if any(doc_id in truth_set for doc_id in ranks[:k]):
            hits += 1
    return hits / len(ranked_lists)


def precision_at_k(ranked_lists: list[list[str]], ground_truth: list[list[str]], k: int = 5) -> float:
    if not ranked_lists or len(ranked_lists) != len(ground_truth):
        return 0.0
    total = 0.0
    for ranks, truth in zip(ranked_lists, ground_truth):
        truth_set = set(truth)
        if not ranks[:k]:
            continue
        relevant = sum(1 for doc_id in ranks[:k] if doc_id in truth_set)
        total += relevant / min(k, len(ranks[:k]))
    return total / len(ranked_lists)


def recall_at_k(ranked_lists: list[list[str]], ground_truth: list[list[str]], k: int = 5) -> float:
    if not ranked_lists or len(ranked_lists) != len(ground_truth):
        return 0.0
    total = 0.0
    for ranks, truth in zip(ranked_lists, ground_truth):
        truth_set = set(truth)
        if not truth_set:
            continue
        relevant = sum(1 for doc_id in ranks[:k] if doc_id in truth_set)
        total += relevant / len(truth_set)
    return total / len(ranked_lists)
