from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .models import Document, RetrievalHit
from .retrieval import HybridRetriever, Reranker


def load_golden(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8") as handle:
        entries = json.load(handle)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Golden set must be a non-empty JSON array")
    required = {"question", "expected_source", "reference_answer"}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not required.issubset(entry):
            raise ValueError(f"Golden entry {index + 1} must include {sorted(required)}")
    return entries


def _metrics(results: Sequence[Sequence[RetrievalHit]], questions: Sequence[dict[str, str]], top_k: int) -> dict[str, Any]:
    recalls = []
    reciprocal_ranks = []
    for hits, question in zip(results, questions):
        expected = question["expected_source"]
        rank = next((position for position, hit in enumerate(hits[:top_k], start=1) if hit.document.source == expected), None)
        recalls.append(float(rank is not None))
        reciprocal_ranks.append(1.0 / rank if rank is not None else 0.0)
    return {
        "context_recall_at_k": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "mean_reciprocal_rank_at_k": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4) if reciprocal_ranks else 0.0,
        "questions": len(questions),
    }


def evaluate_retrieval(
    questions: Sequence[dict[str, str]],
    retriever: HybridRetriever,
    reranker: Reranker,
    *,
    top_k: int = 3,
    candidate_k: int = 40,
) -> dict[str, Any]:
    baseline = [retriever.bm25_search(item["question"], top_k=top_k) for item in questions]
    improved = []
    for item in questions:
        candidates = retriever.hybrid_search(
            item["question"], top_k=max(top_k, candidate_k), candidate_k=max(top_k, candidate_k)
        )
        improved.append(retriever.rerank(item["question"], candidates, reranker, top_k))
    return {
        "baseline_bm25": _metrics(baseline, questions, top_k),
        "hybrid_plus_reranker": _metrics(improved, questions, top_k),
        "top_k": top_k,
        "candidate_k": max(top_k, candidate_k),
    }
