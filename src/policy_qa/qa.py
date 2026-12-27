from __future__ import annotations

from typing import Sequence

from .models import RetrievalHit
from .retrieval import HybridRetriever, Reranker


def answer_query(
    query: str,
    retriever: HybridRetriever,
    reranker: Reranker,
    *,
    top_k: int = 3,
    candidate_k: int = 40,
) -> dict[str, object]:
    candidates = retriever.hybrid_search(query, top_k=max(top_k, candidate_k), candidate_k=max(top_k, candidate_k))
    hits = retriever.rerank(query, candidates, reranker, top_k)
    citations = [
        {
            "source": hit.document.source,
            "page": hit.document.page,
            "chunk": hit.document.chunk,
            "document_id": hit.document.id,
        }
        for hit in hits
    ]
    return {
        "question": query,
        "answer": "\n\n".join(hit.document.text for hit in hits),
        "citations": citations,
    }
