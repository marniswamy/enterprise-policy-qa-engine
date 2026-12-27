from __future__ import annotations

import re
from typing import Protocol, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Document, RetrievalHit

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.lower())


class DenseEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> Sequence[float]: ...


class SentenceTransformerEncoder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True),
            dtype=np.float32,
        )


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def score(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        pairs = [(query, document) for document in documents]
        return np.asarray(self.model.predict(pairs), dtype=np.float32).reshape(-1)


class HybridRetriever:
    """BM25 and normalized embedding retrieval combined by reciprocal-rank fusion."""

    def __init__(self, documents: Sequence[Document], encoder: DenseEncoder) -> None:
        if not documents:
            raise ValueError("At least one document chunk is required")
        self.documents = list(documents)
        self.encoder = encoder
        self.bm25 = BM25Okapi([tokenize(document.text) or [""] for document in self.documents])
        vectors = np.asarray(encoder.encode([document.text for document in self.documents]), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(self.documents):
            raise ValueError("Dense encoder must return one vector per document")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.vectors = vectors / np.maximum(norms, 1e-12)

    def bm25_search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        self._validate_top_k(top_k)
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            RetrievalHit(self.documents[int(index)], float(scores[index]), bm25_rank=rank)
            for rank, index in enumerate(order, start=1)
        ]

    def hybrid_search(self, query: str, top_k: int = 5, candidate_k: int = 40) -> list[RetrievalHit]:
        self._validate_top_k(top_k)
        if candidate_k < top_k:
            raise ValueError("candidate_k must be at least top_k")
        candidate_k = min(candidate_k, len(self.documents))
        tokens = tokenize(query)
        bm25_scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float32)
        bm25_order = np.argsort(-bm25_scores, kind="stable")
        query_vector = np.asarray(self.encoder.encode([query]), dtype=np.float32)
        if query_vector.ndim != 2 or query_vector.shape[0] != 1 or query_vector.shape[1] != self.vectors.shape[1]:
            raise ValueError("Dense encoder query vector has an incompatible shape")
        query_vector /= max(float(np.linalg.norm(query_vector[0])), 1e-12)
        dense_scores = self.vectors @ query_vector[0]
        dense_order = np.argsort(-dense_scores, kind="stable")
        bm25_ranks = {int(index): rank for rank, index in enumerate(bm25_order, start=1)}
        dense_ranks = {int(index): rank for rank, index in enumerate(dense_order, start=1)}
        candidates = set(map(int, bm25_order[:candidate_k])) | set(map(int, dense_order[:candidate_k]))
        scored = [
            (
                index,
                1.0 / (60 + bm25_ranks[index]) + 1.0 / (60 + dense_ranks[index]),
            )
            for index in candidates
        ]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [
            RetrievalHit(
                self.documents[index],
                float(score),
                bm25_rank=bm25_ranks[index],
                dense_rank=dense_ranks[index],
            )
            for index, score in scored[:top_k]
        ]

    def rerank(
        self, query: str, hits: Sequence[RetrievalHit], reranker: Reranker, top_k: int
    ) -> list[RetrievalHit]:
        self._validate_top_k(top_k)
        if not hits:
            return []
        scores = list(reranker.score(query, [hit.document.text for hit in hits]))
        if len(scores) != len(hits):
            raise ValueError("Reranker must return one score per candidate")
        ranked = sorted(
            zip(hits, scores),
            key=lambda item: (-float(item[1]), item[0].document.id),
        )
        return [
            RetrievalHit(
                hit.document,
                float(score),
                bm25_rank=hit.bm25_rank,
                dense_rank=hit.dense_rank,
                rerank_score=float(score),
            )
            for hit, score in ranked[:top_k]
        ]

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
