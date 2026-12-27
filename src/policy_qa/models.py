from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    source: str
    text: str
    page: int | None = None
    chunk: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Document":
        return cls(
            id=str(value["id"]),
            source=str(value["source"]),
            text=str(value["text"]),
            page=value.get("page"),
            chunk=int(value.get("chunk", 0)),
            metadata=dict(value.get("metadata") or {}),
        )


@dataclass(frozen=True)
class RetrievalHit:
    document: Document
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None
