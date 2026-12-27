from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from policy_qa.evaluation import evaluate_retrieval, load_golden
from policy_qa.ingest import eda_report, ingest_path, read_jsonl, write_jsonl
from policy_qa.models import Document
from policy_qa.qa import answer_query
from policy_qa.retrieval import HybridRetriever

ROOT = Path(__file__).parents[1]


class TinyEncoder:
    def encode(self, texts):
        vectors = []
        for text in texts:
            words = set(text.lower().split())
            vectors.append([float(word in words) for word in ("expense", "travel", "security", "retention", "remote", "service")])
        return np.asarray(vectors, dtype=np.float32)


class LexicalReranker:
    def score(self, query, documents):
        terms = set(query.lower().split())
        return [sum(term in set(document.lower().split()) for term in terms) for document in documents]


def test_ingest_eda_and_jsonl_round_trip(tmp_path):
    source = tmp_path / "policy.md"
    source.write_text("# Policy\nSubmit reports within 30 days.\n", encoding="utf-8")
    docs = ingest_path(tmp_path, max_words=5, overlap_words=1)
    assert len(docs) == 2
    assert docs[0].source == "policy.md"
    assert docs[0].metadata == {}
    report = eda_report(docs)
    assert report["document_chunks"] == 2
    assert report["sources"] == 1
    assert report["missing_metadata"]["author"] == 1
    assert "\n" in docs[0].text
    output = tmp_path / "records.jsonl"
    write_jsonl(docs, output)
    assert read_jsonl(output) == docs


def test_ingest_rejects_invalid_chunk_configuration(tmp_path):
    (tmp_path / "doc.txt").write_text("text", encoding="utf-8")
    with pytest.raises(ValueError, match="max_words"):
        ingest_path(tmp_path, max_words=5, overlap_words=5)


def test_answer_has_source_citations_and_evaluation_uses_retrieval():
    docs = [
        Document("expense#c1", "expense.md", "Expense reports are due within 30 days."),
        Document("travel#c1", "travel.md", "Book business travel at least 14 days ahead."),
    ]
    retriever = HybridRetriever(docs, TinyEncoder())
    reranker = LexicalReranker()
    response = answer_query("When are expense reports due?", retriever, reranker, top_k=1)
    assert response["citations"][0]["source"] == "expense.md"
    assert "30 days" in response["answer"]

    questions = [
        {"question": "When are expense reports due?", "expected_source": "expense.md", "reference_answer": "30 days"},
        {"question": "How far ahead is travel booked?", "expected_source": "travel.md", "reference_answer": "14 days"},
    ]
    report = evaluate_retrieval(questions, retriever, reranker, top_k=1, candidate_k=2)
    assert report["baseline_bm25"]["questions"] == 2
    assert report["hybrid_plus_reranker"]["context_recall_at_k"] == 1.0
    assert report["top_k"] == 1


def test_golden_set_has_thirty_reviewable_pairs():
    golden = load_golden(ROOT / "data/golden_qa.json")
    assert len(golden) == 30
    assert all(item["reference_answer"] and item["expected_source"] for item in golden)


def test_malformed_golden_set_is_reported(tmp_path):
    golden_path = tmp_path / "invalid.json"
    golden_path.write_text(json.dumps([{"question": "missing fields"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="Golden entry"):
        load_golden(golden_path)
