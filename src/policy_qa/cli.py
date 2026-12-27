from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .evaluation import evaluate_retrieval, load_golden
from .ingest import eda_report, ingest_path, read_jsonl, write_jsonl
from .models import Document
from .qa import answer_query
from .retrieval import CrossEncoderReranker, HybridRetriever, SentenceTransformerEncoder


def _documents(corpus: str) -> list[Document]:
    path = Path(corpus)
    return read_jsonl(path) if path.is_file() and path.suffix.lower() == ".jsonl" else ingest_path(path)


def _models(embedding_model: str, reranker_model: str):
    return SentenceTransformerEncoder(embedding_model), CrossEncoderReranker(reranker_model)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="policy-qa", description="Ingest, search, answer, and evaluate policy documents.")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="Extract supported files into chunked JSONL")
    ingest.add_argument("input", help="PDF, Markdown, text file, or directory")
    ingest.add_argument("--output", required=True, help="Destination JSONL file")

    eda = commands.add_parser("eda", help="Report length and missing-metadata statistics")
    eda.add_argument("corpus", help="Input file/directory or normalized JSONL corpus")

    ask = commands.add_parser("ask", help="Retrieve and cite source passages for a question")
    ask.add_argument("question")
    ask.add_argument("--corpus", required=True)
    ask.add_argument("--top-k", type=int, default=3)
    ask.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ask.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")

    evaluate = commands.add_parser("evaluate", help="Measure BM25 baseline vs hybrid plus reranker")
    evaluate.add_argument("--corpus", required=True)
    evaluate.add_argument("--golden", default="data/golden_qa.json")
    evaluate.add_argument("--top-k", type=int, default=3)
    evaluate.add_argument("--candidate-k", type=int, default=40)
    evaluate.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    evaluate.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "ingest":
            documents = ingest_path(args.input)
            write_jsonl(documents, args.output)
            print(json.dumps({"written_chunks": len(documents), "output": args.output}, indent=2))
        elif args.command == "eda":
            print(json.dumps(eda_report(_documents(args.corpus)), indent=2))
        else:
            documents = _documents(args.corpus)
            encoder, reranker = _models(args.embedding_model, args.reranker_model)
            retriever = HybridRetriever(documents, encoder)
            if args.command == "ask":
                print(json.dumps(answer_query(args.question, retriever, reranker, top_k=args.top_k), indent=2))
            else:
                report = evaluate_retrieval(
                    load_golden(args.golden),
                    retriever,
                    reranker,
                    top_k=args.top_k,
                    candidate_k=args.candidate_k,
                )
                print(json.dumps(report, indent=2))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
