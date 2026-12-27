# Enterprise Policy & Document Q&A Engine

A small, runnable Python foundation for document ingestion, metadata/length EDA, hybrid BM25+dense retrieval, cross-encoder reranking, cited extractive answers, and measured retrieval evaluation.

## Quick start

Requires Python 3.10+. Install the project and its test tools:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

The first query/evaluation downloads the default Sentence Transformers embedding and cross-encoder models from Hugging Face if they are not cached. They can be changed with `--embedding-model` and `--reranker-model`. PDF extraction and EDA do not need either model.

Run the sample workflow:

```bash
policy-qa ingest data/sample_docs --output /tmp/policy-qa.jsonl
policy-qa eda data/sample_docs
policy-qa ask "How many days do employees have to submit an expense report?" --corpus data/sample_docs
policy-qa evaluate --corpus data/sample_docs --golden data/golden_qa.json --top-k 3
pytest
```

`evaluate` runs the 30 synthetic golden questions through two real retrieval paths: BM25-only baseline and hybrid dense+BM25 retrieval followed by cross-encoder reranking. It computes source-level context recall@k (whether the expected source appears in the retrieved top-k) and mean reciprocal rank from the retrieved source documents; it does not embed preset or illustrative scores. Results depend on the selected models and corpus.

## Add your own documents

Point `ingest`, `eda`, `ask --corpus`, or `evaluate --corpus` at a directory containing PDF, Markdown, or plain-text files. PDFs are extracted page-by-page with PyPDF's layout mode where available, retaining page citations and often preserving table column alignment better than default text extraction. Extraction is not OCR: scanned pages need OCR preprocessing. Complex merged cells, charts, and multi-column layouts may still need manual cleanup. Keep source documents local; this project does not upload them.

`ingest` can write normalized records as JSONL for inspection or reuse. Each record includes its source path, page, chunk, text, and any available PDF title/author/creation date. The EDA report counts missing metadata per source and reports character/word length distributions per chunk. The sample documents and golden questions are wholly synthetic and contain no proprietary source material.

## Scope and limitations

- Answers are extractive: the engine returns retrieved source passages and citations rather than generating unsupported prose with an LLM.
- Dense retrieval and reranking use pretrained Sentence Transformers models; initial model downloads require network access. No model weights are bundled.
- The golden set tests retrieval against expected source documents, not answer correctness or entailment. For a real deployment, author representative questions, relevant source IDs, and review the retrieval output; evaluate answer faithfulness separately if adding a generator.
- The metrics describe this sample/corpus/run only. A change in model, chunk size, top-k, or corpus changes the measured result.
- Metadata EDA reports missingness from source metadata. It does not infer missing values.

Golden entries in `data/golden_qa.json` contain `question`, `expected_source`, and a human-readable `reference_answer`. Add reviewed pairs using the same structure when evaluating real documents.
