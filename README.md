# RAG from Scratch (Hybrid BM25 + Dense Vector + RRF)

A lightweight, framework-free Retrieval-Augmented Generation (RAG) engine built in Python from scratch.

## Features
- **Ingestion & Chunking:** Loads `.txt`, `.md`, and `.pdf` (`pypdf`) files with overlap chunking and citation metadata.
- **Lexical Search (BM25):** Custom inverted-index BM25 with stopword filtering.
- **Dense Retrieval:** NumPy-based normalized vector store with cosine similarity.
- **Hybrid Fusion (RRF):** Reciprocal Rank Fusion with zero-score filtering.
- **Grounded QA & Abstention:** Inline `[C1]`/`[C2]` citations and abstention gate when evidence is missing.
- **Evaluation Harness:** Built-in eval script checking retrieval accuracy and abstention.

## Quick Start
```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt

python -m src.cli "How does WAL handle crash recovery?"
python -m src.eval.run_eval
