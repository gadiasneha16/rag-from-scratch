import sys
from src.generate.grounded_qa import build_grounded_answer
from src.ingest.loader import load_documents
from src.retrieve.hybrid import HybridRetriever


def main():
    if len(sys.argv) < 2:
        print('Usage: python -m src.cli "your question here"')
        return

    query = sys.argv[1]
    chunks = load_documents("data/sample_docs")
    if not chunks:
        print("No documents found in data/sample_docs.")
        return

    retriever = HybridRetriever([c.text for c in chunks])
    ranked = retriever.retrieve(query, top_k=3)
    retrieved_chunks = [(chunks[idx], score) for idx, score in ranked]

    result = build_grounded_answer(query, retrieved_chunks)
    print("\n" + result.answer)
    if result.citations:
        print("\nSources:")
        for c in result.citations:
            print(" ", c)


if __name__ == "__main__":
    main()
