from src.generate.grounded_qa import build_grounded_answer
from src.ingest.loader import load_documents
from src.retrieve.hybrid import HybridRetriever

CASES = [
    ("How does WAL handle crash recovery?", "notes.md", False),
    ("What happens during SSTable compaction?", "notes.md", False),
    ("What is the company's refund policy for Mars flights?", "", True),
]


def main():
    chunks = load_documents("data/sample_docs")
    retriever = HybridRetriever([c.text for c in chunks])

    hits = 0
    for query, expected_source, should_abstain in CASES:
        ranked = retriever.retrieve(query, top_k=3)
        retrieved = [(chunks[idx], score) for idx, score in ranked]
        res = build_grounded_answer(query, retrieved)

        if should_abstain:
            ok = res.abstained
        else:
            ok = (not res.abstained) and any(expected_source in c.source for c, _ in retrieved)

        hits += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {query} -> abstained={res.abstained}")

    print(f"\nScore: {hits}/{len(CASES)}")


if __name__ == "__main__":
    main()
