from dataclasses import dataclass
from typing import List, Tuple
from src.index.bm25 import tokenize
from src.ingest.chunker import Chunk


@dataclass
class AnswerResult:
    answer: str
    abstained: bool
    citations: List[str]


def build_grounded_answer(
    query: str,
    retrieved: List[Tuple[Chunk, float]],
    min_score: float = 0.015,
) -> AnswerResult:
    if not retrieved or retrieved[0][1] < min_score:
        return AnswerResult(
            answer="Not enough information in the indexed documents.",
            abstained=True,
            citations=[],
        )

    q_terms = set(tokenize(query))
    top_terms = set(tokenize(retrieved[0][0].text))
    if q_terms and not (q_terms & top_terms):
        return AnswerResult(
            answer="Not enough information in the indexed documents.",
            abstained=True,
            citations=[],
        )

    lines = []
    citations = []
    for rank, (chunk, score) in enumerate(retrieved, start=1):
        tag = f"C{rank}"
        citations.append(f"[{tag}] {chunk.chunk_id}")
        snippet = " ".join(chunk.text.split())
        lines.append(f"- [{tag}] {snippet[:260]}{'...' if len(snippet) > 260 else ''}")

    header = f"Grounded summary for \"{query}\" (extractive baseline):"
    return AnswerResult(
        answer=header + "\n" + "\n".join(lines),
        abstained=False,
        citations=citations,
    )
