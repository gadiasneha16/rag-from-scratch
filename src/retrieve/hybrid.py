from typing import List, Tuple
from src.index.bm25 import BM25Index
from src.index.vector_store import VectorStore


def rrf_fuse(bm25_ranked: List[Tuple[int, float]], dense_ranked: List[Tuple[int, float]], k: int = 60, top_k: int = 3):
    scores = {}
    for rank, (doc_idx, raw_score) in enumerate(bm25_ranked):
        if raw_score > 0:
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    for rank, (doc_idx, raw_score) in enumerate(dense_ranked):
        if raw_score > 0:
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]


class HybridRetriever:
    def __init__(self, docs: List[str]):
        self.bm25 = BM25Index(docs)
        self.vectors = VectorStore(docs)

    def retrieve(self, query: str, top_k: int = 3):
        bm25_res = self.bm25.score(query)
        dense_res = self.vectors.search(query)
        return rrf_fuse(bm25_res, dense_res, top_k=top_k)
