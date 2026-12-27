import hashlib
import numpy as np
from typing import List, Tuple
from src.index.bm25 import tokenize


def simple_embed(text: str, dim: int = 256) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in tokenize(text):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


class VectorStore:
    def __init__(self, docs: List[str], dim: int = 256):
        self.dim = dim
        self.matrix = np.vstack([simple_embed(d, dim) for d in docs]) if docs else np.zeros((0, dim), dtype=np.float32)

    def search(self, query: str) -> List[Tuple[int, float]]:
        if self.matrix.shape[0] == 0:
            return []
        q_vec = simple_embed(query, self.dim)
        sims = self.matrix @ q_vec
        ranked = [(i, float(sims[i])) for i in range(len(sims))]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked
