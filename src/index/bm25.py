import math
import re
from collections import Counter
from typing import List, Tuple

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "to",
    "what", "when", "where", "which", "who", "why", "with",
}


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(text) if t.lower() not in STOPWORDS]


class BM25Index:
    def __init__(self, docs: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs_tokens = [tokenize(d) for d in docs]
        self.n = len(self.docs_tokens)
        self.avgdl = (sum(len(t) for t in self.docs_tokens) / self.n) if self.n else 0.0
        self.doc_freqs: Counter = Counter()
        self.term_counts: List[Counter] = []

        for tokens in self.docs_tokens:
            counts = Counter(tokens)
            self.term_counts.append(counts)
            for term in counts:
                self.doc_freqs[term] += 1

    def score(self, query: str) -> List[Tuple[int, float]]:
        q_tokens = tokenize(query)
        scores = []
        for idx, counts in enumerate(self.term_counts):
            dl = len(self.docs_tokens[idx])
            s = 0.0
            for term in q_tokens:
                if term not in counts:
                    continue
                df = self.doc_freqs[term]
                idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
                tf = counts[term]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / (self.avgdl or 1.0)))
                s += idf * (tf * (self.k1 + 1.0) / denom)
            scores.append((idx, s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores
