import re
from rank_bm25 import BM25Okapi
from .data import build_corpus


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    def __init__(self, dataset):
        self.passages = build_corpus(dataset)          # passage id == list index
        self.bm25 = BM25Okapi([tokenize(p["title"] + " " + p["text"]) for p in self.passages])

    def retrieve(self, query, k=5):
        scores = self.bm25.get_scores(tokenize(query))
        return [self.passages[i] for i in scores.argsort()[::-1][:k]]

    def retrieve_multi(self, queries, k=5, k_each=20, rrf_k=60):
        """Run several queries and merge the rankings with Reciprocal Rank Fusion."""
        fused = {}
        for q in dict.fromkeys(queries):
            for rank, p in enumerate(self.retrieve(q, k_each), 1):
                fused[p["id"]] = fused.get(p["id"], 0.0) + 1.0 / (rrf_k + rank)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.passages[i] for i in best]


def dedupe(passages):
    return list({p["id"]: p for p in passages}.values())
