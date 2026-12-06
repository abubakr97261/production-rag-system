"""Sparse keyword retrieval (BM25). Catches exact terms, IDs and names that embeddings miss."""
import re

from rank_bm25 import BM25Plus

from rag.models import Chunk, ScoredChunk

_STOP = set("a an the of to in on for and or is are was were be by with as at from that this it".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Plus([tokenize(c.text) for c in chunks]) if chunks else None

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [ScoredChunk(self.chunks[i], float(scores[i]), "sparse") for i in top if scores[i] > 0]
