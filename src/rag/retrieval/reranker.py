"""Cross-encoder re-ranker: scores (query, passage) jointly -> much more precise than bi-encoders."""
from functools import lru_cache

from sentence_transformers import CrossEncoder

from rag.models import ScoredChunk


class Reranker:
    def __init__(self, model_name: str):
        self.model = _load(model_name)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.chunk.text) for c in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [ScoredChunk(c.chunk, float(s), "rerank") for c, s in ranked]


@lru_cache(maxsize=2)
def _load(name: str) -> CrossEncoder:
    return CrossEncoder(name)
