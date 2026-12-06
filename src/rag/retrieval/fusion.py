"""Reciprocal Rank Fusion: merges ranked lists without needing comparable scores.

score(d) = sum over lists of 1 / (k + rank_d)
"""
from rag.models import ScoredChunk


def reciprocal_rank_fusion(result_lists: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    scores: dict[str, float] = {}
    by_id: dict[str, ScoredChunk] = {}
    for results in result_lists:
        for rank, sc in enumerate(results, start=1):
            scores[sc.chunk.id] = scores.get(sc.chunk.id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(sc.chunk.id, sc)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [ScoredChunk(by_id[i].chunk, scores[i], "rrf") for i in ranked]
