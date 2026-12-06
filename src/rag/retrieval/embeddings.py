"""Embedding model wrapper (local sentence-transformers; no API cost)."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

# BGE models expect this instruction prefix on *queries* (not documents).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = _load(model_name)
        self.is_bge = "bge" in model_name.lower()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=len(texts) > 64).tolist()

    def embed_query(self, text: str) -> list[float]:
        q = BGE_QUERY_PREFIX + text if self.is_bge else text
        return self.model.encode([q], normalize_embeddings=True)[0].tolist()


@lru_cache(maxsize=4)
def _load(name: str) -> SentenceTransformer:
    return SentenceTransformer(name)
