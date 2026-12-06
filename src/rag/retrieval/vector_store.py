"""Dense retrieval over a persistent ChromaDB collection (cosine similarity, HNSW index)."""
import chromadb

from rag.models import Chunk, ScoredChunk
from rag.retrieval.embeddings import Embedder


class VectorStore:
    def __init__(self, path: str, collection: str, embedder: Embedder):
        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        self.embedder = embedder

    def add(self, chunks: list[Chunk], batch: int = 128) -> None:
        for i in range(0, len(chunks), batch):
            b = chunks[i : i + batch]
            self.col.upsert(
                ids=[c.id for c in b],
                documents=[c.text for c in b],
                embeddings=self.embedder.embed_documents([c.text for c in b]),
                metadatas=[{k: v for k, v in c.metadata.items() if v is not None} for c in b],
            )

    def search(self, query: str, k: int, where: dict | None = None) -> list[ScoredChunk]:
        if self.count() == 0:
            return []
        res = self.col.query(query_embeddings=[self.embedder.embed_query(query)], n_results=min(k, self.count()), where=where)
        return [
            ScoredChunk(Chunk(id=i, text=d, metadata=m or {}), score=1 - dist, source="dense")
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def all_chunks(self) -> list[Chunk]:
        data = self.col.get(include=["documents", "metadatas"])
        return [Chunk(id=i, text=d, metadata=m or {}) for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])]

    def count(self) -> int:
        return self.col.count()

    def reset(self) -> None:
        name = self.col.name
        self.client.delete_collection(name)
        self.col = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
