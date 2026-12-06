"""End-to-end RAG pipeline.

Indexing:  load -> chunk -> embed -> store (Chroma) + BM25 index
Querying:  rewrite -> hybrid retrieve (dense + BM25) -> RRF fuse -> cross-encoder rerank
           -> build grounded prompt -> Claude (streamed) -> answer + citations
"""
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from rag.config import Settings, settings as default_settings
from rag.generation.llm import LLM, make_llm
from rag.generation.prompts import SYSTEM_PROMPT, build_prompt
from rag.generation.query_transform import rewrite_query
from rag.ingestion.chunker import chunk_documents
from rag.ingestion.loaders import load_directory, load_file
from rag.models import ScoredChunk
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.embeddings import Embedder
from rag.retrieval.fusion import reciprocal_rank_fusion
from rag.retrieval.reranker import Reranker
from rag.retrieval.vector_store import VectorStore

log = logging.getLogger("rag")


@dataclass
class RetrievalResult:
    queries: list[str]
    chunks: list[ScoredChunk]
    timings: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, cfg: Settings = default_settings):
        self.cfg = cfg
        self.embedder = Embedder(cfg.embed_model)
        self.store = VectorStore(str(cfg.storage_dir), cfg.collection, self.embedder)
        self.reranker = Reranker(cfg.rerank_model) if cfg.use_reranker else None
        self._llm: LLM | None = None
        self._bm25 = BM25Index(self.store.all_chunks())

    @property
    def llm(self) -> LLM:  # lazy: indexing/retrieval work without API credentials
        if self._llm is None:
            self._llm = make_llm(self.cfg)
        return self._llm

    # ---------------- Indexing ----------------
    def ingest(self, path: str | Path) -> int:
        path = Path(path)
        docs = load_directory(path) if path.is_dir() else load_file(path)
        chunks = chunk_documents(docs, self.cfg.chunk_size, self.cfg.chunk_overlap)
        self.store.add(chunks)
        self._bm25 = BM25Index(self.store.all_chunks())
        log.info("Ingested %d docs -> %d chunks", len(docs), len(chunks))
        return len(chunks)

    def reset(self) -> None:
        self.store.reset()
        self._bm25 = BM25Index([])

    # ---------------- Retrieval ----------------
    def retrieve(self, question: str, history: list[dict] | None = None, rewrite: bool | None = None) -> RetrievalResult:
        t, timings = time.perf_counter(), {}
        rewrite = self.cfg.use_query_rewrite if rewrite is None else rewrite
        queries = rewrite_query(self.llm, question, history) if rewrite else [question]
        timings["rewrite_ms"] = round((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        lists = []
        for q in queries:
            lists.append(self.store.search(q, self.cfg.candidate_k))
            lists.append(self._bm25.search(q, self.cfg.candidate_k))
        fused = reciprocal_rank_fusion(lists, self.cfg.rrf_k)
        timings["retrieve_ms"] = round((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        if self.reranker:
            final = self.reranker.rerank(question, fused[: self.cfg.candidate_k], self.cfg.top_k)
        else:
            final = fused[: self.cfg.top_k]
        timings["rerank_ms"] = round((time.perf_counter() - t) * 1000)
        return RetrievalResult(queries, final, timings)

    # ---------------- Generation ----------------
    def stream_answer(self, question: str, retrieval: RetrievalResult, history: list[dict] | None = None) -> Iterator[str]:
        if not retrieval.chunks:
            yield "No documents are indexed yet. Ingest some documents first."
            return
        yield from self.llm.stream(SYSTEM_PROMPT, build_prompt(question, retrieval.chunks, history))

    def answer(self, question: str, history: list[dict] | None = None, rewrite: bool | None = None) -> dict:
        r = self.retrieve(question, history, rewrite)
        t = time.perf_counter()
        text = "".join(self.stream_answer(question, r, history))
        r.timings["generate_ms"] = round((time.perf_counter() - t) * 1000)
        return {
            "answer": text,
            "queries": r.queries,
            "sources": [
                {"id": i, "text": sc.chunk.text, "score": round(sc.score, 4), **sc.chunk.metadata}
                for i, sc in enumerate(r.chunks, start=1)
            ],
            "timings": r.timings,
        }
