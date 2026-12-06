"""Unit tests for components that don't need models or API calls."""
from rag.evaluation.metrics import hit_at_k, reciprocal_rank
from rag.generation.prompts import build_prompt
from rag.ingestion.chunker import chunk_documents, n_tokens
from rag.models import Chunk, Document, ScoredChunk
from rag.retrieval.bm25 import BM25Index
from rag.retrieval.fusion import reciprocal_rank_fusion


def test_chunker_respects_size_and_is_deterministic():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 120 for i in range(10))
    doc = Document(text, {"source": "x.md", "path": "x.md"})
    a = chunk_documents([doc], size=200, overlap=30)
    b = chunk_documents([doc], size=200, overlap=30)
    assert len(a) > 1
    assert all(n_tokens(c.text) <= 260 for c in a)
    assert [c.id for c in a] == [c.id for c in b]
    assert a[0].metadata["source"] == "x.md"


def test_bm25_finds_exact_keyword():
    chunks = [Chunk("1", "Meals are reimbursed up to $75 per day"), Chunk("2", "Laptops use disk encryption")]
    res = BM25Index(chunks).search("encryption laptops", 2)
    assert res[0].chunk.id == "2"


def test_rrf_rewards_agreement():
    a, b, c = (Chunk(i, i) for i in "abc")
    l1 = [ScoredChunk(a, 1), ScoredChunk(b, 1)]
    l2 = [ScoredChunk(b, 1), ScoredChunk(c, 1)]
    fused = reciprocal_rank_fusion([l1, l2])
    assert fused[0].chunk.id == "b"


def test_prompt_numbers_sources():
    p = build_prompt("q?", [ScoredChunk(Chunk("1", "alpha", {"source": "a.pdf", "page": 3}), 1.0)])
    assert 'id="1"' in p and "page 3" in p and "alpha" in p


def test_retrieval_metrics():
    srcs = ["nothing", "the answer is here"]
    assert hit_at_k(srcs, "answer") == 1.0
    assert reciprocal_rank(srcs, "answer") == 0.5
    assert reciprocal_rank(srcs, "missing") == 0.0
