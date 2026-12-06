"""Prompt construction for grounded, cited answers."""
from rag.models import ScoredChunk

SYSTEM_PROMPT = """You are a precise assistant that answers questions using ONLY the provided context.

Rules:
- Ground every claim in the context. Cite sources inline as [1], [2] matching the context numbers.
- If the context does not contain the answer, say "I don't have enough information in the provided documents to answer that." Do not use outside knowledge.
- Be concise and well-structured. Use bullet points for lists."""


def format_context(chunks: list[ScoredChunk]) -> str:
    blocks = []
    for i, sc in enumerate(chunks, start=1):
        m = sc.chunk.metadata
        loc = m.get("source", "unknown") + (f", page {m['page']}" if m.get("page") else "")
        blocks.append(f"<source id=\"{i}\" location=\"{loc}\">\n{sc.chunk.text}\n</source>")
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[ScoredChunk], history: list[dict] | None = None) -> str:
    hist = ""
    if history:
        hist = "<conversation>\n" + "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:]) + "\n</conversation>\n\n"
    return f"<context>\n{format_context(chunks)}\n</context>\n\n{hist}Question: {question}"
