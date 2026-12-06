"""Query transformation: rewrite a user question into several search queries.

Improves recall for vague, conversational or multi-part questions (multi-query retrieval).
"""
import json
import re

from rag.generation.llm import LLM

SYSTEM = (
    "You rewrite user questions into search queries for a document retrieval system. "
    "Return ONLY a JSON array of 3 short, diverse queries: one faithful rephrasing, one using "
    "likely domain keywords, and one decomposing the question if it has multiple parts."
)


def rewrite_query(llm: LLM, question: str, history: list[dict] | None = None) -> list[str]:
    ctx = ""
    if history:
        ctx = "Conversation so far:\n" + "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:]) + "\n\n"
    try:
        raw = llm.complete(SYSTEM, f"{ctx}Question: {question}", max_tokens=2000, effort="low")
        queries = json.loads(re.search(r"\[.*\]", raw, re.S).group(0))
        queries = [q for q in queries if isinstance(q, str) and q.strip()]
    except Exception:
        queries = []
    # original question always included, de-duplicated, order preserved
    return list(dict.fromkeys([question, *queries]))[:4]
