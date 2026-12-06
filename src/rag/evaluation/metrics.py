"""Evaluation: retrieval metrics (Hit@k, MRR) + LLM-as-judge generation metrics."""
import json
import re

from rag.generation.llm import LLM


def hit_at_k(retrieved_sources: list[str], expected: str) -> float:
    return float(any(expected.lower() in s.lower() for s in retrieved_sources))


def reciprocal_rank(retrieved_sources: list[str], expected: str) -> float:
    for i, s in enumerate(retrieved_sources, start=1):
        if expected.lower() in s.lower():
            return 1.0 / i
    return 0.0


JUDGE_SYSTEM = """You grade a RAG system's answer. Return ONLY JSON:
{"faithfulness": 1-5, "relevance": 1-5, "correctness": 1-5, "reason": "<one sentence>"}
faithfulness = every claim is supported by the context (no hallucination).
relevance = the answer addresses the question.
correctness = the answer agrees with the reference answer."""


def judge(llm: LLM, question: str, answer: str, context: str, reference: str) -> dict:
    prompt = f"<question>{question}</question>\n<reference>{reference}</reference>\n<context>{context}</context>\n<answer>{answer}</answer>"
    raw = llm.complete(JUDGE_SYSTEM, prompt, max_tokens=2000, effort="low")
    try:
        return json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except Exception:
        return {"faithfulness": None, "relevance": None, "correctness": None, "reason": "unparseable"}
