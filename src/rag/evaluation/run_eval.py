"""Run the eval set: python -m rag.evaluation.run_eval [--no-judge]"""
import argparse
import json
import statistics
from pathlib import Path

from rag.evaluation.metrics import hit_at_k, judge, reciprocal_rank
from rag.pipeline import RAGPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="eval/eval_set.jsonl")
    ap.add_argument("--no-judge", action="store_true", help="retrieval metrics only (no API calls)")
    args = ap.parse_args()

    rag = RAGPipeline()
    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    results = []
    for row in rows:
        if args.no_judge:
            r = rag.retrieve(row["question"], rewrite=False)
            srcs = [sc.chunk.metadata.get("source", "") + " " + sc.chunk.text for sc in r.chunks]
            res = {"question": row["question"]}
        else:
            out = rag.answer(row["question"])
            srcs = [s.get("source", "") + " " + s["text"] for s in out["sources"]]
            ctx = "\n\n".join(s["text"] for s in out["sources"])
            res = {"question": row["question"], **judge(rag.llm, row["question"], out["answer"], ctx, row["reference"])}
        res["hit@k"] = hit_at_k(srcs, row["expected_evidence"])
        res["rr"] = reciprocal_rank(srcs, row["expected_evidence"])
        results.append(res)
        print(json.dumps(res))

    def avg(key):
        vals = [r[key] for r in results if isinstance(r.get(key), (int, float))]
        return round(statistics.mean(vals), 3) if vals else None

    summary = {"n": len(results), "hit@k": avg("hit@k"), "MRR": avg("rr")}
    if not args.no_judge:
        summary |= {k: avg(k) for k in ("faithfulness", "relevance", "correctness")}
    print("\n=== SUMMARY ===\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
