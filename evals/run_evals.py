"""Offline Evaluation Suite for NexusOps Hybrid RAG Retrieval (Hit@K & MRR).

Run from repo root:
    python evals/run_evals.py
"""

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.knowledge.kb_ingestion import DeterministicHashEmbeddings, hybrid_kb_search


def run_retrieval_eval(top_k: int = 3) -> dict:
    golden_path = Path(__file__).resolve().parent / "golden_kb_eval.json"
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    docs_dir = ROOT / "data" / "kb_docs"

    hits = 0
    reciprocal_ranks = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        chroma_dir = Path(tmp_dir) / "eval_chroma"
        emb = DeterministicHashEmbeddings()

        print(f"Running Hybrid RAG Retrieval Eval ({len(cases)} cases, top_k={top_k})...\n")
        for idx, case in enumerate(cases, start=1):
            results = hybrid_kb_search(
                query=case["query"],
                top_k=top_k,
                docs_dir=docs_dir,
                chroma_path=chroma_dir,
                embedding_fn=emb,
            )
            retrieved_files = [Path(r.get("local_path", "").split("#")[0]).name for r in results]
            expected = case["expected_file"]

            if expected in retrieved_files:
                rank = retrieved_files.index(expected) + 1
                hits += 1
                reciprocal_ranks.append(1.0 / rank)
                status = f"PASS (rank {rank})"
            else:
                reciprocal_ranks.append(0.0)
                status = f"MISS (got {retrieved_files})"

            print(f"  [{idx:02d}] {status:22s} | {case['query'][:55]}")

    hit_rate = hits / len(cases) if cases else 0.0
    mrr = sum(reciprocal_ranks) / len(cases) if cases else 0.0

    summary = {
        "total_cases": len(cases),
        "hits": hits,
        "hit_rate_at_k": round(hit_rate, 4),
        "mrr": round(mrr, 4),
        "top_k": top_k,
    }
    print("\n--- Retrieval Eval Summary ---")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_retrieval_eval(top_k=3)
