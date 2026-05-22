import argparse
import asyncio
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agents.workflow import evaluate_candidates
from backend.rag import sqlite_store
from backend.rag.reranker import rerank


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", default="Senior Python data engineer with PySpark, SQL, AWS, APIs, and data pipeline experience.")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--full", action="store_true", help="Include cross-encoder reranking and LLM agent evaluation.")
    args = parser.parse_args()

    start = time.perf_counter()
    candidates = sqlite_store.hybrid_retrieve(args.job, filters={}, limit=args.limit)
    retrieval_seconds = time.perf_counter() - start
    print(f"retrieval_candidates={len(candidates)}")
    print(f"retrieval_seconds={retrieval_seconds:.3f}")
    print(f"retrieval_candidates_per_second={len(candidates) / retrieval_seconds if retrieval_seconds else 0:.2f}")

    if not args.full:
        return

    full_start = time.perf_counter()
    reranked = rerank(args.job, candidates, limit=min(args.limit, 5))
    evaluated = await evaluate_candidates(args.job, reranked)
    full_seconds = time.perf_counter() - full_start
    print(f"full_candidates={len(evaluated)}")
    print(f"full_seconds={full_seconds:.3f}")
    print(f"full_candidates_per_second={len(evaluated) / full_seconds if full_seconds else 0:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
