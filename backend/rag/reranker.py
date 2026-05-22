from functools import lru_cache
from typing import List

from sentence_transformers import CrossEncoder

from backend.core.config import settings


@lru_cache
def get_reranker() -> CrossEncoder:
    return CrossEncoder(settings.fine_tuned_reranker_model or settings.reranker_model)


def rerank(job_description: str, candidates: List[dict], limit: int = 10) -> List[dict]:
    pairs = []
    for candidate in candidates:
        evidence = "\n".join(chunk["text"] for chunk in candidate.get("chunks", [])[:4])
        pairs.append((job_description, evidence))
    if not pairs:
        return []
    scores = get_reranker().predict(pairs)
    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)
    return sorted(candidates, key=lambda item: item["rerank_score"], reverse=True)[:limit]
