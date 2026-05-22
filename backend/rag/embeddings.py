from functools import lru_cache
from typing import List

from sentence_transformers import SentenceTransformer

from backend.core.config import settings


@lru_cache
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(settings.job_resume_embedding_model or settings.embedding_model)


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    return get_embedding_model().encode(texts, normalize_embeddings=True).tolist()


def embed_query(text: str) -> List[float]:
    return embed_texts([text])[0]
