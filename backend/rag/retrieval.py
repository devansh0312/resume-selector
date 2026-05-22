from collections import defaultdict
from typing import Any, Dict, List

from rank_bm25 import BM25Okapi

from backend.rag.embeddings import embed_query
from backend.rag.vector_store import db


def _metadata_clause(filters: Dict[str, Any]) -> tuple[str, list[Any]]:
    clauses = ["c.is_rejected = false"]
    params: list[Any] = []
    if filters.get("min_experience") is not None:
        clauses.append("c.years_experience >= %s")
        params.append(filters["min_experience"])
    if filters.get("education"):
        clauses.append("coalesce(c.education, '') ilike %s")
        params.append(f"%{filters['education']}%")
    if filters.get("role_category"):
        clauses.append("c.role_category = %s")
        params.append(filters["role_category"])
    return " and ".join(clauses), params


def semantic_search(job_description: str, filters: Dict[str, Any], limit: int = 50) -> List[dict]:
    vector = embed_query(job_description)
    clause, params = _metadata_clause(filters)
    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select c.candidate_id, c.skills, c.years_experience, c.role_category,
                   rc.section, rc.chunk_text, 1 - (e.embedding <=> %s::vector) as score
            from embeddings e
            join resume_chunks rc on rc.chunk_id = e.chunk_id
            join candidates c on c.candidate_id = rc.candidate_id
            where {clause}
            order by e.embedding <=> %s::vector
            limit %s
            """,
            [vector, *params, vector, limit],
        )
        return list(cur.fetchall())


def keyword_search(job_description: str, filters: Dict[str, Any], limit: int = 100) -> List[dict]:
    clause, params = _metadata_clause(filters)
    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
            select c.candidate_id, c.skills, c.years_experience, c.role_category, rc.section, rc.chunk_text
            from resume_chunks rc
            join candidates c on c.candidate_id = rc.candidate_id
            where {clause}
            limit %s
            """,
            [*params, limit],
        )
        rows = list(cur.fetchall())
    tokenized = [row["chunk_text"].lower().split() for row in rows]
    if not tokenized:
        return []
    bm25 = BM25Okapi(tokenized)
    scores = bm25.get_scores(job_description.lower().split())
    for row, score in zip(rows, scores):
        row["score"] = float(score)
    return sorted(rows, key=lambda item: item["score"], reverse=True)[:limit]


def hybrid_retrieve(job_description: str, filters: Dict[str, Any], limit: int = 20) -> List[dict]:
    sem = semantic_search(job_description, filters, limit=limit * 3)
    key = keyword_search(job_description, filters, limit=limit * 5)
    scores: dict[str, dict] = defaultdict(lambda: {"semantic": 0.0, "keyword": 0.0, "chunks": []})
    for row in sem:
        item = scores[row["candidate_id"]]
        item.update({k: row.get(k) for k in ["candidate_id", "skills", "years_experience", "role_category"]})
        item["semantic"] = max(item["semantic"], float(row["score"]))
        item["chunks"].append({"section": row["section"], "text": row["chunk_text"], "score": row["score"]})
    max_keyword = max([row.get("score", 0.0) for row in key], default=1.0) or 1.0
    for row in key:
        item = scores[row["candidate_id"]]
        item.update({k: row.get(k) for k in ["candidate_id", "skills", "years_experience", "role_category"]})
        item["keyword"] = max(item["keyword"], float(row["score"]) / max_keyword)
        item["chunks"].append({"section": row["section"], "text": row["chunk_text"], "score": row["score"]})
    ranked = []
    for candidate in scores.values():
        candidate["retrieval_score"] = round(0.7 * candidate["semantic"] + 0.3 * candidate["keyword"], 4)
        ranked.append(candidate)
    return sorted(ranked, key=lambda item: item["retrieval_score"], reverse=True)[:limit]


from psycopg.rows import dict_row  # noqa: E402
