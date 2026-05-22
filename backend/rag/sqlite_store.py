import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from backend.core.config import settings
from backend.core.config import PROJECT_ROOT
from backend.rag.chunking import ResumeChunk


def _path() -> Path:
    path = Path(settings.sqlite_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_path())
    conn.row_factory = sqlite3.Row
    return conn


def init_sqlite() -> None:
    with connect() as conn:
        conn.executescript(
            """
            create table if not exists candidates (
                candidate_id text primary key,
                email text,
                phone text,
                content_hash text,
                source_file text,
                source_row_number integer,
                dataset_name text,
                ingestion_run_id text,
                clean_text text,
                sections text not null default '{}',
                skills text not null default '[]',
                technologies text not null default '[]',
                years_experience integer not null default 0,
                role_category text,
                education text,
                certifications text not null default '[]',
                project_names text not null default '[]',
                company_names text not null default '[]',
                quality_flags text not null default '[]',
                is_rejected integer not null default 0,
                created_at text not null default current_timestamp,
                updated_at text not null default current_timestamp
            );

            create table if not exists resume_chunks (
                chunk_id integer primary key autoincrement,
                candidate_id text not null,
                section text not null,
                chunk_index integer not null,
                chunk_text text not null,
                metadata text not null default '{}',
                created_at text not null default current_timestamp,
                unique(candidate_id, section, chunk_index),
                foreign key(candidate_id) references candidates(candidate_id) on delete cascade
            );

            create table if not exists embeddings (
                chunk_id integer primary key,
                embedding text not null,
                foreign key(chunk_id) references resume_chunks(chunk_id) on delete cascade
            );

            create table if not exists job_queries (
                query_id integer primary key autoincrement,
                job_description text not null,
                filters text not null default '{}',
                created_at text not null default current_timestamp
            );

            create table if not exists recruiter_feedback (
                feedback_id integer primary key autoincrement,
                candidate_id text not null,
                query_id integer,
                rating integer not null check (rating between 1 and 5),
                notes text,
                selected_for_interview integer not null default 0,
                created_at text not null default current_timestamp
            );

            create table if not exists interview_handoffs (
                handoff_id integer primary key autoincrement,
                candidate_id text not null,
                query_id integer,
                recruiter_id text,
                hiring_manager_id text,
                suggested_times text not null default '[]',
                status text not null default 'pending',
                notes text,
                created_at text not null default current_timestamp
            );

            create table if not exists a2a_messages (
                message_id integer primary key autoincrement,
                thread_id text not null,
                sender_role text not null,
                sender_id text,
                recipient_role text not null,
                recipient_id text,
                candidate_id text,
                query_id integer,
                message text not null,
                metadata text not null default '{}',
                created_at text not null default current_timestamp
            );

            create table if not exists ingestion_runs (
                ingestion_run_id text primary key,
                dataset_name text,
                source_path text,
                status text not null default 'running',
                processed_count integer not null default 0,
                indexed_count integer not null default 0,
                skipped_count integer not null default 0,
                rejected_count integer not null default 0,
                failed_count integer not null default 0,
                started_at text not null default current_timestamp,
                finished_at text
            );

            create table if not exists ingestion_checkpoints (
                checkpoint_id integer primary key autoincrement,
                ingestion_run_id text not null,
                candidate_id text,
                content_hash text,
                source_file text,
                source_row_number integer,
                status text not null,
                detail text,
                updated_at text not null default current_timestamp
            );

            create table if not exists ingestion_dead_letters (
                dead_letter_id integer primary key autoincrement,
                ingestion_run_id text,
                candidate_id text,
                content_hash text,
                source_file text,
                source_row_number integer,
                reason text not null,
                payload text not null default '{}',
                created_at text not null default current_timestamp
            );
            """
        )
        _ensure_column(conn, "candidates", "content_hash", "text")
        _ensure_column(conn, "candidates", "source_file", "text")
        _ensure_column(conn, "candidates", "source_row_number", "integer")
        _ensure_column(conn, "candidates", "dataset_name", "text")
        _ensure_column(conn, "candidates", "ingestion_run_id", "text")
        conn.execute("create index if not exists idx_candidates_content_hash on candidates(content_hash)")


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {row["name"] for row in conn.execute(f"pragma table_info({table})").fetchall()}
    if column not in columns:
        conn.execute(f"alter table {table} add column {column} {definition}")


def _dump(value: Any) -> str:
    return json.dumps(value or [])


def _load(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def upsert_candidates(records: Iterable[dict]) -> None:
    init_sqlite()
    with connect() as conn:
        for row in records:
            conn.execute(
                """
                insert into candidates (
                    candidate_id, email, phone, content_hash, source_file, source_row_number,
                    dataset_name, ingestion_run_id, clean_text, sections, skills, technologies,
                    years_experience, role_category, education, certifications, project_names,
                    company_names, quality_flags, is_rejected, updated_at
                )
                values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,current_timestamp)
                on conflict(candidate_id) do update set
                    email=excluded.email,
                    phone=excluded.phone,
                    content_hash=excluded.content_hash,
                    source_file=excluded.source_file,
                    source_row_number=excluded.source_row_number,
                    dataset_name=excluded.dataset_name,
                    ingestion_run_id=excluded.ingestion_run_id,
                    clean_text=excluded.clean_text,
                    sections=excluded.sections,
                    skills=excluded.skills,
                    technologies=excluded.technologies,
                    years_experience=excluded.years_experience,
                    role_category=excluded.role_category,
                    education=excluded.education,
                    certifications=excluded.certifications,
                    project_names=excluded.project_names,
                    company_names=excluded.company_names,
                    quality_flags=excluded.quality_flags,
                    is_rejected=excluded.is_rejected,
                    updated_at=current_timestamp
                """,
                (
                    row["candidate_id"],
                    row.get("email"),
                    row.get("phone"),
                    row.get("content_hash"),
                    row.get("source_file"),
                    row.get("source_row_number"),
                    row.get("dataset_name"),
                    row.get("ingestion_run_id"),
                    row.get("clean_text"),
                    json.dumps(row.get("sections") or {}),
                    _dump(row.get("skills")),
                    _dump(row.get("technologies")),
                    row.get("years_experience") or 0,
                    row.get("role_category"),
                    row.get("education"),
                    _dump(row.get("certifications")),
                    _dump(row.get("project_names")),
                    _dump(row.get("company_names")),
                    _dump(row.get("quality_flags")),
                    1 if row.get("is_rejected") else 0,
                ),
            )


def content_hash_exists(content_hash: str | None) -> bool:
    if not content_hash:
        return False
    init_sqlite()
    with connect() as conn:
        row = conn.execute(
            "select 1 from candidates where content_hash = ? limit 1",
            (content_hash,),
        ).fetchone()
    return row is not None


def create_ingestion_run(ingestion_run_id: str, dataset_name: str, source_path: str) -> None:
    init_sqlite()
    with connect() as conn:
        conn.execute(
            """
            insert into ingestion_runs (ingestion_run_id, dataset_name, source_path, status)
            values (?, ?, ?, 'running')
            on conflict(ingestion_run_id) do update set
                dataset_name=excluded.dataset_name,
                source_path=excluded.source_path,
                status='running',
                finished_at=null
            """,
            (ingestion_run_id, dataset_name, source_path),
        )


def finish_ingestion_run(ingestion_run_id: str, status: str = "completed") -> None:
    init_sqlite()
    with connect() as conn:
        conn.execute(
            """
            update ingestion_runs
            set status = ?, finished_at = current_timestamp
            where ingestion_run_id = ?
            """,
            (status, ingestion_run_id),
        )


def record_ingestion_checkpoint(
    ingestion_run_id: str,
    candidate_id: str | None,
    content_hash: str | None,
    source_file: str | None,
    source_row_number: int | None,
    status: str,
    detail: str | None = None,
) -> None:
    init_sqlite()
    count_column = {
        "indexed": "indexed_count",
        "skipped": "skipped_count",
        "rejected": "rejected_count",
        "failed": "failed_count",
    }.get(status)
    with connect() as conn:
        conn.execute(
            """
            insert into ingestion_checkpoints (
                ingestion_run_id, candidate_id, content_hash, source_file,
                source_row_number, status, detail
            )
            values (?, ?, ?, ?, ?, ?, ?)
            """,
            (ingestion_run_id, candidate_id, content_hash, source_file, source_row_number, status, detail),
        )
        if count_column:
            conn.execute(
                f"""
                update ingestion_runs
                set processed_count = processed_count + 1,
                    {count_column} = {count_column} + 1
                where ingestion_run_id = ?
                """,
                (ingestion_run_id,),
            )


def record_ingestion_dead_letter(
    ingestion_run_id: str | None,
    candidate_id: str | None,
    content_hash: str | None,
    source_file: str | None,
    source_row_number: int | None,
    reason: str,
    payload: dict | None = None,
) -> None:
    init_sqlite()
    with connect() as conn:
        conn.execute(
            """
            insert into ingestion_dead_letters (
                ingestion_run_id, candidate_id, content_hash, source_file,
                source_row_number, reason, payload
            )
            values (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ingestion_run_id,
                candidate_id,
                content_hash,
                source_file,
                source_row_number,
                reason,
                json.dumps(payload or {}),
            ),
        )


def upsert_chunks(chunks: Sequence[ResumeChunk], vectors: Sequence[Sequence[float]]) -> None:
    init_sqlite()
    with connect() as conn:
        for chunk, vector in zip(chunks, vectors):
            cur = conn.execute(
                """
                insert into resume_chunks (candidate_id, section, chunk_index, chunk_text, metadata)
                values (?,?,?,?,?)
                on conflict(candidate_id, section, chunk_index) do update set
                    chunk_text=excluded.chunk_text,
                    metadata=excluded.metadata
                returning chunk_id
                """,
                (chunk.candidate_id, chunk.section, chunk.chunk_index, chunk.text, json.dumps(chunk.metadata)),
            )
            chunk_id = cur.fetchone()["chunk_id"]
            conn.execute(
                """
                insert into embeddings (chunk_id, embedding)
                values (?,?)
                on conflict(chunk_id) do update set embedding=excluded.embedding
                """,
                (chunk_id, json.dumps(vector)),
            )


def save_job_query(job_description: str, filters: dict) -> int:
    init_sqlite()
    with connect() as conn:
        cur = conn.execute(
            "insert into job_queries (job_description, filters) values (?,?)",
            (job_description, json.dumps(filters or {})),
        )
        return int(cur.lastrowid)


def save_feedback(candidate_id: str, query_id: int | None, rating: int, notes: str | None, selected: bool) -> None:
    init_sqlite()
    with connect() as conn:
        conn.execute(
            """
            insert into recruiter_feedback (candidate_id, query_id, rating, notes, selected_for_interview)
            values (?,?,?,?,?)
            """,
            (candidate_id, query_id, rating, notes, 1 if selected else 0),
        )


def feedback_summary() -> Dict[str, dict]:
    init_sqlite()
    with connect() as conn:
        rows = conn.execute(
            """
            select candidate_id,
                   avg(rating) as avg_rating,
                   count(*) as feedback_count,
                   max(selected_for_interview) as selected
            from recruiter_feedback
            group by candidate_id
            """
        ).fetchall()
    return {
        row["candidate_id"]: {
            "avg_rating": float(row["avg_rating"] or 0),
            "feedback_count": int(row["feedback_count"] or 0),
            "selected_for_interview": bool(row["selected"]),
        }
        for row in rows
    }


def analytics_summary(limit: int = 20) -> Dict[str, Any]:
    init_sqlite()
    with connect() as conn:
        candidate_count = conn.execute("select count(*) from candidates where is_rejected = 0").fetchone()[0]
        feedback_count = conn.execute("select count(*) from recruiter_feedback").fetchone()[0]
        query_count = conn.execute("select count(*) from job_queries").fetchone()[0]
        candidates = conn.execute(
            "select skills, role_category, years_experience, created_at from candidates where is_rejected = 0"
        ).fetchall()
        feedback = conn.execute(
            """
            select c.candidate_id, c.skills, c.role_category, rf.rating, rf.selected_for_interview, rf.created_at
            from recruiter_feedback rf
            join candidates c on c.candidate_id = rf.candidate_id
            """
        ).fetchall()

    skill_counts: Dict[str, int] = {}
    role_counts: Dict[str, int] = {}
    experience_buckets = {"0-2": 0, "3-5": 0, "6-10": 0, "10+": 0}
    for row in candidates:
        for skill in _load(row["skills"], []):
            skill_counts[skill] = skill_counts.get(skill, 0) + 1
        role = row["role_category"] or "Unknown"
        role_counts[role] = role_counts.get(role, 0) + 1
        years = int(row["years_experience"] or 0)
        if years <= 2:
            experience_buckets["0-2"] += 1
        elif years <= 5:
            experience_buckets["3-5"] += 1
        elif years <= 10:
            experience_buckets["6-10"] += 1
        else:
            experience_buckets["10+"] += 1

    selected_skill_counts: Dict[str, int] = {}
    ratings_by_role: Dict[str, list[float]] = {}
    for row in feedback:
        role = row["role_category"] or "Unknown"
        ratings_by_role.setdefault(role, []).append(float(row["rating"]))
        if row["selected_for_interview"]:
            for skill in _load(row["skills"], []):
                selected_skill_counts[skill] = selected_skill_counts.get(skill, 0) + 1

    return {
        "candidate_count": candidate_count,
        "feedback_count": feedback_count,
        "query_count": query_count,
        "top_skills": sorted(skill_counts.items(), key=lambda item: item[1], reverse=True)[:limit],
        "selected_candidate_skills": sorted(selected_skill_counts.items(), key=lambda item: item[1], reverse=True)[:limit],
        "role_distribution": sorted(role_counts.items(), key=lambda item: item[1], reverse=True),
        "experience_buckets": experience_buckets,
        "avg_rating_by_role": [
            {"role_category": role, "avg_rating": round(sum(values) / len(values), 2), "count": len(values)}
            for role, values in ratings_by_role.items()
        ],
    }


def create_interview_handoff(
    candidate_id: str,
    query_id: int | None,
    recruiter_id: str | None,
    hiring_manager_id: str | None,
    suggested_times: list[str],
    notes: str | None,
) -> int:
    init_sqlite()
    with connect() as conn:
        cur = conn.execute(
            """
            insert into interview_handoffs (
                candidate_id, query_id, recruiter_id, hiring_manager_id, suggested_times, notes
            )
            values (?,?,?,?,?,?)
            """,
            (candidate_id, query_id, recruiter_id, hiring_manager_id, json.dumps(suggested_times), notes),
        )
        return int(cur.lastrowid)


def create_a2a_message(
    thread_id: str,
    sender_role: str,
    sender_id: str | None,
    recipient_role: str,
    recipient_id: str | None,
    candidate_id: str | None,
    query_id: int | None,
    message: str,
    metadata: dict | None = None,
) -> int:
    init_sqlite()
    with connect() as conn:
        cur = conn.execute(
            """
            insert into a2a_messages (
                thread_id, sender_role, sender_id, recipient_role, recipient_id,
                candidate_id, query_id, message, metadata
            )
            values (?,?,?,?,?,?,?,?,?)
            """,
            (
                thread_id,
                sender_role,
                sender_id,
                recipient_role,
                recipient_id,
                candidate_id,
                query_id,
                message,
                json.dumps(metadata or {}),
            ),
        )
        return int(cur.lastrowid)


def list_a2a_messages(thread_id: str | None = None, limit: int = 50) -> List[dict]:
    init_sqlite()
    with connect() as conn:
        if thread_id:
            rows = conn.execute(
                "select * from a2a_messages where thread_id = ? order by created_at desc limit ?",
                (thread_id, limit),
            ).fetchall()
        else:
            rows = conn.execute("select * from a2a_messages order by created_at desc limit ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def _passes_filters(row: sqlite3.Row, filters: Dict[str, Any]) -> bool:
    if row["is_rejected"]:
        return False
    if filters.get("min_experience") is not None and row["years_experience"] < int(filters["min_experience"]):
        return False
    if filters.get("role_category") and row["role_category"] != filters["role_category"]:
        return False
    if filters.get("education") and filters["education"].lower() not in (row["education"] or "").lower():
        return False
    return True


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    numerator = sum(x * y for x, y in zip(a, b))
    left = math.sqrt(sum(x * x for x in a))
    right = math.sqrt(sum(y * y for y in b))
    return numerator / (left * right) if left and right else 0.0


def _rows(filters: Dict[str, Any], limit: int) -> List[dict]:
    init_sqlite()
    with connect() as conn:
        rows = conn.execute(
            """
            select c.*, rc.section, rc.chunk_text, e.embedding
            from resume_chunks rc
            join candidates c on c.candidate_id = rc.candidate_id
            join embeddings e on e.chunk_id = rc.chunk_id
            limit ?
            """,
            (max(limit, 500),),
        ).fetchall()
    output = []
    for row in rows:
        if not _passes_filters(row, filters):
            continue
        output.append(
            {
                "candidate_id": row["candidate_id"],
                "skills": _load(row["skills"], []),
                "years_experience": row["years_experience"],
                "role_category": row["role_category"],
                "section": row["section"],
                "chunk_text": row["chunk_text"],
                "embedding": _load(row["embedding"], []),
            }
        )
    return output


def hybrid_retrieve(job_description: str, filters: Dict[str, Any], limit: int = 20) -> List[dict]:
    from rank_bm25 import BM25Okapi

    from backend.rag.embeddings import embed_query

    rows = _rows(filters, limit * 50)
    if not rows:
        return []

    query_vector = embed_query(job_description)
    tokenized = [row["chunk_text"].lower().split() for row in rows]
    bm25 = BM25Okapi(tokenized)
    keyword_scores = bm25.get_scores(job_description.lower().split())
    max_keyword = max(keyword_scores, default=1.0) or 1.0

    candidates: Dict[str, dict] = {}
    for row, keyword_score in zip(rows, keyword_scores):
        semantic = _cosine(query_vector, row["embedding"])
        keyword = float(keyword_score) / max_keyword
        candidate = candidates.setdefault(
            row["candidate_id"],
            {
                "candidate_id": row["candidate_id"],
                "skills": row["skills"],
                "years_experience": row["years_experience"],
                "role_category": row["role_category"],
                "semantic": 0.0,
                "keyword": 0.0,
                "chunks": [],
            },
        )
        candidate["semantic"] = max(candidate["semantic"], semantic)
        candidate["keyword"] = max(candidate["keyword"], keyword)
        candidate["chunks"].append({"section": row["section"], "text": row["chunk_text"], "score": semantic})

    ranked = []
    feedback = feedback_summary()
    for candidate in candidates.values():
        base_score = 0.7 * candidate["semantic"] + 0.3 * candidate["keyword"]
        signal = feedback.get(candidate["candidate_id"], {})
        rating_boost = max(-0.08, min(0.08, ((signal.get("avg_rating", 3.0) - 3.0) / 2.0) * 0.08))
        interview_boost = 0.03 if signal.get("selected_for_interview") else 0.0
        confidence = min(1.0, signal.get("feedback_count", 0) / 5)
        candidate["feedback_signal"] = signal
        candidate["retrieval_score"] = round(base_score + confidence * rating_boost + interview_boost, 4)
        ranked.append(candidate)
    return sorted(ranked, key=lambda item: item["retrieval_score"], reverse=True)[:limit]
