import json
from contextlib import contextmanager
from typing import Iterable, Iterator, Sequence

import psycopg
from pgvector.psycopg import register_vector

from backend.core.config import settings
from backend.rag.chunking import ResumeChunk


@contextmanager
def db() -> Iterator[psycopg.Connection]:
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        yield conn


def upsert_candidates(records: Iterable[dict]) -> None:
    with db() as conn, conn.cursor() as cur:
        for row in records:
            cur.execute(
                """
                insert into candidates (
                    candidate_id, email, phone, content_hash, source_file,
                    source_row_number, dataset_name, ingestion_run_id, clean_text,
                    sections, skills, technologies, years_experience, role_category,
                    education, certifications, project_names, company_names,
                    quality_flags, is_rejected
                )
                values (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                on conflict (candidate_id) do update set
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
                    updated_at=now()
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
                    row.get("skills") or [],
                    row.get("technologies") or [],
                    row.get("years_experience") or 0,
                    row.get("role_category"),
                    row.get("education"),
                    row.get("certifications") or [],
                    row.get("project_names") or [],
                    row.get("company_names") or [],
                    row.get("quality_flags") or [],
                    row.get("is_rejected", False),
                ),
            )


def content_hash_exists(content_hash: str | None) -> bool:
    if not content_hash:
        return False
    with db() as conn, conn.cursor() as cur:
        cur.execute("select 1 from candidates where content_hash = %s limit 1", (content_hash,))
        return cur.fetchone() is not None


def create_ingestion_run(ingestion_run_id: str, dataset_name: str, source_path: str) -> None:
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into ingestion_runs (ingestion_run_id, dataset_name, source_path, status)
            values (%s, %s, %s, 'running')
            on conflict (ingestion_run_id) do update set
                dataset_name=excluded.dataset_name,
                source_path=excluded.source_path,
                status='running',
                finished_at=null
            """,
            (ingestion_run_id, dataset_name, source_path),
        )


def finish_ingestion_run(ingestion_run_id: str, status: str = "completed") -> None:
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            update ingestion_runs
            set status = %s, finished_at = now()
            where ingestion_run_id = %s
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
    count_column = {
        "indexed": "indexed_count",
        "skipped": "skipped_count",
        "rejected": "rejected_count",
        "failed": "failed_count",
    }.get(status)
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into ingestion_checkpoints (
                ingestion_run_id, candidate_id, content_hash, source_file,
                source_row_number, status, detail
            )
            values (%s, %s, %s, %s, %s, %s, %s)
            """,
            (ingestion_run_id, candidate_id, content_hash, source_file, source_row_number, status, detail),
        )
        if count_column:
            cur.execute(
                f"""
                update ingestion_runs
                set processed_count = processed_count + 1,
                    {count_column} = {count_column} + 1
                where ingestion_run_id = %s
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
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into ingestion_dead_letters (
                ingestion_run_id, candidate_id, content_hash, source_file,
                source_row_number, reason, payload
            )
            values (%s, %s, %s, %s, %s, %s, %s)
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
    with db() as conn, conn.cursor() as cur:
        for chunk, vector in zip(chunks, vectors):
            cur.execute(
                """
                insert into resume_chunks (candidate_id, section, chunk_index, chunk_text, metadata)
                values (%s,%s,%s,%s,%s)
                on conflict (candidate_id, section, chunk_index) do update set
                    chunk_text=excluded.chunk_text,
                    metadata=excluded.metadata
                returning chunk_id
                """,
                (chunk.candidate_id, chunk.section, chunk.chunk_index, chunk.text, json.dumps(chunk.metadata)),
            )
            chunk_id = cur.fetchone()[0]
            cur.execute(
                """
                insert into embeddings (chunk_id, embedding)
                values (%s,%s)
                on conflict (chunk_id) do update set embedding=excluded.embedding
                """,
                (chunk_id, vector),
            )


def save_job_query(job_description: str, filters: dict) -> int:
    with db() as conn, conn.cursor() as cur:
        cur.execute(
            "insert into job_queries (job_description, filters) values (%s,%s) returning query_id",
            (job_description, json.dumps(filters or {})),
        )
        return cur.fetchone()[0]
