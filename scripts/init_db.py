from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sqlite3


def _env() -> dict[str, str]:
    values: dict[str, str] = {}
    env_path = ROOT / ".env"
    if not env_path.exists():
        return values
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if not line or line.strip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def _init_sqlite(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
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
    columns = {row[1] for row in conn.execute(f"pragma table_info({table})").fetchall()}
    if column not in columns:
        conn.execute(f"alter table {table} add column {column} {definition}")


def main() -> None:
    env = _env()
    db_backend = env.get("DB_BACKEND", "sqlite").lower()
    database_url = env.get("DATABASE_URL", "sqlite:///data/local/hiring_intelligence.sqlite3")
    sqlite_path = env.get("SQLITE_PATH", "data/local/hiring_intelligence.sqlite3")

    if db_backend == "sqlite" or database_url.startswith("sqlite"):
        path = ROOT / sqlite_path
        _init_sqlite(path)
        print(f"SQLite database initialized at {path}.")
        return

    import psycopg
    from backend.core.config import settings

    schema_path = ROOT / "sql/schema.sql"
    if not schema_path.exists():
        raise FileNotFoundError("sql/schema.sql was not found. Run this from the project root.")

    sql = schema_path.read_text(encoding="utf-8")
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
    print("Database schema initialized.")


if __name__ == "__main__":
    main()
