create extension if not exists vector;

create table if not exists candidates (
    candidate_id text primary key,
    email text,
    phone text,
    content_hash text,
    source_file text,
    source_row_number bigint,
    dataset_name text,
    ingestion_run_id text,
    clean_text text,
    sections jsonb not null default '{}'::jsonb,
    skills text[] not null default '{}',
    technologies text[] not null default '{}',
    years_experience int not null default 0,
    role_category text,
    education text,
    certifications text[] not null default '{}',
    project_names text[] not null default '{}',
    company_names text[] not null default '{}',
    quality_flags text[] not null default '{}',
    is_rejected boolean not null default false,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table if not exists resume_chunks (
    chunk_id bigserial primary key,
    candidate_id text not null references candidates(candidate_id) on delete cascade,
    section text not null,
    chunk_index int not null,
    chunk_text text not null,
    metadata jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now(),
    unique(candidate_id, section, chunk_index)
);

create table if not exists embeddings (
    chunk_id bigint primary key references resume_chunks(chunk_id) on delete cascade,
    embedding vector(768) not null
);

create table if not exists job_queries (
    query_id bigserial primary key,
    job_description text not null,
    filters jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create table if not exists recruiter_feedback (
    feedback_id bigserial primary key,
    candidate_id text not null references candidates(candidate_id) on delete cascade,
    query_id bigint references job_queries(query_id) on delete set null,
    rating int not null check (rating between 1 and 5),
    notes text,
    selected_for_interview boolean not null default false,
    created_at timestamptz not null default now()
);

create table if not exists ingestion_runs (
    ingestion_run_id text primary key,
    dataset_name text,
    source_path text,
    status text not null default 'running',
    processed_count bigint not null default 0,
    indexed_count bigint not null default 0,
    skipped_count bigint not null default 0,
    rejected_count bigint not null default 0,
    failed_count bigint not null default 0,
    started_at timestamptz not null default now(),
    finished_at timestamptz
);

create table if not exists ingestion_checkpoints (
    checkpoint_id bigserial primary key,
    ingestion_run_id text not null references ingestion_runs(ingestion_run_id) on delete cascade,
    candidate_id text,
    content_hash text,
    source_file text,
    source_row_number bigint,
    status text not null,
    detail text,
    updated_at timestamptz not null default now()
);

create table if not exists ingestion_dead_letters (
    dead_letter_id bigserial primary key,
    ingestion_run_id text references ingestion_runs(ingestion_run_id) on delete set null,
    candidate_id text,
    content_hash text,
    source_file text,
    source_row_number bigint,
    reason text not null,
    payload jsonb not null default '{}'::jsonb,
    created_at timestamptz not null default now()
);

create index if not exists idx_candidates_role on candidates(role_category);
create index if not exists idx_candidates_exp on candidates(years_experience);
create index if not exists idx_candidates_content_hash on candidates(content_hash);
create index if not exists idx_candidates_skills on candidates using gin(skills);
create index if not exists idx_candidates_technologies on candidates using gin(technologies);
create index if not exists idx_chunks_text on resume_chunks using gin(to_tsvector('english', chunk_text));
create index if not exists idx_embeddings_vector on embeddings using ivfflat (embedding vector_cosine_ops) with (lists = 100);
