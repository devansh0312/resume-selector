import argparse
import os
from pathlib import Path
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import kagglehub
from pyspark.sql import functions as F

from backend.data.spark_pipeline import clean_and_engineer, create_spark, validate_schema
from backend.core.config import settings
from backend.rag.chunking import chunk_many
from backend.rag.embeddings import embed_texts
from backend.rag import sqlite_store, vector_store


def _batch(items: list[dict], size: int):
    for index in range(0, len(items), size):
        yield items[index : index + size]


def _resolve_dataset_path(dataset_path: str | None) -> str:
    if dataset_path:
        return dataset_path
    local_archive = ROOT / "archive"
    if local_archive.exists():
        return str(local_archive)
    return kagglehub.dataset_download("snehaanbhawal/resume-dataset")


def _load_resume_dataset(spark, dataset_path: str, ingestion_run_id: str, dataset_name: str):
    root = Path(dataset_path)
    csv_files = [root] if root.is_file() and root.suffix.lower() == ".csv" else list(root.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found under {dataset_path}")
    preferred = [path for path in csv_files if path.name.lower() == "resume.csv"]
    csv_path = preferred[0] if preferred else csv_files[0]
    print(f"Loading resumes from {csv_path}")
    df = spark.read.option("header", True).option("multiLine", True).option("escape", '"').csv(str(csv_path))
    columns = {name.lower(): name for name in df.columns}
    html_col = columns.get("resume_html") or columns.get("resume") or columns.get("content")
    text_col = columns.get("resume_str") or columns.get("resume_text") or columns.get("text")
    category_col = columns.get("category")
    id_col = columns.get("id") or columns.get("candidate_id")
    if not html_col and not text_col:
        raise ValueError(f"Could not identify resume HTML/text column in {df.columns}")
    category_expr = F.col(category_col) if category_col else F.lit("")
    resume_expr = F.coalesce(
        F.col(html_col) if html_col else F.lit(None),
        F.col(text_col) if text_col else F.lit(None),
        F.lit(""),
    )
    content_hash_expr = F.sha2(F.concat_ws("||", resume_expr, F.coalesce(category_expr, F.lit(""))), 256)
    candidate_expr = F.col(id_col).cast("string") if id_col else content_hash_expr
    return (
        df.withColumn("candidate_id", candidate_expr)
        .withColumn("resume_html", resume_expr)
        .withColumn("category", category_expr)
        .withColumn("source_file", F.lit(str(csv_path)))
        .withColumn("source_row_number", F.monotonically_increasing_id())
        .withColumn("dataset_name", F.lit(dataset_name))
        .withColumn("content_hash", content_hash_expr)
        .withColumn("ingestion_run_id", F.lit(ingestion_run_id))
        .select(
            "candidate_id",
            "resume_html",
            "category",
            "source_file",
            "source_row_number",
            "dataset_name",
            "content_hash",
            "ingestion_run_id",
        )
    )


def _extract_pdf_text(path: Path) -> str:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError(
            "PDF ingestion requires PyMuPDF. Install it with: pip install pymupdf"
        ) from exc
    with fitz.open(path) as doc:
        return "\n".join(page.get_text("text") for page in doc)


def _load_pdf_dataset(spark, dataset_path: str, ingestion_run_id: str, dataset_name: str):
    root = Path(dataset_path)
    pdf_files = [root] if root.is_file() and root.suffix.lower() == ".pdf" else list(root.rglob("*.pdf"))
    rows = []
    for index, path in enumerate(pdf_files):
        try:
            text = _extract_pdf_text(path)
            content_hash = uuid.uuid5(uuid.NAMESPACE_URL, f"{path}:{text}").hex
            rows.append(
                {
                    "candidate_id": content_hash,
                    "resume_html": text,
                    "category": path.parent.name if path.parent != root else "",
                    "source_file": str(path),
                    "source_row_number": index,
                    "dataset_name": dataset_name,
                    "content_hash": content_hash,
                    "ingestion_run_id": ingestion_run_id,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "candidate_id": uuid.uuid5(uuid.NAMESPACE_URL, str(path)).hex,
                    "resume_html": "",
                    "category": path.parent.name if path.parent != root else "",
                    "source_file": str(path),
                    "source_row_number": index,
                    "dataset_name": dataset_name,
                    "content_hash": uuid.uuid5(uuid.NAMESPACE_URL, str(path)).hex,
                    "ingestion_run_id": ingestion_run_id,
                    "pdf_error": str(exc),
                }
            )
    if not rows:
        return None
    return spark.createDataFrame(rows).drop("pdf_error")


def _row_detail(record: dict) -> tuple[str | None, str | None, str | None, int | None]:
    return (
        record.get("candidate_id"),
        record.get("content_hash"),
        record.get("source_file"),
        record.get("source_row_number"),
    )


def _is_invalid_record(record: dict) -> str | None:
    if not record.get("candidate_id"):
        return "missing candidate_id"
    if not record.get("clean_text") or len(record.get("clean_text", "").strip()) < 250:
        return "clean text is empty or too short"
    if not record.get("sections"):
        return "no resume sections parsed"
    if record.get("is_rejected"):
        return "quality flags: " + ", ".join(record.get("quality_flags") or [])
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-path", default=None, help="Existing dataset folder or CSV. Defaults to ./archive when present.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=100, help="Candidates to chunk/embed/upsert per batch.")
    parser.add_argument("--force", action="store_true", help="Reprocess candidates even when the content hash already exists.")
    parser.add_argument("--include-pdfs", action="store_true", help="Also ingest PDF files found under the dataset path.")
    parser.add_argument("--dataset-name", default=None, help="Name stored on ingested candidate rows.")
    parser.add_argument(
        "--write-parquet",
        action="store_true",
        help="Also write data/processed/resumes.parquet. On Windows this may require winutils.exe.",
    )
    args = parser.parse_args()

    dataset_path = _resolve_dataset_path(args.dataset_path)
    dataset_name = args.dataset_name or Path(dataset_path).name or "resume-dataset"
    ingestion_run_id = uuid.uuid4().hex
    processed_dir = ROOT / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    spark = create_spark()
    raw = None
    try:
        raw = _load_resume_dataset(spark, dataset_path, ingestion_run_id, dataset_name)
    except FileNotFoundError:
        if not args.include_pdfs:
            raise
    if args.include_pdfs:
        pdf_raw = _load_pdf_dataset(spark, dataset_path, ingestion_run_id, dataset_name)
        if pdf_raw is not None:
            raw = raw.unionByName(pdf_raw) if raw is not None else pdf_raw
    if raw is None:
        raise FileNotFoundError(f"No CSV or PDF resumes found under {dataset_path}")
    if args.limit:
        raw = raw.limit(args.limit)
    processed = clean_and_engineer(raw)
    validate_schema(processed)
    if args.write_parquet:
        processed.write.mode("overwrite").parquet(str(processed_dir / "resumes.parquet"))

    store = sqlite_store if settings.db_backend.lower() == "sqlite" or settings.database_url.startswith("sqlite") else vector_store
    store.create_ingestion_run(ingestion_run_id, dataset_name, dataset_path)

    indexed = 0
    skipped = 0
    rejected = 0
    failed = 0
    chunk_count = 0
    pending: list[dict] = []

    try:
        for row in processed.toLocalIterator():
            record = row.asDict(recursive=True)
            candidate_id, content_hash, source_file, source_row_number = _row_detail(record)
            invalid_reason = _is_invalid_record(record)
            if invalid_reason:
                rejected += 1
                store.record_ingestion_dead_letter(
                    ingestion_run_id,
                    candidate_id,
                    content_hash,
                    source_file,
                    source_row_number,
                    invalid_reason,
                    {"quality_flags": record.get("quality_flags") or []},
                )
                store.record_ingestion_checkpoint(
                    ingestion_run_id,
                    candidate_id,
                    content_hash,
                    source_file,
                    source_row_number,
                    "rejected",
                    invalid_reason,
                )
                continue

            if not args.force and store.content_hash_exists(content_hash):
                skipped += 1
                store.record_ingestion_checkpoint(
                    ingestion_run_id,
                    candidate_id,
                    content_hash,
                    source_file,
                    source_row_number,
                    "skipped",
                    "content hash already indexed",
                )
                continue

            pending.append(record)
            if len(pending) >= args.batch_size:
                for records in _batch(pending, args.batch_size):
                    chunks = chunk_many(records)
                    vectors = embed_texts([chunk.text for chunk in chunks])
                    store.upsert_candidates(records)
                    store.upsert_chunks(chunks, vectors)
                    indexed += len(records)
                    chunk_count += len(chunks)
                    for item in records:
                        store.record_ingestion_checkpoint(
                            ingestion_run_id,
                            item.get("candidate_id"),
                            item.get("content_hash"),
                            item.get("source_file"),
                            item.get("source_row_number"),
                            "indexed",
                            f"{len([chunk for chunk in chunks if chunk.candidate_id == item.get('candidate_id')])} chunks",
                        )
                pending = []

        if pending:
            chunks = chunk_many(pending)
            vectors = embed_texts([chunk.text for chunk in chunks])
            store.upsert_candidates(pending)
            store.upsert_chunks(chunks, vectors)
            indexed += len(pending)
            chunk_count += len(chunks)
            for item in pending:
                store.record_ingestion_checkpoint(
                    ingestion_run_id,
                    item.get("candidate_id"),
                    item.get("content_hash"),
                    item.get("source_file"),
                    item.get("source_row_number"),
                    "indexed",
                    f"{len([chunk for chunk in chunks if chunk.candidate_id == item.get('candidate_id')])} chunks",
                )

        store.finish_ingestion_run(ingestion_run_id)
    except Exception as exc:
        failed += len(pending) if pending else 1
        for item in pending:
            store.record_ingestion_dead_letter(
                ingestion_run_id,
                item.get("candidate_id"),
                item.get("content_hash"),
                item.get("source_file"),
                item.get("source_row_number"),
                str(exc),
                {"stage": "batch_embedding_or_upsert"},
            )
            store.record_ingestion_checkpoint(
                ingestion_run_id,
                item.get("candidate_id"),
                item.get("content_hash"),
                item.get("source_file"),
                item.get("source_row_number"),
                "failed",
                str(exc),
            )
        store.finish_ingestion_run(ingestion_run_id, status="failed")
        raise

    print(
        "Ingestion run "
        f"{ingestion_run_id}: indexed {indexed} candidates and {chunk_count} semantic chunks; "
        f"skipped {skipped}, rejected {rejected}, failed {failed}."
    )


if __name__ == "__main__":
    main()
