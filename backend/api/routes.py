from fastapi import APIRouter, HTTPException
from pyspark.sql import Row

from backend.agents.workflow import evaluate_candidates
from backend.api.models import (
    A2AMessageRequest,
    CandidateResult,
    FeedbackRequest,
    InterviewHandoffRequest,
    JobAnalysisResponse,
    SearchRequest,
    UploadResumeRequest,
)
from backend.core.job_quality import analyze_job_description
from backend.evaluation.bias_guardrails import detect_bias_risks
from backend.data.spark_pipeline import clean_and_engineer, create_spark, validate_schema
from backend.rag.chunking import chunk_many
from backend.rag.embeddings import embed_texts
from backend.rag.reranker import rerank
from backend.rag import sqlite_store
from backend.core.config import settings

router = APIRouter()


def _using_sqlite() -> bool:
    return settings.db_backend.lower() == "sqlite" or settings.database_url.startswith("sqlite")


def _store():
    from backend.rag import vector_store

    return sqlite_store if _using_sqlite() else vector_store


def _retrieve(job_description: str, filters: dict, limit: int):
    if _using_sqlite():
        return sqlite_store.hybrid_retrieve(job_description, filters, limit=limit)
    from backend.rag import retrieval

    return retrieval.hybrid_retrieve(job_description, filters, limit=limit)


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.post("/analyze_job_description", response_model=JobAnalysisResponse)
async def analyze_job(payload: SearchRequest) -> JobAnalysisResponse:
    analysis = analyze_job_description(payload.job_description).__dict__
    bias = detect_bias_risks(payload.job_description)
    analysis["bias_allowed"] = bias.allowed
    analysis["bias_warnings"] = {
        "protected_attribute_hits": bias.protected_attribute_hits,
        "language_warnings": bias.language_warnings,
        "recommendation": bias.recommendation,
    }
    return analysis


def _ensure_specific_enough(payload: SearchRequest) -> None:
    if not payload.require_specific:
        return
    analysis = analyze_job_description(payload.job_description)
    bias = detect_bias_risks(payload.job_description)
    if not bias.allowed:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "The job description may include protected attributes or exclusionary language.",
                "protected_attribute_hits": bias.protected_attribute_hits,
                "language_warnings": bias.language_warnings,
                "recommendation": bias.recommendation,
            },
        )
    if not analysis.is_specific:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "The job description is too general to rank candidates reliably.",
                "score": analysis.score,
                "missing_fields": analysis.missing_fields,
                "clarifying_questions": analysis.clarifying_questions,
            },
        )


@router.post("/upload_resume")
async def upload_resume(payload: UploadResumeRequest) -> dict:
    spark = create_spark()
    raw_df = spark.createDataFrame([Row(**payload.model_dump())])
    processed_df = clean_and_engineer(raw_df)
    validate_schema(processed_df)
    records = [row.asDict(recursive=True) for row in processed_df.collect()]
    if not records:
        raise HTTPException(status_code=422, detail="Resume could not be processed")
    chunks = chunk_many(records)
    vectors = embed_texts([chunk.text for chunk in chunks])
    _store().upsert_candidates(records)
    _store().upsert_chunks(chunks, vectors)
    return {"candidate_id": payload.candidate_id, "chunks_indexed": len(chunks), "quality_flags": records[0]["quality_flags"]}


@router.post("/search_candidates")
async def search_candidates(payload: SearchRequest) -> dict:
    _ensure_specific_enough(payload)
    query_id = _store().save_job_query(payload.job_description, payload.filters)
    candidates = _retrieve(payload.job_description, payload.filters, limit=payload.limit)
    return {"query_id": query_id, "candidates": candidates}


@router.post("/rank_candidates", response_model=list[CandidateResult])
async def rank_candidates(payload: SearchRequest) -> list[CandidateResult]:
    _ensure_specific_enough(payload)
    if payload.fast_mode:
        candidates = _retrieve(payload.job_description, payload.filters, limit=payload.limit)
        return [
            CandidateResult(
                candidate_id=item["candidate_id"],
                final_score=round(float(item.get("retrieval_score", 0)) * 100, 2),
                explanation="Fast mode result based on hybrid retrieval only. Disable Fast mode for agent explanations.",
                strengths=item.get("skills", [])[:8],
                retrieval_score=item.get("retrieval_score"),
                rerank_score=None,
            )
            for item in candidates
        ]
    candidates = _retrieve(payload.job_description, payload.filters, limit=max(payload.limit * 2, 10))
    reranked = rerank(payload.job_description, candidates, limit=payload.limit)
    return await evaluate_candidates(payload.job_description, reranked)


@router.post("/feedback")
async def feedback(payload: FeedbackRequest) -> dict:
    if _using_sqlite():
        sqlite_store.save_feedback(
            payload.candidate_id,
            payload.query_id,
            payload.rating,
            payload.notes,
            payload.selected_for_interview,
        )
        return {"status": "recorded"}
    from backend.rag import vector_store

    with vector_store.db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into recruiter_feedback (candidate_id, query_id, rating, notes, selected_for_interview)
            values (%s,%s,%s,%s,%s)
            """,
            (
                payload.candidate_id,
                payload.query_id,
                payload.rating,
                payload.notes,
                payload.selected_for_interview,
            ),
        )
    return {"status": "recorded"}


@router.get("/analytics")
async def analytics() -> dict:
    if not _using_sqlite():
        raise HTTPException(status_code=501, detail="Analytics endpoint is currently implemented for SQLite local mode.")
    return sqlite_store.analytics_summary()


@router.post("/handoff_interview")
async def handoff_interview(payload: InterviewHandoffRequest) -> dict:
    if not _using_sqlite():
        raise HTTPException(status_code=501, detail="Interview handoff is currently implemented for SQLite local mode.")
    handoff_id = sqlite_store.create_interview_handoff(
        candidate_id=payload.candidate_id,
        query_id=payload.query_id,
        recruiter_id=payload.recruiter_id,
        hiring_manager_id=payload.hiring_manager_id,
        suggested_times=payload.suggested_times,
        notes=payload.notes,
    )
    thread_id = f"candidate-{payload.candidate_id}"
    message_id = sqlite_store.create_a2a_message(
        thread_id=thread_id,
        sender_role="recruiter_agent",
        sender_id=payload.recruiter_id,
        recipient_role="scheduling_agent",
        recipient_id=None,
        candidate_id=payload.candidate_id,
        query_id=payload.query_id,
        message="Please coordinate interview scheduling for this candidate.",
        metadata={"handoff_id": handoff_id, "suggested_times": payload.suggested_times},
    )
    return {"status": "handoff_created", "handoff_id": handoff_id, "a2a_message_id": message_id, "thread_id": thread_id}


@router.post("/a2a/messages")
async def create_a2a_message(payload: A2AMessageRequest) -> dict:
    if not _using_sqlite():
        raise HTTPException(status_code=501, detail="A2A messages are currently implemented for SQLite local mode.")
    message_id = sqlite_store.create_a2a_message(
        thread_id=payload.thread_id,
        sender_role=payload.sender_role,
        sender_id=payload.sender_id,
        recipient_role=payload.recipient_role,
        recipient_id=payload.recipient_id,
        candidate_id=payload.candidate_id,
        query_id=payload.query_id,
        message=payload.message,
        metadata=payload.metadata,
    )
    return {"status": "sent", "message_id": message_id}


@router.get("/a2a/messages")
async def list_a2a_messages(thread_id: str | None = None, limit: int = 50) -> dict:
    if not _using_sqlite():
        raise HTTPException(status_code=501, detail="A2A messages are currently implemented for SQLite local mode.")
    return {"messages": sqlite_store.list_a2a_messages(thread_id=thread_id, limit=limit)}
