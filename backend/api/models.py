from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class UploadResumeRequest(BaseModel):
    candidate_id: str
    resume_html: str
    category: Optional[str] = None


class SearchRequest(BaseModel):
    job_description: str = Field(min_length=20)
    filters: Dict[str, Any] = {}
    limit: int = 10
    fast_mode: bool = False
    require_specific: bool = True


class JobAnalysisResponse(BaseModel):
    is_specific: bool
    score: int
    missing_fields: List[str]
    clarifying_questions: List[str]
    bias_allowed: bool = True
    bias_warnings: Dict[str, Any] = {}


class CandidateResult(BaseModel):
    candidate_id: str
    final_score: Optional[float] = None
    explanation: Optional[str] = None
    strengths: List[str] = []
    missing_skills: List[str] = []
    transferable_skills: List[str] = []
    retrieval_score: Optional[float] = None
    rerank_score: Optional[float] = None
    agent_details: Dict[str, Any] = {}


class FeedbackRequest(BaseModel):
    candidate_id: str
    query_id: Optional[int] = None
    rating: int = Field(ge=1, le=5)
    notes: Optional[str] = None
    selected_for_interview: bool = False


class InterviewHandoffRequest(BaseModel):
    candidate_id: str
    query_id: Optional[int] = None
    recruiter_id: Optional[str] = None
    hiring_manager_id: Optional[str] = None
    suggested_times: List[str] = []
    notes: Optional[str] = None


class A2AMessageRequest(BaseModel):
    thread_id: str
    sender_role: str = "recruiter_agent"
    sender_id: Optional[str] = None
    recipient_role: str = "hiring_manager_agent"
    recipient_id: Optional[str] = None
    candidate_id: Optional[str] = None
    query_id: Optional[int] = None
    message: str
    metadata: Dict[str, Any] = {}
