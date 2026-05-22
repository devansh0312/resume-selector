from typing import Any, Dict, List, TypedDict


class CandidateEvaluationState(TypedDict, total=False):
    job_description: str
    candidate: Dict[str, Any]
    parsed_profile: Dict[str, Any]
    skill_match: Dict[str, Any]
    experience_eval: Dict[str, Any]
    technical_eval: Dict[str, Any]
    emotion_eval: Dict[str, Any]
    culture_fit: Dict[str, Any]
    final_score: float
    explanation: str
    strengths: List[str]
    missing_skills: List[str]
    transferable_skills: List[str]
