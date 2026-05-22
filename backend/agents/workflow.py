import json
import math
import re
from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

from backend.agents.state import CandidateEvaluationState
from backend.core.config import settings
from backend.core.langsmith import configure_langsmith
from backend.evaluation.resume_emotion import analyze_resume_emotion


def _llm() -> ChatOpenAI:
    configure_langsmith()
    return ChatOpenAI(model=settings.openai_model, temperature=0.1, api_key=settings.openai_api_key)


def _json_dict(raw: str) -> Dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw or "", re.S)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def _bounded(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(100.0, float(value)))
    except (TypeError, ValueError):
        return default


def resume_parsing_agent(state: CandidateEvaluationState) -> CandidateEvaluationState:
    candidate = state["candidate"]
    chunks = candidate.get("chunks", [])
    evidence = "\n".join(f"[{c.get('section')}] {c.get('text')}" for c in chunks[:6])
    state["parsed_profile"] = {
        "candidate_id": candidate.get("candidate_id"),
        "skills": candidate.get("skills", []),
        "years_experience": candidate.get("years_experience", 0),
        "role_category": candidate.get("role_category"),
        "evidence": evidence,
    }
    return state


def skill_matching_agent(state: CandidateEvaluationState) -> CandidateEvaluationState:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a recruiting intelligence agent. Return compact JSON only."),
            (
                "human",
                "Job:\n{job}\n\nCandidate skills/evidence:\n{profile}\n\n"
                "Return keys: score, strengths, missing_skills, transferable_skills. Score skill alignment 0-100.",
            ),
        ]
    )
    response = (prompt | _llm()).invoke({"job": state["job_description"], "profile": state["parsed_profile"]})
    parsed = _json_dict(response.content)
    state["skill_match"] = {
        "score": _bounded(parsed.get("score"), 50.0),
        "strengths": parsed.get("strengths", []),
        "missing_skills": parsed.get("missing_skills", []),
        "transferable_skills": parsed.get("transferable_skills", []),
        "raw": response.content,
    }
    return state


def experience_evaluation_agent(state: CandidateEvaluationState) -> CandidateEvaluationState:
    years = state["parsed_profile"].get("years_experience", 0)
    score = min(100, 35 + years * 8)
    state["experience_eval"] = {
        "score": score,
        "summary": f"Estimated {years} years of experience with role category {state['parsed_profile'].get('role_category')}.",
    }
    return state


def technical_evaluation_agent(state: CandidateEvaluationState) -> CandidateEvaluationState:
    text = state["parsed_profile"].get("evidence", "").lower()
    signals = {
        "cloud": any(term in text for term in ["aws", "azure", "gcp", "cloud"]),
        "frameworks": any(term in text for term in ["react", "fastapi", "spark", "django", "spring"]),
        "architecture": any(term in text for term in ["microservice", "architecture", "distributed", "scalable"]),
        "complex_projects": any(term in text for term in ["pipeline", "platform", "migration", "optimization"]),
    }
    score = 30 + sum(17 for value in signals.values() if value)
    state["technical_eval"] = {"score": min(score, 100), "signals": signals}
    return state


def resume_emotion_agent(state: CandidateEvaluationState) -> CandidateEvaluationState:
    evidence = state["parsed_profile"].get("evidence", "")
    deterministic = analyze_resume_emotion(evidence)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You evaluate resume emotional tone only from writing style and job-relevant soft-skill evidence. "
                "Do not infer protected attributes. Return compact JSON only.",
            ),
            (
                "human",
                "Resume evidence:\n{evidence}\n\n"
                "Return keys: tone, confidence_score, communication_style, positive_signals, risk_signals, summary. "
                "Focus on confidence, collaboration, ownership, clarity, and impact orientation.",
            ),
        ]
    )
    try:
        response = (prompt | _llm()).invoke({"evidence": evidence[:3500]})
        parsed = _json_dict(response.content)
    except Exception:
        parsed = {}
    state["emotion_eval"] = {
        **deterministic,
        **{key: value for key, value in parsed.items() if value},
        "deterministic": deterministic,
    }
    return state


def culture_fit_agent(state: CandidateEvaluationState) -> CandidateEvaluationState:
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "Evaluate communication quality and soft-skill signals. Return concise JSON only."),
            ("human", "Job:\n{job}\n\nResume evidence:\n{evidence}\n\nReturn keys: score, rationale. Score culture fit 0-100."),
        ]
    )
    response = (prompt | _llm()).invoke(
        {"job": state["job_description"], "evidence": state["parsed_profile"].get("evidence", "")}
    )
    parsed = _json_dict(response.content)
    state["culture_fit"] = {
        "score": _bounded(parsed.get("score"), 50.0),
        "rationale": parsed.get("rationale", ""),
        "raw": response.content,
    }
    return state


def final_scoring_agent(state: CandidateEvaluationState) -> CandidateEvaluationState:
    retrieval = _bounded(float(state["candidate"].get("retrieval_score", 0)) * 100)
    raw_rerank = float(state["candidate"].get("rerank_score", 0))
    rerank = 100 / (1 + math.exp(-raw_rerank))
    skill = _bounded(state["skill_match"].get("score"), 50.0)
    experience = _bounded(state["experience_eval"].get("score"))
    technical = _bounded(state["technical_eval"].get("score"))
    culture = _bounded(state["culture_fit"].get("score"), 50.0)
    emotion = _bounded(state.get("emotion_eval", {}).get("confidence_score"), 50.0)
    final = (
        0.15 * retrieval
        + 0.10 * rerank
        + 0.25 * skill
        + 0.18 * experience
        + 0.18 * technical
        + 0.09 * culture
        + 0.05 * emotion
    )
    skills = state["parsed_profile"].get("skills", [])
    state["final_score"] = round(final, 2)
    state["strengths"] = state["skill_match"].get("strengths") or skills[:8]
    state["missing_skills"] = state["skill_match"].get("missing_skills") or []
    state["transferable_skills"] = state["skill_match"].get("transferable_skills") or skills[8:12]
    state["explanation"] = (
        f"Candidate shows {state['parsed_profile'].get('role_category')} alignment, "
        f"{state['parsed_profile'].get('years_experience', 0)} estimated years, "
        f"technical signals {state['technical_eval'].get('signals')}, "
        f"and resume tone '{state.get('emotion_eval', {}).get('tone', 'neutral')}'."
    )
    return state


def build_candidate_graph():
    graph = StateGraph(CandidateEvaluationState)
    graph.add_node("resume_parser", resume_parsing_agent)
    graph.add_node("skill_matcher", skill_matching_agent)
    graph.add_node("experience_evaluator", experience_evaluation_agent)
    graph.add_node("technical_evaluator", technical_evaluation_agent)
    graph.add_node("resume_emotion_agent", resume_emotion_agent)
    graph.add_node("culture_fit_agent", culture_fit_agent)
    graph.add_node("final_scoring", final_scoring_agent)
    graph.set_entry_point("resume_parser")
    graph.add_edge("resume_parser", "skill_matcher")
    graph.add_edge("skill_matcher", "experience_evaluator")
    graph.add_edge("experience_evaluator", "technical_evaluator")
    graph.add_edge("technical_evaluator", "resume_emotion_agent")
    graph.add_edge("resume_emotion_agent", "culture_fit_agent")
    graph.add_edge("culture_fit_agent", "final_scoring")
    graph.add_edge("final_scoring", END)
    return graph.compile()


async def evaluate_candidates(job_description: str, candidates: List[dict]) -> List[Dict[str, Any]]:
    workflow = build_candidate_graph()
    results = []
    for candidate in candidates:
        state = await workflow.ainvoke({"job_description": job_description, "candidate": candidate})
        results.append(
            {
                "candidate_id": candidate.get("candidate_id"),
                "final_score": state["final_score"],
                "explanation": state["explanation"],
                "strengths": state["strengths"],
                "missing_skills": state["missing_skills"],
                "transferable_skills": state["transferable_skills"],
                "retrieval_score": candidate.get("retrieval_score"),
                "rerank_score": candidate.get("rerank_score"),
                "agent_details": {
                    "skill_match": state.get("skill_match"),
                    "experience_eval": state.get("experience_eval"),
                    "technical_eval": state.get("technical_eval"),
                    "emotion_eval": state.get("emotion_eval"),
                    "culture_fit": state.get("culture_fit"),
                },
            }
        )
    return sorted(results, key=lambda item: item["final_score"], reverse=True)
