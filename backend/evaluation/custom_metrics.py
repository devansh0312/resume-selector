import re
from typing import Any, Dict, Iterable, List


SOFT_SKILL_TERMS = [
    "communication",
    "collaboration",
    "leadership",
    "stakeholder",
    "mentoring",
    "ownership",
    "cross-functional",
    "presentation",
]


def extract_required_skills(job_description: str, known_skills: Iterable[str]) -> List[str]:
    text = (job_description or "").lower()
    return sorted({skill for skill in known_skills if re.search(rf"\b{re.escape(skill.lower())}\b", text)})


def skill_coverage(required_skills: List[str], candidate_skills: List[str]) -> Dict[str, Any]:
    required = {skill.lower(): skill for skill in required_skills}
    candidate = {skill.lower() for skill in candidate_skills}
    covered = [display for key, display in required.items() if key in candidate]
    missing = [display for key, display in required.items() if key not in candidate]
    score = len(covered) / len(required) if required else 0.0
    return {"score": round(score, 4), "covered": covered, "missing": missing}


def experience_fit(required_years: int | None, candidate_years: int) -> Dict[str, Any]:
    if required_years is None or required_years <= 0:
        return {"score": 0.5, "gap": None, "label": "not_specified"}
    gap = candidate_years - required_years
    if gap >= 0:
        score = min(1.0, 0.8 + min(gap, 5) * 0.04)
    else:
        score = max(0.0, 1.0 + gap * 0.15)
    return {"score": round(score, 4), "gap": gap, "label": "meets" if gap >= 0 else "under"}


def culture_match_proxy(resume_text: str) -> Dict[str, Any]:
    text = (resume_text or "").lower()
    matched = [term for term in SOFT_SKILL_TERMS if term in text]
    score = min(1.0, len(matched) / 4)
    return {"score": round(score, 4), "signals": matched}


def diversity_at_k(results: List[dict], field: str = "role_category", k: int = 10) -> Dict[str, Any]:
    top = results[:k]
    values = [item.get(field) or "Unknown" for item in top]
    unique = sorted(set(values))
    return {
        "score": round(len(unique) / len(values), 4) if values else 0.0,
        "unique_values": unique,
        "field": field,
        "k": k,
    }


def ranking_stability(previous: List[str], current: List[str], k: int = 10) -> float:
    old = previous[:k]
    new = current[:k]
    return round(len(set(old).intersection(new)) / len(old), 4) if old else 0.0
