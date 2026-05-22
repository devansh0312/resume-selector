import re
from dataclasses import dataclass
from typing import List


ROLE_TERMS = [
    "engineer",
    "developer",
    "scientist",
    "analyst",
    "architect",
    "manager",
    "designer",
    "consultant",
    "administrator",
]

TECH_TERMS = [
    "python",
    "java",
    "javascript",
    "react",
    "sql",
    "spark",
    "aws",
    "azure",
    "gcp",
    "docker",
    "kubernetes",
    "machine learning",
    "fastapi",
    "api",
    "nlp",
    "data",
]


@dataclass
class JobPromptAnalysis:
    is_specific: bool
    score: int
    missing_fields: List[str]
    clarifying_questions: List[str]


def analyze_job_description(text: str) -> JobPromptAnalysis:
    normalized = re.sub(r"\s+", " ", (text or "").strip().lower())
    words = re.findall(r"[a-zA-Z+#.]+", normalized)
    missing: List[str] = []
    questions: List[str] = []
    score = 0

    if len(words) >= 35:
        score += 25
    else:
        missing.append("responsibilities")
        questions.append("What are the main responsibilities or day-to-day tasks for this role?")

    if any(term in normalized for term in ROLE_TERMS):
        score += 20
    else:
        missing.append("role_title")
        questions.append("What exact role title or seniority should we screen for?")

    matched_tech = [term for term in TECH_TERMS if term in normalized]
    if len(matched_tech) >= 3:
        score += 25
    else:
        missing.append("required_skills")
        questions.append("Which must-have technical skills, tools, or domains should candidates have?")

    if re.search(r"\b\d+\+?\s*(years|yrs|yoe)\b", normalized) or "senior" in normalized or "junior" in normalized:
        score += 15
    else:
        missing.append("experience_level")
        questions.append("How many years of experience or what seniority level is expected?")

    if any(term in normalized for term in ["degree", "bachelor", "master", "phd", "certification", "certified"]):
        score += 10
    else:
        questions.append("Are there education, certification, location, or industry constraints?")

    if any(term in normalized for term in ["must", "required", "nice to have", "preferred", "bonus"]):
        score += 5

    return JobPromptAnalysis(
        is_specific=score >= 60 and len(missing) <= 2,
        score=score,
        missing_fields=missing,
        clarifying_questions=questions[:4],
    )
