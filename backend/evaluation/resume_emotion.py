import re
from typing import Any, Dict, List


EMOTION_SIGNALS = {
    "confident": [
        "led",
        "owned",
        "delivered",
        "achieved",
        "improved",
        "launched",
        "designed",
        "architected",
        "drove",
    ],
    "collaborative": [
        "collaborated",
        "partnered",
        "cross-functional",
        "stakeholders",
        "team",
        "mentored",
        "supported",
    ],
    "analytical": [
        "analyzed",
        "optimized",
        "measured",
        "evaluated",
        "experimented",
        "debugged",
        "benchmarked",
    ],
    "growth_oriented": [
        "learned",
        "adapted",
        "upskilled",
        "certified",
        "trained",
        "improved",
        "progressed",
    ],
    "impact_focused": [
        "reduced",
        "increased",
        "saved",
        "scaled",
        "revenue",
        "latency",
        "cost",
        "conversion",
        "efficiency",
    ],
}

RISK_SIGNALS = [
    "responsible for",
    "worked on",
    "helped with",
    "basic knowledge",
    "familiar with",
    "exposure to",
]


def _hits(text: str, terms: List[str]) -> List[str]:
    return [term for term in terms if re.search(rf"\b{re.escape(term)}\b", text)]


def analyze_resume_emotion(resume_text: str) -> Dict[str, Any]:
    text = re.sub(r"\s+", " ", (resume_text or "").lower())
    signal_hits = {label: _hits(text, terms) for label, terms in EMOTION_SIGNALS.items()}
    scores = {label: min(100, len(hits) * 22) for label, hits in signal_hits.items()}
    risk_hits = _hits(text, RISK_SIGNALS)
    confidence_score = min(100, round(sum(scores.values()) / max(len(scores), 1) + max(0, 20 - len(risk_hits) * 5)))
    dominant = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    tone = dominant[0][0] if dominant and dominant[0][1] > 0 else "neutral"
    communication_style = "impact-oriented" if scores.get("impact_focused", 0) >= 40 else "descriptive"
    if scores.get("collaborative", 0) >= 40:
        communication_style = "collaborative"

    return {
        "tone": tone,
        "confidence_score": confidence_score,
        "communication_style": communication_style,
        "emotion_scores": scores,
        "positive_signals": {label: hits for label, hits in signal_hits.items() if hits},
        "risk_signals": risk_hits,
        "summary": (
            f"Resume tone appears {tone} with a {communication_style} communication style. "
            f"Confidence score: {confidence_score}/100."
        ),
    }
