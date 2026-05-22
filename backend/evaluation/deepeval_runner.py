from typing import Iterable

from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric
from deepeval.test_case import LLMTestCase


def evaluate_candidate_explanations(cases: Iterable[dict]) -> object:
    test_cases = [
        LLMTestCase(
            input=case["job_description"],
            actual_output=case["explanation"],
            retrieval_context=case.get("evidence", []),
            expected_output=case.get("expected", ""),
        )
        for case in cases
    ]
    return evaluate(
        test_cases,
        metrics=[
            AnswerRelevancyMetric(threshold=0.7),
            FaithfulnessMetric(threshold=0.7),
            HallucinationMetric(threshold=0.3),
        ],
    )


def ranking_consistency_at_k(previous: list[str], current: list[str], k: int = 10) -> float:
    old = previous[:k]
    new = current[:k]
    if not old:
        return 0.0
    return len(set(old).intersection(new)) / len(old)
