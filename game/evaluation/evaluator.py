from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvaluationResult:
    """Role 4 evaluation record for integration-level outcomes."""

    subject_id: str
    metric: str
    score: float
    passed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be in [0.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IntegrationEvaluator:
    """Basic evaluation framework for Role 4.

    It evaluates adapter results rather than Role 2 goals directly. Role 2 still
    owns goal evaluation through process_feedback().
    """

    def __init__(self) -> None:
        self._results: list[EvaluationResult] = []

    def record_action_result(
        self,
        agent_id: str,
        action: str,
        success: bool,
        reason: str,
        details: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        result = EvaluationResult(
            subject_id=agent_id,
            metric=f"action.{action}",
            score=1.0 if success else 0.0,
            passed=success,
            reason=reason,
            details=details or {},
        )
        self._results.append(result)
        return result

    def summarize(self) -> dict[str, Any]:
        total = len(self._results)
        passed = sum(1 for result in self._results if result.passed)
        return {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": passed / total if total else 1.0,
        }

    def results(self) -> list[EvaluationResult]:
        return list(self._results)
