from __future__ import annotations

from typing import Any

from .models import (
    AgentState,
    Goal,
    GoalEvaluationResult,
    GoalStatus,
    WorldContext,
)


class GoalEvaluator:
    """Evaluate goal success and failure conditions."""

    def evaluate(
        self,
        goal: Goal,
        state: AgentState,
        world: WorldContext,
    ) -> GoalEvaluationResult:
        if goal.status in {GoalStatus.COMPLETED, GoalStatus.FAILED}:
            return GoalEvaluationResult(
                goal_id=goal.goal_id,
                previous_status=goal.status,
                new_status=goal.status,
                reason="目标已经处于终止状态，无需再次评估。",
            )

        # Failure takes precedence if success and failure happen together.
        for condition in goal.failure_conditions:
            if self._matches(condition, state, world):
                return GoalEvaluationResult(
                    goal_id=goal.goal_id,
                    previous_status=goal.status,
                    new_status=GoalStatus.FAILED,
                    reason="目标失败条件已满足。",
                    matched_condition=dict(condition),
                )

        for condition in goal.success_conditions:
            if self._matches(condition, state, world):
                return GoalEvaluationResult(
                    goal_id=goal.goal_id,
                    previous_status=goal.status,
                    new_status=GoalStatus.COMPLETED,
                    reason="目标成功条件已满足。",
                    matched_condition=dict(condition),
                )

        return GoalEvaluationResult(
            goal_id=goal.goal_id,
            previous_status=goal.status,
            new_status=goal.status,
            reason="当前没有满足目标的成功或失败条件。",
        )

    def _matches(
        self,
        condition: dict[str, Any],
        state: AgentState,
        world: WorldContext,
    ) -> bool:
        condition_type = str(condition.get("type", ""))

        if condition_type == "world_fact_true":
            key = str(condition.get("key", ""))
            return bool(world.world_facts.get(key, False))

        if condition_type == "world_fact_equals":
            key = str(condition.get("key", ""))
            return world.world_facts.get(key) == condition.get("value")

        if condition_type == "player_suspicion_below":
            target_id = str(condition.get("target_id", "player"))
            threshold = float(condition.get("value", 0.0))
            relationship = state.relationships.get(target_id)
            return (
                relationship is not None
                and relationship.suspicion < threshold
            )

        if condition_type == "task_state_is":
            return state.task_state == condition.get("value")

        if condition_type == "location_is":
            return state.location_id == condition.get("value")

        return False
