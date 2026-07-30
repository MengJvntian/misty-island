from __future__ import annotations

from copy import deepcopy

from .models import (
    AgentState,
    Goal,
    GoalEvaluationResult,
    GoalStatus,
    clamp,
)


class GoalManager:
    def __init__(self) -> None:
        self._goals: dict[str, dict[str, Goal]] = {}

    def register_goals(
        self,
        agent_id: str,
        goals: list[Goal],
    ) -> None:
        if agent_id in self._goals:
            raise ValueError(
                f"Goals already registered for agent: {agent_id}"
            )

        goal_map: dict[str, Goal] = {}
        for goal in goals:
            if goal.goal_id in goal_map:
                raise ValueError(
                    f"Duplicate goal_id for {agent_id}: {goal.goal_id}"
                )
            goal_map[goal.goal_id] = deepcopy(goal)

        self._goals[agent_id] = goal_map

    def get_goals(self, agent_id: str) -> list[Goal]:
        try:
            return [
                deepcopy(goal)
                for goal in self._goals[agent_id].values()
            ]
        except KeyError as exc:
            raise KeyError(
                f"No goals registered for agent: {agent_id}"
            ) from exc

    def get_goal(
        self,
        agent_id: str,
        goal_id: str,
    ) -> Goal:
        try:
            return deepcopy(self._goals[agent_id][goal_id])
        except KeyError as exc:
            raise KeyError(
                f"Unknown goal {goal_id} for agent {agent_id}"
            ) from exc


    def get_active_goal(
        self,
        agent_id: str,
    ) -> Goal | None:
        if agent_id not in self._goals:
            raise KeyError(
                f"No goals registered for agent: {agent_id}"
            )

        for goal in self._goals[agent_id].values():
            if goal.status == GoalStatus.ACTIVE:
                return deepcopy(goal)

        return None

    def calculate_priority(
        self,
        goal: Goal,
        state: AgentState,
    ) -> float:
        score = goal.base_priority

        for emotion, weight in goal.emotion_weights.items():
            score += state.emotions.get(emotion, 0.0) * weight

        score += goal.task_state_bonus.get(state.task_state, 0.0)

        return round(clamp(score), 4)

    def get_ranked_goals(
        self,
        agent_id: str,
        state: AgentState,
    ) -> list[dict[str, object]]:
        goals = self.get_goals(agent_id)

        ranked = [
            {
                "goal_id": goal.goal_id,
                "description": goal.description,
                "status": goal.status.value,
                "score": self.calculate_priority(goal, state),
            }
            for goal in goals
            if goal.status not in {
                GoalStatus.COMPLETED,
                GoalStatus.FAILED,
                GoalStatus.PAUSED,
            }
        ]

        return sorted(
            ranked,
            key=lambda item: float(item["score"]),
            reverse=True,
        )

    def select_active_goal(
        self,
        agent_id: str,
        state: AgentState,
    ) -> Goal:
        if agent_id not in self._goals:
            raise KeyError(
                f"No goals registered for agent: {agent_id}"
            )

        ranked = self.get_ranked_goals(agent_id, state)
        if not ranked:
            raise ValueError(
                f"No selectable goals for agent: {agent_id}"
            )

        selected_id = str(ranked[0]["goal_id"])

        for goal in self._goals[agent_id].values():
            if goal.status == GoalStatus.ACTIVE:
                goal.status = GoalStatus.INACTIVE

        selected = self._goals[agent_id][selected_id]
        selected.status = GoalStatus.ACTIVE

        return deepcopy(selected)

    def pause_all_goals(self, agent_id: str) -> None:
        """Pause every unfinished goal for an inactive agent."""
        if agent_id not in self._goals:
            raise KeyError(
                f"No goals registered for agent: {agent_id}"
            )

        for goal in self._goals[agent_id].values():
            if goal.status not in {
                GoalStatus.COMPLETED,
                GoalStatus.FAILED,
            }:
                goal.status = GoalStatus.PAUSED

    def apply_evaluation(
        self,
        agent_id: str,
        result: GoalEvaluationResult,
    ) -> None:
        self.set_status(
            agent_id=agent_id,
            goal_id=result.goal_id,
            status=result.new_status,
        )

    def set_status(
        self,
        agent_id: str,
        goal_id: str,
        status: GoalStatus,
    ) -> None:
        try:
            self._goals[agent_id][goal_id].status = status
        except KeyError as exc:
            raise KeyError(
                f"Unknown goal {goal_id} for agent {agent_id}"
            ) from exc
