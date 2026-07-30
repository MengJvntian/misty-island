from __future__ import annotations

from .models import (
    AgentState,
    Goal,
    Plan,
    PlanStep,
    ReplanResult,
    WorldContext,
)
from .plan_validator import PlanValidator
from .planner import PlannerProtocol


class FallbackPlanner:
    """Create a safe minimal plan when normal planning fails."""

    def generate_plan(
        self,
        agent_id: str,
        active_goal: Goal,
        state: AgentState,
        world: WorldContext,
    ) -> Plan:
        if "wait" in world.available_actions:
            steps = [
                PlanStep(
                    action="wait",
                    target_id=None,
                    purpose="当前计划不可执行，暂时等待并观察环境变化。",
                )
            ]
        elif "talk" in world.available_actions and world.nearby_entities:
            steps = [
                PlanStep(
                    action="talk",
                    target_id=world.nearby_entities[0],
                    purpose="通过交流获取更多信息后再规划。",
                    parameters={"intent": "request_information"},
                )
            ]
        else:
            steps = []

        return Plan(
            agent_id=agent_id,
            goal_id=active_goal.goal_id,
            steps=steps,
            planner_type="fallback",
            reasoning_summary="主规划不可执行，使用安全兜底策略。",
        )


class ReplanningService:
    def __init__(
        self,
        primary_planner: PlannerProtocol,
        validator: PlanValidator,
        fallback_planner: PlannerProtocol | None = None,
    ) -> None:
        self.primary_planner = primary_planner
        self.validator = validator
        self.fallback_planner = fallback_planner or FallbackPlanner()

    def recover_plan(
        self,
        existing_plan: Plan,
        active_goal: Goal,
        state: AgentState,
        world: WorldContext,
        original_validation=None,
    ) -> ReplanResult:
        if original_validation is None:
            original_validation = self.validator.validate(
                existing_plan,
                world,
            )

        if original_validation.is_valid:
            return ReplanResult(
                original_plan=existing_plan,
                original_validation=original_validation,
                final_plan=existing_plan,
                final_validation=original_validation,
                replanned=False,
                used_fallback=False,
                reason="原计划在当前世界状态下仍然有效。",
            )

        planner_error = None
        try:
            new_plan = self.primary_planner.generate_plan(
                agent_id=state.agent_id,
                active_goal=active_goal,
                state=state,
                world=world,
            )
            new_validation = self.validator.validate(new_plan, world)
        except Exception as exc:
            planner_error = f"{type(exc).__name__}: {exc}"
            new_plan = None
            new_validation = None

        if new_validation is not None and new_validation.is_valid:
            return ReplanResult(
                original_plan=existing_plan,
                original_validation=original_validation,
                final_plan=new_plan,
                final_validation=new_validation,
                replanned=True,
                used_fallback=False,
                reason="世界发生变化，已由主规划器生成新的合法计划。",
            )

        fallback_plan = self.fallback_planner.generate_plan(
            agent_id=state.agent_id,
            active_goal=active_goal,
            state=state,
            world=world,
        )
        fallback_validation = self.validator.validate(
            fallback_plan,
            world,
        )

        return ReplanResult(
            original_plan=existing_plan,
            original_validation=original_validation,
            final_plan=fallback_plan,
            final_validation=fallback_validation,
            replanned=True,
            used_fallback=True,
            reason=(
                "主规划器异常，已切换到兜底规划器：" + planner_error
                if planner_error is not None
                else "主规划器仍未产生合法计划，已切换到兜底规划器。"
            ),
        )
