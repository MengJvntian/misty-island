from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable, Protocol
from .action_specs import (
    build_available_action_specs,
    get_action_spec,
)


from .models import (
    AgentState,
    Goal,
    Persona,
    Plan,
    PlanStep,
    WorldContext,
)


class PlannerProtocol(Protocol):
    def generate_plan(
        self,
        agent_id: str,
        active_goal: Goal,
        state: AgentState,
        world: WorldContext,
    ) -> Plan:
        ...


class RuleBasedPlanner:
    """Generate a small executable plan without calling an LLM."""

    def generate_plan(
        self,
        agent_id: str,
        active_goal: Goal,
        state: AgentState,
        world: WorldContext,
    ) -> Plan:
        if agent_id != state.agent_id or agent_id != world.agent_id:
            raise ValueError(
                "agent_id must match state.agent_id and world.agent_id"
            )

        steps = self._plan_from_metadata(active_goal, world)
        reason = "根据目标配置中的 plan_template 生成通用规则计划。"

        if not steps:
            steps = [self._wait_step("当前环境中没有可执行的安全动作。")]
            reason = "未找到可执行动作，采用等待策略。"

        return Plan(
            agent_id=agent_id,
            goal_id=active_goal.goal_id,
            steps=steps,
            planner_type="rule_based",
            reasoning_summary=reason,
        )

    def _plan_from_metadata(
        self,
        active_goal: Goal,
        world: WorldContext,
    ) -> list[PlanStep]:
        raw_template = active_goal.metadata.get("plan_template", [])
        if not isinstance(raw_template, list):
            return []

        steps: list[PlanStep] = []
        for raw_step in raw_template:
            if not isinstance(raw_step, dict):
                continue

            step = PlanStep(
                action=str(raw_step.get("action", "")),
                target_id=raw_step.get("target_id"),
                purpose=str(raw_step.get("purpose", "")),
                parameters=dict(raw_step.get("parameters", {})),
            )
            if self._is_step_available(step, world):
                steps.append(step)

        return steps

    @staticmethod
    def _is_step_available(
            step: PlanStep,
            world: WorldContext,
    ) -> bool:
        # 世界系统必须明确开放这个动作。
        if step.action not in world.available_actions:
            return False

        # Role2 必须已经注册这个动作合同。
        spec = get_action_spec(step.action)
        if spec is None:
            return False

        # 检查 target_id 是否符合合同。
        if spec.requires_target and not step.target_id:
            return False

        if (
                not spec.requires_target
                and step.target_id is not None
        ):
            return False

        if step.target_id is not None:
            if (
                    spec.target_scope == "nearby"
                    and step.target_id not in world.nearby_entities
            ):
                return False

            if (
                    spec.target_scope == "reachable"
                    and step.target_id
                    not in world.reachable_locations
            ):
                return False

            if (
                    spec.target_scope == "interactable"
                    and step.target_id
                    not in world.interactable_targets
            ):
                return False

            # runtime 目标由 Role4 在执行阶段进一步确认。

        # 检查参数容器。
        if not isinstance(step.parameters, dict):
            return False

        # 检查必填参数。
        for name, expected_type in (
                spec.required_parameters.items()
        ):
            if name not in step.parameters:
                return False

            if not isinstance(
                    step.parameters[name],
                    expected_type,
            ):
                return False

        # 检查已提供的可选参数。
        for name, expected_type in (
                spec.optional_parameters.items()
        ):
            if name not in step.parameters:
                continue

            if not isinstance(
                    step.parameters[name],
                    expected_type,
            ):
                return False

        return True

    @staticmethod
    def _wait_step(purpose: str) -> PlanStep:
        return PlanStep(
            action="wait",
            target_id=None,
            purpose=purpose,
        )


class LLMPlannerAdapter:
    """Adapter reserved for Role 3's LLM planning implementation.

    The adapter does not call any model by itself. It converts our internal
    data into one stable request dictionary, calls the injected function,
    then converts the returned dictionary into a Plan.
    """

    def __init__(
        self,
        generate_callable: Callable[[dict[str, Any]], Plan | dict[str, Any]],
    ) -> None:
        self._generate_callable = generate_callable
        self._personas: dict[str, Persona] = {}

    def register_persona(self, persona: Persona) -> None:
        self._personas[persona.agent_id] = deepcopy(persona)

    def generate_plan(
        self,
        agent_id: str,
        active_goal: Goal,
        state: AgentState,
        world: WorldContext,
    ) -> Plan:
        persona = self._personas.get(agent_id)
        request = {
            "interface_version": "0.2",
            "agent_id": agent_id,
            "persona": (
                persona.to_dict() if persona is not None else None
            ),
            "state": state.to_dict(),
            "active_goal": active_goal.to_dict(),
            "world_context": world.to_dict(),
            "available_action_specs": build_available_action_specs(
                world.available_actions
            ),
        }

        response = self._generate_callable(request)
        if isinstance(response, Plan):
            plan = response
        elif isinstance(response, dict):
            plan = self._parse_plan(response)
        else:
            raise TypeError(
                "LLM planner callable must return Plan or dict"
            )

        if plan.agent_id != agent_id:
            raise ValueError("LLM plan agent_id does not match request")
        if plan.goal_id != active_goal.goal_id:
            raise ValueError("LLM plan goal_id does not match active goal")

        return plan

    @staticmethod
    def _parse_plan(data: dict[str, Any]) -> Plan:
        raw_steps = data.get("steps", [])
        if not isinstance(raw_steps, list):
            raise ValueError("LLM plan steps must be a list")

        steps = [
            PlanStep(
                action=str(raw_step["action"]),
                target_id=raw_step.get("target_id"),
                purpose=str(raw_step.get("purpose", "")),
                parameters=dict(raw_step.get("parameters", {})),
            )
            for raw_step in raw_steps
        ]

        return Plan(
            agent_id=str(data["agent_id"]),
            goal_id=str(data["goal_id"]),
            steps=steps,
            planner_type=str(data.get("planner_type", "llm")),
            reasoning_summary=str(
                data.get("reasoning_summary", "")
            ),
        )
