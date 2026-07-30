from __future__ import annotations

from .action_specs import ActionSpec, get_action_spec
from .models import Plan, PlanValidationResult, WorldContext


class PlanValidator:
    MAX_STEPS = 5

    def validate(
        self,
        plan: Plan,
        world: WorldContext,
    ) -> PlanValidationResult:
        errors: list[str] = []

        if plan.agent_id != world.agent_id:
            errors.append(
                "plan.agent_id does not match world.agent_id"
            )

        if not plan.steps:
            errors.append(
                "plan must contain at least one step"
            )

        if len(plan.steps) > self.MAX_STEPS:
            errors.append(
                f"plan contains more than {self.MAX_STEPS} steps"
            )

        for index, step in enumerate(plan.steps):
            prefix = f"step[{index}]"

            # 世界系统先决定当前动作是否可用。
            if step.action not in world.available_actions:
                errors.append(
                    f"{prefix}: action "
                    f"'{step.action}' is not available"
                )
                continue

            # Role2 只接受已经定义合同的动作。
            spec = get_action_spec(step.action)
            if spec is None:
                errors.append(
                    f"{prefix}: action "
                    f"'{step.action}' is not supported"
                )
                continue

            self._validate_target(
                spec=spec,
                target_id=step.target_id,
                world=world,
                prefix=prefix,
                errors=errors,
            )

            self._validate_parameters(
                spec=spec,
                parameters=step.parameters,
                prefix=prefix,
                errors=errors,
            )

        return PlanValidationResult(
            is_valid=not errors,
            errors=errors,
        )

    @staticmethod
    def _validate_target(
        spec: ActionSpec,
        target_id: str | None,
        world: WorldContext,
        prefix: str,
        errors: list[str],
    ) -> None:
        if spec.requires_target and not target_id:
            errors.append(
                f"{prefix}: {spec.action} requires target_id"
            )
            return

        if (
            not spec.requires_target
            and target_id is not None
        ):
            errors.append(
                f"{prefix}: {spec.action} "
                "must not contain target_id"
            )
            return

        if target_id is None:
            return

        if (
            spec.target_scope == "nearby"
            and target_id not in world.nearby_entities
        ):
            errors.append(
                f"{prefix}: target "
                f"'{target_id}' is not nearby"
            )

        elif (
            spec.target_scope == "reachable"
            and target_id not in world.reachable_locations
        ):
            errors.append(
                f"{prefix}: location "
                f"'{target_id}' is not reachable"
            )

        elif (
            spec.target_scope == "interactable"
            and target_id not in world.interactable_targets
        ):
            errors.append(
                f"{prefix}: target "
                f"'{target_id}' is not interactable"
            )

        # target_scope == "runtime" 时，
        # Role2 只确认 target_id 已填写。
        # 目标是否真实存在、是否允许交互，
        # 由 Role4 的运行时世界继续校验。

    @staticmethod
    def _validate_parameters(
        spec: ActionSpec,
        parameters: object,
        prefix: str,
        errors: list[str],
    ) -> None:
        if not isinstance(parameters, dict):
            errors.append(
                f"{prefix}: parameters must be a dictionary"
            )
            return

        for name, expected_type in (
            spec.required_parameters.items()
        ):
            if name not in parameters:
                errors.append(
                    f"{prefix}: missing required parameter "
                    f"'{name}'"
                )
                continue

            value = parameters[name]
            if not isinstance(value, expected_type):
                errors.append(
                    f"{prefix}: parameter '{name}' "
                    f"must be {expected_type.__name__}"
                )

        for name, expected_type in (
            spec.optional_parameters.items()
        ):
            if name not in parameters:
                continue

            value = parameters[name]
            if not isinstance(value, expected_type):
                errors.append(
                    f"{prefix}: parameter '{name}' "
                    f"must be {expected_type.__name__}"
                )
