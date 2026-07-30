from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


TargetScope = Literal[
    "none",
    "nearby",
    "reachable",
    "interactable",
    "runtime",
]


@dataclass(frozen=True)
class ActionSpec:
    """Defines the structural contract for one plan action."""

    action: str
    requires_target: bool
    target_scope: TargetScope
    required_parameters: dict[str, type] = field(
        default_factory=dict
    )
    optional_parameters: dict[str, type] = field(
        default_factory=dict
    )
    description: str = ""


ACTION_SPECS: dict[str, ActionSpec] = {
    # Existing Role2 v0.1 actions.
    "talk": ActionSpec(
        action="talk",
        requires_target=True,
        target_scope="nearby",
        description="与附近实体交谈。",
    ),
    "move": ActionSpec(
        action="move",
        requires_target=True,
        target_scope="reachable",
        description="移动到当前可达地点。",
    ),
    "inspect": ActionSpec(
        action="inspect",
        requires_target=True,
        target_scope="interactable",
        description="检查当前可以交互的目标。",
    ),
    "wait": ActionSpec(
        action="wait",
        requires_target=False,
        target_scope="none",
        description="等待并观察环境变化。",
    ),

    # Role4 requested gameplay actions.
    "propose_trade": ActionSpec(
        action="propose_trade",
        requires_target=True,
        target_scope="nearby",
        required_parameters={
            "offer": dict,
            "request": dict,
        },
        optional_parameters={
            "trade_id": str,
            "message": str,
        },
        description="向附近 NPC 提出物品交易。",
    ),
    "accept_trade": ActionSpec(
        action="accept_trade",
        requires_target=True,
        target_scope="nearby",
        required_parameters={
            "trade_id": str,
            "give": dict,
            "receive": dict,
        },
        description="接受某个交易提议。",
    ),
    "reject_trade": ActionSpec(
        action="reject_trade",
        requires_target=True,
        target_scope="nearby",
        required_parameters={
            "trade_id": str,
        },
        optional_parameters={
            "reason": str,
        },
        description="拒绝某个交易提议。",
    ),
    "promise": ActionSpec(
        action="promise",
        requires_target=True,
        target_scope="nearby",
        required_parameters={
            "promise_id": str,
            "content": str,
        },
        optional_parameters={
            "deadline": str,
            "conditions": dict,
        },
        description="向另一个 NPC 作出承诺。",
    ),
    "form_team": ActionSpec(
        action="form_team",
        requires_target=True,
        target_scope="nearby",
        required_parameters={
            "team_id": str,
        },
        optional_parameters={
            "objective": str,
            "members": list,
        },
        description="邀请另一个 NPC 组成队伍。",
    ),
    "choose_cooperate": ActionSpec(
        action="choose_cooperate",
        requires_target=True,
        target_scope="nearby",
        required_parameters={
            "interaction_id": str,
        },
        optional_parameters={
            "team": list,
            "team_size": int,
        },
        description="在一次合作或背叛选择中选择合作。",
    ),
    "choose_betray": ActionSpec(
        action="choose_betray",
        requires_target=True,
        target_scope="nearby",
        required_parameters={
            "interaction_id": str,
        },
        optional_parameters={
            "team": list,
            "team_size": int,
        },
        description="在一次合作或背叛选择中选择背叛。",
    ),
    "assign_duty": ActionSpec(
        action="assign_duty",
        requires_target=True,
        target_scope="runtime",
        required_parameters={
            "duty": str,
        },
        optional_parameters={
            "shift": str,
            "location_id": str,
            "duty_targets": list,
        },
        description="为某个 NPC 分配值班或任务。",
    ),
    "vote_exile": ActionSpec(
        action="vote_exile",
        requires_target=True,
        target_scope="runtime",
        required_parameters={
            "round_id": str,
        },
        optional_parameters={
            "reason": str,
        },
        description="在指定投票轮次中投票放逐目标 NPC。",
    ),
    "listen_in": ActionSpec(
        action="listen_in",
        requires_target=True,
        target_scope="runtime",
        required_parameters={
            "conversation_id": str,
        },
        optional_parameters={
            "participants": list,
        },
        description="尝试偷听一次对话。",
    ),
}


def get_action_spec(action: str) -> ActionSpec | None:
    """Return an action contract, or None for an unknown action."""

    return ACTION_SPECS.get(action)


def list_supported_actions() -> list[str]:
    """Return all registered action names in stable order."""

    return list(ACTION_SPECS)


def build_available_action_specs(
    available_actions: list[str],
) -> dict[str, dict[str, Any]]:
    """Serialize contracts for actions enabled by the world."""

    result: dict[str, dict[str, Any]] = {}

    for action in available_actions:
        spec = get_action_spec(action)

        # 世界可能包含 Role2 尚未支持的动作。
        # 这种动作不应发送给 LLM 作为合法选项。
        if spec is None:
            continue

        result[action] = {
            "description": spec.description,
            "requires_target": spec.requires_target,
            "target_scope": spec.target_scope,
            "required_parameters": {
                name: parameter_type.__name__
                for name, parameter_type
                in spec.required_parameters.items()
            },
            "optional_parameters": {
                name: parameter_type.__name__
                for name, parameter_type
                in spec.optional_parameters.items()
            },
        }

    return result
