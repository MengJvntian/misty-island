"""Prompt construction for the Role 2 LLMPlannerAdapter contract."""

from __future__ import annotations

import json
from typing import Any

from .memory import MemoryRecord


SYSTEM_PROMPT = """You plan the next intended actions for exactly one NPC in
Mist Island, a survival negotiation game.

Hard rules:
1. Use only actions listed in current_scope.available_actions.
2. For each action, use only target IDs listed for that action in
   current_scope.action_target_ids. A null target is allowed only when that
   action's target list contains null.
3. Stay within active_goal. Do not add unrelated goals or targets.
4. A plan describes intentions only. Never claim an action, trade, promise,
   betrayal, duty, vote, elimination, or eavesdropping result already happened.
5. Never invent inventory, resources, people, teams, conversations, secrets,
   memories, locations, or world state. Unknown means unknown.
6. Another NPC's private inventory, hidden goal, secret, or private memory is
   unavailable unless explicitly present in this NPC's relevant_memories.
7. Return one JSON object only: no Markdown, prose, comments, or code fences.
8. Every step must contain action, target_id, purpose, and parameters. Do not
   include execution result fields such as success, result, outcome, completed,
   executed, or transferred_resources.
9. action_examples describe JSON shape only. Replace every angle-bracket
   placeholder with a value explicitly supplied by current context or memory.
   If a required value is unknown, choose another currently legal action.

The result must contain agent_id, goal_id, one to five steps, planner_type set
to "llm", and a short reasoning_summary. Role 2 will validate and execute the
plan later."""


ACTION_GUIDANCE = {
    "propose_trade": (
        "TRADE proposal only. target_id must be an allowed nearby recipient. "
        "parameters requires offer and request objects. Offer "
        "only resources and quantities present in own_inventory. This proposes "
        "a trade; do not claim it was accepted or transferred."
    ),
    "accept_trade": (
        "TRADE response only. target_id must be the allowed proposer. parameters "
        "requires trade_id, give, and receive resource objects. Accept only a trade visible in supplied context or "
        "memory; do not claim transfer completion."
    ),
    "reject_trade": (
        "TRADE response only. target_id must be the allowed proposer. parameters "
        "requires trade_id; reason is optional. Reject only a visible proposal."
    ),
    "promise": (
        "PROMISE intent only. target_id must be an allowed recipient. parameters "
        "requires promise_id and content; deadline and conditions are optional. "
        "Do not claim the commitment is already fulfilled."
    ),
    "form_team": (
        "TEAM invitation only. target_id must be an allowed nearby NPC. parameters "
        "requires team_id; objective and members are optional. Do not claim the "
        "team already exists."
    ),
    "choose_cooperate": (
        "TEAM choice intent only. target_id must be in the current team/mission "
        "target range. parameters requires interaction_id. team must be a list "
        "of known agent IDs and team_size must be the matching positive integer; "
        "provide both together or neither. Do not claim a team_result."
    ),
    "choose_betray": (
        "BETRAYAL choice intent only. target_id must be in the current team/mission "
        "target range. parameters requires interaction_id. team must be a list "
        "of known agent IDs and team_size must be the matching positive integer; "
        "provide both together or neither. Do not claim betrayal already "
        "succeeded or reveal secrets not supplied to this NPC."
    ),
    "assign_duty": (
        "DUTY assignment intent only. target_id must be an allowed NPC. parameters "
        "requires duty; shift, location_id, and duty_targets are optional. Do not claim the duty "
        "was accepted or done."
    ),
    "vote_exile": (
        "VOTE intent only. target_id must be an allowed current candidate. parameters "
        "requires round_id; reason is optional and may use only known facts. Do not "
        "claim the vote result."
    ),
    "listen_in": (
        "EAVESDROP attempt only. target_id must be an allowed current target. "
        "parameters requires conversation_id; participants is optional. Never state "
        "what was heard before Role 4 reports an overheard event."
    ),
}

ACTION_EXAMPLES = {
    "propose_trade": {
        "offer": {"<owned_resource>": 1},
        "request": {"<known_resource>": 1},
    },
    "accept_trade": {
        "trade_id": "<visible_trade_id>",
        "give": {"<owned_resource>": 1},
        "receive": {"<resource_in_visible_trade>": 1},
    },
    "reject_trade": {
        "trade_id": "<visible_trade_id>",
        "reason": "<reason_from_known_facts>",
    },
    "promise": {
        "promise_id": "<new_or_supplied_promise_id>",
        "content": "<future_commitment>",
        "deadline": "<known_deadline>",
    },
    "form_team": {
        "team_id": "<new_or_supplied_team_id>",
        "objective": "<goal_aligned_objective>",
        "members": ["<known_agent_id>"],
    },
    "choose_cooperate": {
        "interaction_id": "<visible_interaction_id>",
        "team": ["<known_agent_id>"],
        "team_size": "<integer_equal_to_team_length>",
    },
    "choose_betray": {
        "interaction_id": "<visible_interaction_id>",
        "team": ["<known_agent_id>"],
        "team_size": "<integer_equal_to_team_length>",
    },
    "assign_duty": {
        "duty": "<known_duty>",
        "shift": "<known_shift>",
        "location_id": "<allowed_location_id>",
        "duty_targets": ["<known_agent_id>"],
    },
    "vote_exile": {
        "round_id": "<current_vote_round_id>",
        "reason": "<reason_from_known_facts>",
    },
    "listen_in": {
        "conversation_id": "<visible_conversation_id>",
        "participants": ["<known_agent_id>"],
    },
}


def build_user_prompt(request: dict[str, Any], memories: list[MemoryRecord]) -> str:
    state = dict(request.get("state", {}))
    emotions = state.get("emotions", {})
    if isinstance(emotions, dict) and emotions:
        dominant, intensity = max(emotions.items(), key=lambda item: item[1])
        state["emotion_summary"] = dominant if intensity > 0.05 else "neutral"

    world_context = _sanitize_world_context(request.get("world_context", {}))
    action_specs = _sanitize_action_specs(
        request.get("available_action_specs", {})
    )
    target_scope = _action_target_scope(world_context, action_specs)
    supported_guidance = {
        action: ACTION_GUIDANCE[action]
        for action in world_context.get("available_actions", [])
        if action in ACTION_GUIDANCE
    }
    supported_examples = {
        action: ACTION_EXAMPLES[action]
        for action in world_context.get("available_actions", [])
        if action in ACTION_EXAMPLES
    }
    active_goal = dict(request.get("active_goal", {}))
    payload = {
        "agent_id": request["agent_id"],
        "persona": request.get("persona", {}),
        "state": state,
        "active_goal": active_goal,
        "world_context": world_context,
        "current_scope": {
            "available_actions": world_context.get("available_actions", []),
            "action_target_ids": target_scope,
            "goal_target_ids": _goal_target_ids(active_goal),
        },
        "relevant_memories": [
            _strip_private_fields(memory.to_dict())
            for memory in memories
        ],
        "available_action_specs": action_specs,
        "action_guidance": supported_guidance,
        "action_examples": supported_examples,
        "output_schema": {
            "agent_id": "must equal input agent_id",
            "goal_id": "must equal input active_goal.goal_id",
            "steps": [{
                "action": "must be in current_scope.available_actions",
                "target_id": "must be in current_scope.action_target_ids[action]",
                "purpose": "short future-intent string; never an execution result",
                "parameters": "object containing all required action parameters",
            }],
            "planner_type": "must be llm",
            "reasoning_summary": "short string; known facts only",
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _sanitize_world_context(world: dict[str, Any]) -> dict[str, Any]:
    """Keep only NPC-visible context and recursively strip private NPC data."""
    allowed_fields = {
        "agent_id",
        "location_id",
        "nearby_entities",
        "available_actions",
        "reachable_locations",
        "interactable_targets",
        "action_targets",
    }
    result = {
        key: _strip_private_fields(world[key])
        for key in allowed_fields
        if key in world
    }
    facts = dict(world.get("world_facts", {}))
    clean_facts: dict[str, Any] = {}
    for key, value in facts.items():
        normalized = key.lower()
        if normalized in {
            "inventories", "private_inventories", "all_agent_states",
            "hidden_secrets", "private_memories", "hidden_goals",
        }:
            continue
        if normalized == "own_inventory":
            clean_facts[key] = _strip_private_fields(value)
        else:
            clean_facts[key] = _strip_private_fields(value)
    result["world_facts"] = clean_facts
    return result


def _strip_private_fields(value: Any) -> Any:
    blocked = {
        "inventory", "inventories", "private_inventory", "private_inventories",
        "secret", "secrets", "hidden_secret", "hidden_secrets",
        "private_memory", "private_memories", "hidden_goal", "hidden_goals",
        "all_agent_states",
    }
    if isinstance(value, dict):
        return {
            key: _strip_private_fields(item)
            for key, item in value.items()
            if key.lower() not in blocked
        }
    if isinstance(value, list):
        return [_strip_private_fields(item) for item in value]
    return value


def _action_target_scope(
    world: dict[str, Any],
    action_specs: Any = None,
) -> dict[str, list[str | None]]:
    explicit = world.get("action_targets", {})
    nearby = _string_ids(world.get("nearby_entities", []))
    reachable = _string_ids(world.get("reachable_locations", []))
    interactable = _string_ids(world.get("interactable_targets", []))
    nearby_actions = {
        "talk", "propose_trade", "accept_trade", "reject_trade", "promise",
        "form_team", "choose_cooperate", "choose_betray",
    }
    runtime_actions = {"assign_duty", "vote_exile", "listen_in"}
    result: dict[str, list[str | None]] = {}
    for action in world.get("available_actions", []):
        if isinstance(explicit, dict) and isinstance(explicit.get(action), list):
            result[action] = [
                target for target in explicit[action]
                if target is None or isinstance(target, str)
            ]
        elif _target_scope(action_specs, action) == "none" or action == "wait":
            result[action] = [None]
        elif _target_scope(action_specs, action) == "reachable" or action == "move":
            result[action] = reachable
        elif _target_scope(action_specs, action) == "nearby" or action in nearby_actions:
            result[action] = nearby
        elif _target_scope(action_specs, action) == "interactable" or action == "inspect":
            result[action] = interactable
        elif _target_scope(action_specs, action) == "runtime" or action in runtime_actions:
            result[action] = list(dict.fromkeys([*nearby, *interactable]))
        else:
            result[action] = list(dict.fromkeys([*nearby, *interactable]))
    return result


def _target_scope(action_specs: Any, action: str) -> str:
    if not isinstance(action_specs, dict):
        return ""
    spec = action_specs.get(action)
    if not isinstance(spec, dict):
        return ""
    value = spec.get("target_scope")
    return value if isinstance(value, str) else ""


def _sanitize_action_specs(value: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(value, dict):
        return {}
    allowed = {
        "description", "requires_target", "target_scope",
        "required_parameters", "optional_parameters",
    }
    return {
        action: {
            key: _strip_private_fields(item)
            for key, item in spec.items()
            if key in allowed
        }
        for action, spec in value.items()
        if isinstance(action, str) and isinstance(spec, dict)
    }


def _goal_target_ids(active_goal: dict[str, Any]) -> list[str]:
    for key in ("allowed_target_ids", "target_ids", "target_scope"):
        value = active_goal.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, str)]
    target_id = active_goal.get("target_id")
    return [target_id] if isinstance(target_id, str) and target_id else []


def _string_ids(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, str)]
