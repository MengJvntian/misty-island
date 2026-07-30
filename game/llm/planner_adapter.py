"""Synchronous bridge from Role 2 planning requests to memory-aware LLM plans."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Iterable

from .llm_client import ChatClient
from .memory import MemoryStore
from .prompt import (
    SYSTEM_PROMPT,
    _action_target_scope,
    _goal_target_ids,
    build_user_prompt,
)


REQUIRED_ACTION_PARAMETERS: dict[str, tuple[str, ...]] = {
    "propose_trade": ("offer", "request"),
    "accept_trade": ("trade_id", "give", "receive"),
    "reject_trade": ("trade_id",),
    "promise": ("promise_id", "content"),
    "form_team": ("team_id",),
    "choose_cooperate": ("interaction_id",),
    "choose_betray": ("interaction_id",),
    "assign_duty": ("duty",),
    "vote_exile": ("round_id",),
    "listen_in": ("conversation_id",),
}

FORBIDDEN_RESULT_KEYS = {
    "success", "result", "outcome", "completed", "executed",
    "transferred_resources", "heard_information",
}

COMPLETION_CLAIMS = (
    "already completed", "already succeeded", "has completed", "has succeeded",
    "trade completed", "promise fulfilled", "heard that",
    "已经完成", "已完成", "已经成功", "交易成功", "承诺已履行",
    "偷听到", "已经背叛", "投票结果是",
)

ROLE3_SNAPSHOT_VERSION = "role3-runtime.v1"


@dataclass
class PlannerLog:
    agent_id: str
    raw_response: str
    error: str | None
    used_fallback: bool


class Role3Planner:
    def __init__(self, memory: MemoryStore, client: ChatClient) -> None:
        self.memory = memory
        self.client = client
        self.logs: list[PlannerLog] = []
        self.event_cursor = 0
        self._consumed_event_ids: set[str] = set()

    def record_event(
        self,
        event: dict[str, Any],
        affected_agent_ids: list[str],
        tags: list[str] | None = None,
    ) -> list[str]:
        event_id = _event_id(event)
        sequence = _event_sequence(event)
        if event_id and event_id in self._consumed_event_ids:
            return []
        if sequence is not None and sequence <= self.event_cursor:
            return []

        recipients = self._memory_recipients(event, affected_agent_ids)
        for agent_id in recipients:
            self.memory.add_event(agent_id, event, tags or [])
        if event_id:
            self._consumed_event_ids.add(event_id)
        if sequence is not None:
            self.event_cursor = sequence
        return recipients

    def export_snapshot(self) -> dict[str, Any]:
        """Expose Role3-owned state for Role4's cross-role snapshot envelope."""
        return {
            "schema_version": ROLE3_SNAPSHOT_VERSION,
            "event_cursor": self.event_cursor,
            "consumed_event_ids": sorted(self._consumed_event_ids),
            "memory": self.memory.export_snapshot(),
        }

    def restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore Role3 state atomically after validating memory and cursor data."""
        if not isinstance(snapshot, dict):
            raise ValueError("Role3 snapshot must be an object")
        if snapshot.get("schema_version") != ROLE3_SNAPSHOT_VERSION:
            raise ValueError("Unsupported Role3 runtime snapshot version")
        cursor = snapshot.get("event_cursor")
        consumed = snapshot.get("consumed_event_ids")
        if not isinstance(cursor, int) or isinstance(cursor, bool) or cursor < 0:
            raise ValueError("event_cursor must be a non-negative integer")
        if not isinstance(consumed, list) or not all(
            isinstance(event_id, str) and event_id for event_id in consumed
        ):
            raise ValueError("consumed_event_ids must be a string list")
        if len(set(consumed)) != len(consumed):
            raise ValueError("consumed_event_ids must not contain duplicates")

        restored_memory = MemoryStore()
        restored_memory.restore_snapshot(snapshot.get("memory"))
        self.memory.restore_snapshot(restored_memory.export_snapshot())
        self.event_cursor = cursor
        self._consumed_event_ids = set(consumed)

    def save_snapshot(self, path: str | Path) -> Path:
        """Atomically save Role3 state and retain the previous file as ``.bak``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        backup = target.with_name(target.name + ".bak")
        payload = json.dumps(
            self.export_snapshot(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        try:
            temporary.write_text(payload, encoding="utf-8")
            if target.exists():
                shutil.copy2(target, backup)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()
        return target

    def load_snapshot(self, path: str | Path) -> None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        self.restore_snapshot(payload)

    def generate_with_llm(self, request: dict[str, Any]) -> dict[str, Any]:
        agent_id = request.get("agent_id", "")
        active_goal = request.get("active_goal", {})
        goal_id = active_goal.get("goal_id", "")
        world = request.get("world_context", {})
        if not agent_id or not goal_id:
            raise ValueError("Role 2 request requires agent_id and active_goal.goal_id")

        query = " ".join([
            str(active_goal.get("description", "")),
            str(world.get("location_id", "")),
            " ".join(_string_ids(world.get("nearby_entities", []))),
            " ".join(world.get("world_facts", {}).keys()),
        ])
        memories = self.memory.retrieve(agent_id, query, top_k=5)
        raw = ""
        try:
            raw = self.client.generate(
                SYSTEM_PROMPT,
                build_user_prompt(request, memories),
                json_mode=True,
            )
            plan = self._parse_and_validate(raw, request)
            self.logs.append(PlannerLog(
                agent_id,
                _response_log_preview(raw),
                None,
                False,
            ))
            return plan
        except Exception as error:
            safe_error = _safe_error(error)
            self.logs.append(PlannerLog(
                agent_id,
                _response_log_preview(raw),
                safe_error,
                True,
            ))
            return self._fallback(agent_id, goal_id, world, safe_error)

    @staticmethod
    def _parse_and_validate(raw: str, request: dict[str, Any]) -> dict[str, Any]:
        data = _load_json_with_repair(raw)
        agent_id = request["agent_id"]
        goal_id = request["active_goal"]["goal_id"]
        if data.get("agent_id") != agent_id or data.get("goal_id") != goal_id:
            raise ValueError("LLM returned mismatched agent_id or goal_id")

        steps = data.get("steps")
        if not isinstance(steps, list) or not 1 <= len(steps) <= 5:
            raise ValueError("LLM plan must contain one to five steps")

        world = request.get("world_context", {})
        allowed_actions = set(_string_ids(world.get("available_actions", [])))
        action_specs = request.get("available_action_specs", {})
        target_scope = _action_target_scope(world, action_specs)
        goal_targets = set(_goal_target_ids(request.get("active_goal", {})))
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                raise ValueError(f"Step {index} must be an object")
            missing = {
                "action", "target_id", "purpose", "parameters"
            } - set(step)
            if missing:
                raise ValueError(
                    f"Step {index} is missing fields: {', '.join(sorted(missing))}"
                )
            action = step["action"]
            target_id = step["target_id"]
            purpose = step["purpose"]
            parameters = step["parameters"]
            if not isinstance(action, str) or action not in allowed_actions:
                raise ValueError(f"Illegal action: {action}")
            if target_id is not None and not isinstance(target_id, str):
                raise ValueError(f"Step {index} target_id must be string or null")
            if not isinstance(purpose, str) or not purpose.strip():
                raise ValueError(f"Step {index} purpose must be a non-empty string")
            if not isinstance(parameters, dict):
                raise ValueError(f"Step {index} parameters must be an object")

            allowed_targets = target_scope.get(action, [])
            if target_id not in allowed_targets:
                raise ValueError(
                    f"Target {target_id!r} is outside current range for {action}"
                )
            if goal_targets and target_id is not None and target_id not in goal_targets:
                raise ValueError(
                    f"Target {target_id!r} is outside the active goal target range"
                )

            required = _required_parameters(action, action_specs)
            absent_parameters = [
                key for key in required
                if key not in parameters or parameters[key] in (None, "", [], {})
            ]
            if absent_parameters:
                raise ValueError(
                    f"{action} is missing parameters: {', '.join(absent_parameters)}"
                )
            _validate_parameter_types(action, parameters, action_specs)
            forbidden = FORBIDDEN_RESULT_KEYS & set(parameters)
            if forbidden:
                raise ValueError(
                    f"Plan contains execution result fields: {', '.join(sorted(forbidden))}"
                )
            _reject_completion_claims(purpose)
            _validate_trade_resources(action, parameters, world)
            _validate_team_shape(action, parameters)

        reasoning = data.get("reasoning_summary", "")
        if not isinstance(reasoning, str):
            raise ValueError("reasoning_summary must be a string")
        _reject_completion_claims(reasoning)
        data["planner_type"] = "llm"
        data["reasoning_summary"] = reasoning[:280]
        return data

    @staticmethod
    def _memory_recipients(
        event: dict[str, Any],
        affected_agent_ids: Iterable[str],
    ) -> list[str]:
        """Resolve event-specific memory visibility and intersect caller scope."""
        allowed = set(_string_ids(list(affected_agent_ids)))
        event_type = str(event.get("type") or event.get("event_type") or "")
        payload = _event_payload(event)

        explicit = _string_ids(payload.get("memory_recipient_ids", []))
        if explicit:
            candidates = explicit
        elif event_type == "overheard":
            candidates = _collect_ids(
                payload,
                "listener_id", "overhearer_id", "listener_ids", "overhearer_ids",
            )
            # Role1 v3 canonical events use actor_id for the actual listener.
            if not candidates:
                actor_id = event.get("actor_id")
                if isinstance(actor_id, str) and actor_id not in {"system", "player"}:
                    candidates = [actor_id]
            # Never fan out a private overheard event when listener data is absent.
            if not candidates:
                return []
        elif event_type in {"trade_result", "promise"}:
            candidates = _direct_participants(event, payload)
        elif event_type == "breach":
            candidates = _direct_participants(event, payload)
            if payload.get("visibility") == "public":
                candidates.extend(_string_ids(payload.get("witness_ids", [])))
        elif event_type == "team_result":
            candidates = _string_ids(payload.get("team_member_ids", []))
        elif event_type == "duty_assignment":
            candidates = _collect_ids(
                payload, "assignee_id", "assigner_id", "commander_id",
            )
        elif event_type == "vote_result":
            candidates = [
                *_string_ids(payload.get("voter_ids", [])),
                *_collect_ids(payload, "candidate_id"),
            ]
        elif event_type == "elimination":
            candidates = _collect_ids(payload, "eliminated_agent_id")
            if payload.get("visibility", "public") == "public":
                candidates.extend(_string_ids(payload.get("witness_ids", [])))
        else:
            candidates = list(allowed)

        unique = list(dict.fromkeys(candidate for candidate in candidates if candidate))
        # The caller-provided list is always the maximum visibility boundary.
        # An empty boundary therefore authorizes no memory writes.
        return [candidate for candidate in unique if candidate in allowed]

    @staticmethod
    def _fallback(
        agent_id: str,
        goal_id: str,
        world: dict[str, Any],
        error: str,
    ) -> dict[str, Any]:
        actions = set(_string_ids(world.get("available_actions", [])))
        if "wait" in actions:
            step = {
                "action": "wait",
                "target_id": None,
                "purpose": "Use a safe fallback plan.",
                "parameters": {},
            }
        elif "inspect" in actions and world.get("interactable_targets"):
            step = {
                "action": "inspect",
                "target_id": world["interactable_targets"][0],
                "purpose": "Inspect a known target as a safe fallback.",
                "parameters": {},
            }
        elif "talk" in actions and world.get("nearby_entities"):
            step = {
                "action": "talk",
                "target_id": world["nearby_entities"][0],
                "purpose": "Ask a nearby character for safe information.",
                "parameters": {},
            }
        elif "move" in actions and world.get("reachable_locations"):
            step = {
                "action": "move",
                "target_id": world["reachable_locations"][0],
                "purpose": "Move only to a reachable location.",
                "parameters": {},
            }
        else:
            step = {
                "action": "wait",
                "target_id": None,
                "purpose": "No executable action is available.",
                "parameters": {},
            }
        return {
            "agent_id": agent_id,
            "goal_id": goal_id,
            "steps": [step],
            "planner_type": "fallback",
            "reasoning_summary": f"Fallback: {error}"[:280],
        }


def _load_json_with_repair(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("LLM returned an empty response")
    cleaned = raw.strip().lstrip("\ufeff")
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM response does not contain a JSON object")
    cleaned = cleaned[start:end + 1]

    candidates = [
        cleaned,
        cleaned.translate(str.maketrans({
            "“": '"', "”": '"', "‘": "'", "’": "'",
        })),
    ]
    candidates.append(re.sub(r",(\s*[}\]])", r"\1", candidates[-1]))
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if not isinstance(data, dict):
                raise ValueError("LLM JSON root must be an object")
            return data
        except (json.JSONDecodeError, ValueError) as error:
            last_error = error
    try:
        repaired = ast.literal_eval(candidates[-1])
        if isinstance(repaired, dict):
            # Round trip to reject non-JSON-compatible Python objects.
            return json.loads(json.dumps(repaired))
    except (ValueError, SyntaxError, TypeError):
        pass
    raise ValueError(f"LLM JSON parse failed: {type(last_error).__name__}")


def _validate_trade_resources(
    action: str,
    parameters: dict[str, Any],
    world: dict[str, Any],
) -> None:
    if action not in {"propose_trade", "accept_trade"}:
        return
    facts = world.get("world_facts", {})
    own_inventory = facts.get("own_inventory", {}) if isinstance(facts, dict) else {}
    if not isinstance(own_inventory, dict):
        own_inventory = {}
    outgoing_key = "offer" if action == "propose_trade" else "give"
    incoming_key = "request" if action == "propose_trade" else "receive"
    offered = _resource_amounts(parameters.get(outgoing_key))
    for resource, quantity in offered.items():
        if resource not in own_inventory:
            raise ValueError(f"Offered resource is not in own_inventory: {resource}")
        available = own_inventory[resource]
        if isinstance(available, (int, float)) and quantity > available:
            raise ValueError(f"Offered resource exceeds own inventory: {resource}")

    known_resources = facts.get("known_resources", []) if isinstance(facts, dict) else []
    if isinstance(known_resources, list) and known_resources:
        known = set(_string_ids(known_resources)) | set(own_inventory)
        requested = set(_resource_amounts(parameters.get(incoming_key)))
        invented = requested - known
        if invented:
            raise ValueError(
                f"Requested unknown resources: {', '.join(sorted(invented))}"
            )


def _resource_amounts(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        result: dict[str, float] = {}
        for key, amount in value.items():
            if not isinstance(key, str) or not isinstance(amount, (int, float)):
                raise ValueError("Resource maps require string names and numeric amounts")
            if amount <= 0:
                raise ValueError("Resource amounts must be positive")
            result[key] = float(amount)
        if not result:
            raise ValueError("Resource maps must not be empty")
        return result
    if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        return {item: 1.0 for item in value}
    raise ValueError("Resources must be a non-empty object or string list")


def _validate_team_shape(
    action: str,
    parameters: dict[str, Any],
) -> None:
    if action not in {"choose_cooperate", "choose_betray"}:
        return
    team = parameters.get("team")
    team_size = parameters.get("team_size")
    if (team is None) != (team_size is None):
        raise ValueError("team and team_size must be provided together")
    if team is None:
        return
    if (
        not isinstance(team, list)
        or not team
        or not all(isinstance(agent_id, str) and agent_id for agent_id in team)
    ):
        raise ValueError("team must be a non-empty list of agent IDs")
    if len(set(team)) != len(team):
        raise ValueError("team must not contain duplicate agent IDs")
    if (
        not isinstance(team_size, int)
        or isinstance(team_size, bool)
        or team_size <= 0
        or team_size != len(team)
    ):
        raise ValueError("team_size must equal the number of team members")


def _required_parameters(
    action: str,
    action_specs: Any,
) -> tuple[str, ...]:
    if isinstance(action_specs, dict):
        spec = action_specs.get(action)
        if isinstance(spec, dict):
            required = spec.get("required_parameters")
            if isinstance(required, dict):
                return tuple(
                    key for key in required
                    if isinstance(key, str) and key
                )
    return REQUIRED_ACTION_PARAMETERS.get(action, ())


def _validate_parameter_types(
    action: str,
    parameters: dict[str, Any],
    action_specs: Any,
) -> None:
    if not isinstance(action_specs, dict):
        return
    spec = action_specs.get(action)
    if not isinstance(spec, dict):
        return
    expected: dict[str, Any] = {}
    for group in ("required_parameters", "optional_parameters"):
        values = spec.get(group)
        if isinstance(values, dict):
            expected.update(values)
    type_map = {
        "str": str,
        "dict": dict,
        "list": list,
        "int": int,
        "float": (int, float),
        "bool": bool,
    }
    for name, type_name in expected.items():
        if name not in parameters:
            continue
        expected_type = type_map.get(str(type_name))
        if expected_type is not None and not isinstance(
            parameters[name], expected_type
        ):
            raise ValueError(
                f"{action} parameter {name!r} must be {type_name}"
            )


def _reject_completion_claims(text: str) -> None:
    normalized = text.lower()
    if any(claim in normalized for claim in COMPLETION_CLAIMS):
        raise ValueError("Plan claims an action or result already happened")


def _event_payload(event: dict[str, Any]) -> dict[str, Any]:
    value = event.get("payload", event.get("metadata", {}))
    return value if isinstance(value, dict) else {}


def _event_id(event: dict[str, Any]) -> str | None:
    value = event.get("event_id", event.get("eventId"))
    return value if isinstance(value, str) and value else None


def _event_sequence(event: dict[str, Any]) -> int | None:
    payload = _event_payload(event)
    for value in (
        event.get("event_sequence"),
        event.get("sequence"),
        payload.get("event_sequence"),
        payload.get("sequence"),
    ):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _direct_participants(
    event: dict[str, Any],
    payload: dict[str, Any],
) -> list[str]:
    result = _string_ids(event.get("participants", []))
    result.extend(_collect_ids(
        event, "actor_id", "target_id", "actorId", "targetId",
    ))
    result.extend(_collect_ids(
        payload, "proposer_id", "recipient_id", "promiser_id", "promisee_id",
    ))
    return list(dict.fromkeys(result))


def _collect_ids(data: dict[str, Any], *keys: str) -> list[str]:
    result: list[str] = []
    for key in keys:
        value = data.get(key)
        if isinstance(value, str) and value:
            result.append(value)
        elif isinstance(value, list):
            result.extend(_string_ids(value))
    return result


def _string_ids(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, str)]


def _response_log_preview(raw: str) -> str:
    if not raw:
        return ""
    return f"<model response redacted; {len(raw)} characters>"


def _safe_error(error: Exception) -> str:
    text = str(error)
    text = re.sub(r"(?i)bearer\s+\S+", "Bearer <redacted>", text)
    text = re.sub(r"(?i)(api[_-]?key[=:]\s*)\S+", r"\1<redacted>", text)
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "<redacted>", text)
    return f"{type(error).__name__}: {text}"[:280]
