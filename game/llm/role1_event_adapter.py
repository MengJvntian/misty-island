"""Normalize Role 1's implemented event shape into the shared event contract."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import uuid4


ROLE1_EVENT_ALIASES = {
    "trade_propose": "trade_result",
    "trade_accept": "trade_result",
    "trade_reject": "trade_result",
    "trade_betray": "breach",
    "overhear": "overheard",
    "gather_team_form": "team_result",
    "gather_cooperate": "team_result",
    "gather_betray": "team_result",
    "gather_alliance_betray": "team_result",
    "gather_all_betray": "team_result",
    "shift_voted": "duty_assignment",
    "vote_exile": "vote_result",
}

DEFAULT_INTENSITY = {
    "breach": 1.0,
    "elimination": 1.0,
    "vote_result": 0.8,
    "team_result": 0.7,
    "trade_result": 0.6,
    "overheard": 0.5,
    "duty_assignment": 0.5,
}


def normalize_role1_event(data: dict[str, Any], *, timestamp: int = 0) -> dict[str, Any]:
    """Accept Role1 v2 canonical events and normalize legacy Role1 events."""
    is_canonical = "event_type" in data
    original_type = str(data.get("type", data.get("event_type", "")))
    event_type = (
        original_type
        if is_canonical
        else ROLE1_EVENT_ALIASES.get(original_type, original_type)
    )
    actor_id = str(data.get("source", data.get("actor_id", "system")))
    targets = data.get("targets", [])
    if not isinstance(targets, list):
        targets = [targets] if targets else []
    targets = [str(value) for value in targets if value]
    if not targets and data.get("target_id"):
        targets = [str(data["target_id"])]
    payload = dict(data.get("data", data.get("payload", {})) or {})
    payload.setdefault("role1_event_type", original_type)
    affected_ids = targets if actor_id in {"system", "player"} else [actor_id, *targets]
    payload.setdefault("affected_agent_ids", list(dict.fromkeys(affected_ids)))
    if not is_canonical and original_type == "trade_accept":
        payload.setdefault("result", "completed")
    elif not is_canonical and original_type == "trade_reject":
        payload.setdefault("result", "rejected")
    elif not is_canonical and original_type == "trade_betray":
        payload.setdefault("result", "betrayed")
    if not is_canonical and original_type.startswith("gather_"):
        payload.setdefault("outcome", original_type.removeprefix("gather_"))

    normalized = {
        "event_id": str(data.get("event_id") or f"role1-{uuid4().hex}"),
        "event_type": event_type,
        "actor_id": actor_id,
        "target_id": targets[0] if targets else data.get("target_id"),
        "location_id": str(payload.get("location_id", data.get("location_id", ""))),
        "intensity": float(data.get("intensity", DEFAULT_INTENSITY.get(event_type, 0.5))),
        "timestamp": _timestamp(data.get("timestamp"), fallback=timestamp),
        "payload": payload,
        "description": str(data.get("description", "")),
    }
    sequence = data.get("event_sequence", data.get("sequence"))
    if isinstance(sequence, int) and not isinstance(sequence, bool) and sequence >= 0:
        normalized["event_sequence"] = sequence
        normalized["payload"].setdefault("event_sequence", sequence)
    return normalized


def _timestamp(value: Any, *, fallback: int) -> int:
    if value in (None, ""):
        return int(fallback)
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    try:
        return int(float(text))
    except ValueError:
        return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp())
