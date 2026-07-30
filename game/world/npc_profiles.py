"""Authoritative static NPC profile loading for Mist Island."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .game_config import VALID_LOCATIONS


NPC_DATA_PATH = Path(__file__).with_name("npc_data.json")
REQUIRED_NPC_FIELDS = {
    "id", "first_name", "last_name", "age", "role", "innate", "learned",
    "currently", "lifestyle", "living_area", "backstory",
}


def npc_display_name(profile: dict[str, Any]) -> str:
    """Return the player-visible name derived from the authoritative profile."""
    return f"{profile['first_name']}{profile['last_name']}"


def load_npc_profiles(path: str | Path = NPC_DATA_PATH) -> dict[str, dict[str, Any]]:
    """Load and validate the one static identity source for all NPCs."""
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to load authoritative NPC profiles: {source}") from exc
    raw_profiles = data.get("npc_list") if isinstance(data, dict) else None
    if not isinstance(raw_profiles, list) or not raw_profiles:
        raise ValueError("npc_data.json must contain a non-empty npc_list")

    profiles: dict[str, dict[str, Any]] = {}
    for raw_profile in raw_profiles:
        if not isinstance(raw_profile, dict) or not REQUIRED_NPC_FIELDS.issubset(raw_profile):
            raise ValueError("npc_data.json contains an incomplete NPC profile")
        npc_id = raw_profile["id"]
        if not isinstance(npc_id, str) or not npc_id or npc_id == "player":
            raise ValueError("NPC IDs must be non-empty and must not be player")
        if npc_id in profiles:
            raise ValueError(f"Duplicate authoritative NPC ID: {npc_id}")
        if not all(isinstance(raw_profile[field], str) and raw_profile[field].strip() for field in REQUIRED_NPC_FIELDS - {"age", "last_name"}):
            raise ValueError(f"Invalid authoritative NPC text field: {npc_id}")
        # last_name 允许为空（开发者模式里姓名合并后 last_name=""）
        if not isinstance(raw_profile["last_name"], str):
            raise ValueError(f"Invalid last_name for {npc_id}")
        if not isinstance(raw_profile["age"], int) or isinstance(raw_profile["age"], bool):
            raise ValueError(f"Invalid authoritative NPC age: {npc_id}")
        if raw_profile["living_area"] not in VALID_LOCATIONS:
            raise ValueError(f"Invalid NPC initial location for {npc_id}: {raw_profile['living_area']}")
        profiles[npc_id] = dict(raw_profile)
    return profiles
