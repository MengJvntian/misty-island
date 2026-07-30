from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import (
    AgentConfig,
    AgentState,
    GameEvent,
    Goal,
    Persona,
    WorldContext,
)
from game.world.npc_profiles import load_npc_profiles, npc_display_name


def _load_json(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {file_path}")

    return data


def load_agent_config(path: str | Path) -> AgentConfig:
    data = _load_json(path)

    # Runtime agent files contain only agent-specific behavior. Shared identity
    # always comes from game/world/npc_data.json.
    if "npc_id" in data:
        npc_id = data["npc_id"]
        profiles = load_npc_profiles()
        if not isinstance(npc_id, str) or npc_id not in profiles:
            raise ValueError(f"Agent config references unknown NPC ID: {npc_id!r}")
        profile = profiles[npc_id]
        if "persona" in data:
            raise ValueError("Agent config must not duplicate authoritative persona fields")
        state_data = dict(data.get("initial_state", {}))
        state_data["agent_id"] = npc_id
        state_data["location_id"] = profile["living_area"]
        persona = Persona(
            agent_id=npc_id,
            name=npc_display_name(profile),
            role=profile["role"],
            background=profile["backstory"],
            personality={"openness": 0.5, "conscientiousness": 0.5, "extraversion": 0.5, "agreeableness": 0.5, "neuroticism": 0.5},
            abilities=list(data.get("abilities", ["talk", "move", "inspect", "wait"])),
            values=list(data.get("values", ["生存", "合作"])),
        )
        goals_data = data.get("goals", [])
        if not isinstance(goals_data, list):
            raise ValueError("goals must be a JSON array")
        return AgentConfig(
            persona=persona,
            initial_state=AgentState(**state_data),
            goals=[Goal(**goal_data) for goal_data in goals_data],
        )

    missing_sections = {
        "persona",
        "initial_state",
        "goals",
    } - set(data.keys())

    if missing_sections:
        missing = ", ".join(sorted(missing_sections))
        raise ValueError(f"Missing config sections: {missing}")

    persona = Persona(**data["persona"])

    state_data = dict(data["initial_state"])
    state_agent_id = state_data.get("agent_id", persona.agent_id)

    if state_agent_id != persona.agent_id:
        raise ValueError(
            "initial_state.agent_id must match persona.agent_id"
        )

    state_data["agent_id"] = persona.agent_id
    initial_state = AgentState(**state_data)

    goals_data = data["goals"]
    if not isinstance(goals_data, list):
        raise ValueError("goals must be a JSON array")

    goals = [Goal(**goal_data) for goal_data in goals_data]

    return AgentConfig(
        persona=persona,
        initial_state=initial_state,
        goals=goals,
    )


def load_event(path: str | Path) -> GameEvent:
    return GameEvent(**_load_json(path))


def load_world_context(path: str | Path) -> WorldContext:
    data = _load_json(path)
    npc_id = data.get("npc_id", data.get("agent_id"))
    profiles = load_npc_profiles()
    if npc_id in profiles:
        data["agent_id"] = npc_id
        data["location_id"] = profiles[npc_id]["living_area"]
    data.pop("npc_id", None)
    return WorldContext(**data)

def load_agent_configs(
    directory: str | Path,
) -> list[AgentConfig]:
    directory_path = Path(directory)
    if not directory_path.is_dir():
        raise NotADirectoryError(
            f"Agent config directory not found: {directory_path}"
        )

    configs = [
        load_agent_config(path)
        for path in sorted(directory_path.glob("*.json"))
    ]

    agent_ids = [config.persona.agent_id for config in configs]
    if len(agent_ids) != len(set(agent_ids)):
        raise ValueError("Duplicate agent_id found in config directory")

    return configs


def load_world_contexts(
    directory: str | Path,
) -> dict[str, WorldContext]:
    directory_path = Path(directory)
    if not directory_path.is_dir():
        raise NotADirectoryError(
            f"World context directory not found: {directory_path}"
        )

    contexts: dict[str, WorldContext] = {}
    for path in sorted(directory_path.glob("*.json")):
        context = load_world_context(path)
        if context.agent_id in contexts:
            raise ValueError(
                f"Duplicate world context: {context.agent_id}"
            )
        contexts[context.agent_id] = context

    return contexts


def load_events(path: str | Path) -> list[GameEvent]:
    data = _load_json(path)
    raw_events = data.get("events")

    if not isinstance(raw_events, list):
        raise ValueError("events must be a JSON array")

    return [GameEvent(**raw_event) for raw_event in raw_events]
