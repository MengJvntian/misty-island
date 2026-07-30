"""Stable Role 2 <-> Role 3 bridge used by the Role 4 facade.

Role 2 remains the owner of agent state, goals and validation.  Role 3 remains
the owner of memory retrieval and LLM calls.  This module only wires their
public interfaces together and records incoming events in Role 3 memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from game.agents import AgentSystem, GameEvent, LLMPlannerAdapter
from game.llm import MemoryStore, Role3Planner, normalize_role1_event


def _event_tags(event_type: str) -> list[str]:
    tags = ["event", event_type]
    if any(token in event_type for token in ("trade", "promise", "betray", "overhear", "team")):
        tags.append("trust_betrayal")
    if "action_" in event_type:
        tags.append("action")
    return tags


class IntegratedAgentSystem:
    """Facade exposing only the calls Role 4 needs."""

    def __init__(self, system: AgentSystem, planner: Role3Planner) -> None:
        self.system = system
        self.planner = planner

    def load_agents(self, directory: str | Path) -> list[str]:
        agent_ids = self.system.load_agents(directory)
        for agent_id in agent_ids:
            self.system.planner.register_persona(self.system.get_persona(agent_id))
        return agent_ids

    def handle_event(
        self,
        event: GameEvent,
        affected_agent_ids: Iterable[str] | None = None,
    ) -> list[str]:
        targets = self.system.handle_event(event, affected_agent_ids)
        memory_event = event.to_dict()
        # Role 2's contract uses ``event_type``; Role 3's event memory schema
        # uses ``type`` and a human-readable ``description``.
        memory_event["type"] = event.event_type
        memory_event["description"] = (
            event.payload.get("description")
            or event.payload.get("reason")
            or event.event_type
        )
        self.planner.record_event(
            memory_event,
            targets,
            tags=_event_tags(event.event_type),
        )
        return targets

    def handle_role1_event(self, data: dict[str, Any], timestamp: int = 0) -> list[str]:
        """Normalize and route a Role 1 event through both owners.

        Role 1 uses ``type/source/targets/data`` while Role 2 uses the
        canonical ``GameEvent`` dataclass. Role 3's event adapter owns the
        semantic normalization and visibility boundary.
        """
        normalized = normalize_role1_event(data, timestamp=timestamp)
        event = GameEvent(
            event_id=normalized["event_id"],
            event_type=normalized["event_type"],
            actor_id=normalized["actor_id"],
            target_id=normalized.get("target_id"),
            location_id=normalized.get("location_id", ""),
            intensity=normalized.get("intensity", 0.5),
            timestamp=normalized.get("timestamp", timestamp),
            payload=normalized.get("payload", {}),
        )
        targets = self.system.handle_event(
            event,
            normalized.get("payload", {}).get("affected_agent_ids"),
        )
        memory_event = dict(normalized)
        memory_event["type"] = normalized["event_type"]
        memory_event["description"] = normalized.get("description") or normalized["event_type"]
        self.planner.record_event(
            memory_event,
            targets,
            tags=_event_tags(normalized["event_type"]),
        )
        return targets

    def decide(
        self,
        agent_id: str,
        world: Any,
        request_id: str | None = None,
        plan_ttl_steps: int | float | None = None,
    ):
        return self.system.decide(
            agent_id,
            world,
            request_id=request_id,
            plan_ttl_steps=plan_ttl_steps,
        )

    def validate_current_plan(
        self,
        agent_id: str,
        world: Any,
        plan_id: str | None = None,
    ):
        return self.system.validate_current_plan(
            agent_id,
            world,
            plan_id=plan_id,
        )

    def validate_plan_step_for_execution(
        self,
        agent_id: str,
        world: Any,
        plan_id: str,
        step_index: int,
    ):
        return self.system.validate_plan_step_for_execution(
            agent_id,
            world,
            plan_id,
            step_index,
        )

    def record_action_result(self, **kwargs: Any):
        return self.system.record_action_result(**kwargs)

    def export_snapshot(self) -> dict[str, Any]:
        return self.system.export_snapshot()

    def import_snapshot(self, snapshot: dict[str, Any]) -> None:
        self.system.import_snapshot(snapshot)

    def save_snapshot(self, path: str | Path) -> str:
        return self.system.save_snapshot(path)

    def load_snapshot(self, path: str | Path) -> str:
        return self.system.load_snapshot(path)

    def process_feedback(self, agent_id: str, world: Any):
        return self.system.process_feedback(agent_id, world)


def create_integrated_system(client: Any) -> IntegratedAgentSystem:
    memory = MemoryStore()
    planner = Role3Planner(memory, client)
    system = AgentSystem(planner=LLMPlannerAdapter(planner.generate_with_llm))
    return IntegratedAgentSystem(system, planner)


__all__ = ["IntegratedAgentSystem", "create_integrated_system"]
