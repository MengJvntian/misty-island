from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from game.agents.models import GameEvent, PlanStep, WorldContext
from game.event import EventBus
from game.evaluation import IntegrationEvaluator
from game.role3_bridge import create_integrated_system


ROOT = Path(__file__).resolve().parents[2]
ROLE3_WORLD_SEED = ROOT / "data" / "templates" / "mist-island.world.seed.json"



@dataclass
class WorldRuntime:
    """Minimal runtime world state owned by Role 4."""

    world_id: str
    name: str
    locations: dict[str, dict[str, Any]]
    objects: dict[str, dict[str, Any]]
    allowed_actions: list[str]
    rules: list[str] = field(default_factory=list)
    agent_locations: dict[str, str] = field(default_factory=dict)
    inventories: dict[str, dict[str, int]] = field(default_factory=dict)
    public_facts: dict[str, Any] = field(default_factory=dict)
    clock: int = 0

    @classmethod
    def from_seed(cls, path: str | Path = ROLE3_WORLD_SEED) -> "WorldRuntime":
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)
        return cls(
            world_id=data["worldId"],
            name=data["name"],
            locations={item["id"]: item for item in data.get("locations", [])},
            objects={item["id"]: item for item in data.get("objects", [])},
            allowed_actions=list(data.get("allowedActions", [])),
            rules=list(data.get("rules", [])),
            public_facts={
                "world_id": data["worldId"],
                "world_name": data["name"],
                "survival_config": data.get("survivalConfig", {}),
                "rules": data.get("rules", []),
            },
        )

    def ensure_agent(self, agent_id: str, location_id: str = "residential") -> None:
        self.agent_locations.setdefault(agent_id, location_id)
        self.inventories.setdefault(agent_id, {"food": 1, "fresh-water": 1})


@dataclass(frozen=True)
class ActionExecutionResult:
    agent_id: str
    action: str
    success: bool
    reason: str
    event: GameEvent
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "action": self.action,
            "success": self.success,
            "reason": self.reason,
            "event": self.event.to_dict(),
            "details": dict(self.details),
        }


class Role4IntegrationAdapter:
    """Role 4 facade that connects world events, Role 2/3 decisions, and actions."""

    def __init__(
        self,
        client: Any,
        world: WorldRuntime | None = None,
        event_bus: EventBus | None = None,
        evaluator: IntegrationEvaluator | None = None,
        role1_world: Any | None = None,
        world_api: Any | None = None,
    ) -> None:
        self.integrated = create_integrated_system(client)
        self.world = world or WorldRuntime.from_seed()
        self.event_bus = event_bus or EventBus()
        self.evaluator = evaluator or IntegrationEvaluator()
        self.role1_world = role1_world
        self.world_api = world_api

    @classmethod
    def from_role1_world(
        cls,
        client: Any,
        role1_world: Any,
        **kwargs: Any,
    ) -> "Role4IntegrationAdapter":
        """Create an adapter backed by Role 1's authoritative WorldState.

        The import is intentionally kept out of Role 1's files: Role 4 can
        run with the lightweight seed runtime for tests, or with the real
        WorldState in the game server.
        """
        world_api = role1_world if hasattr(role1_world, "do_move") else None
        world_state = getattr(role1_world, "world_state", role1_world)
        return cls(
            client,
            role1_world=world_state,
            world_api=world_api,
            **kwargs,
        )

    @classmethod
    def from_world_api(
        cls,
        client: Any,
        world_api: Any,
        **kwargs: Any,
    ) -> "Role4IntegrationAdapter":
        """Create Role4 with Role1's v2 WorldAPI as the mutation authority."""
        return cls.from_role1_world(client, world_api, **kwargs)

    def load_agents(self, directory: str | Path = ROOT / "data" / "agents") -> list[str]:
        agent_ids = self.integrated.load_agents(directory)
        if self.world_api is not None and not list(self.world_api.alive_agents):
            self.world_api.init_game(agent_ids)
        for agent_id in agent_ids:
            state = self.integrated.system.get_state(agent_id)
            fallback_location = state.location_id if state.location_id in self.world.locations else "residential"
            self.world.ensure_agent(agent_id, fallback_location)
            if self.world_api is not None and self.world_api.is_alive(agent_id):
                position = self.world_api.get_position(agent_id) or {}
                self.world.agent_locations[agent_id] = position.get("location_id", fallback_location)
        if self.role1_world is not None:
            self._sync_from_role1_world()
        return agent_ids

    def event_from_player_action(
        self,
        action: str,
        actor_id: str = "player",
        target_id: str | None = None,
        location_id: str = "residential",
        payload: dict[str, Any] | None = None,
        intensity: float = 0.5,
    ) -> GameEvent:
        self.world.clock += 1
        return GameEvent(
            event_id=f"game_{uuid4().hex}",
            event_type=action,
            actor_id=actor_id,
            target_id=target_id,
            location_id=location_id,
            intensity=intensity,
            timestamp=self.world.clock,
            payload=payload or {},
        )

    def event_from_role1_event(self, event: Any) -> GameEvent:
        """Normalize Role 1's legacy GameEvent into Role 2's contract."""
        targets = list(getattr(event, "target_ids", []) or [])
        data = dict(getattr(event, "data", {}) or {})
        data["description"] = getattr(event, "description", "")
        return GameEvent(
            event_id=f"role1_{uuid4().hex}",
            event_type=str(getattr(event, "event_type", "world_event")),
            actor_id=str(getattr(event, "source_id", "system")),
            target_id=targets[0] if targets else None,
            location_id=str(data.get("location_id", "residential")),
            intensity=float(data.get("intensity", 0.5)),
            timestamp=self.world.clock,
            payload={
                **data,
                "affected_agent_ids": targets,
            },
        )

    def handle_event(
        self,
        event: GameEvent,
        affected_agent_ids: list[str] | None = None,
    ) -> list[str]:
        event.payload.setdefault("event_sequence", self.event_bus.next_sequence)
        targets = self.integrated.handle_event(event, affected_agent_ids)
        self.event_bus.emit("game_event.handled", event.actor_id, {"event": event.to_dict(), "targets": targets})
        return targets

    def handle_role1_event(
        self,
        data: dict[str, Any],
        timestamp: int = 0,
    ) -> list[str]:
        """Normalize and route a raw Role1 event through Role2 and Role3."""
        data = dict(data)
        data.setdefault("event_sequence", self.event_bus.next_sequence)
        targets = self.integrated.handle_role1_event(
            self._map_role1_event_ids(data), timestamp=timestamp
        )
        self.event_bus.emit(
            "role1_event.handled",
            "role1",
            {"event": data, "targets": targets},
        )
        return targets

    def build_world_context(self, agent_id: str) -> WorldContext:
        if self.world_api is not None:
            raw = self.world_api.build_world_context(agent_id)
            return WorldContext(
                agent_id=agent_id,
                location_id=raw.get("location_id", ""),
                nearby_entities=list(raw.get("nearby_entities", [])),
                available_actions=list(raw.get("available_actions", [])),
                reachable_locations=list(raw.get("reachable_locations", [])),
                interactable_targets=list(raw.get("interactable_targets", [])),
                world_facts=dict(raw.get("world_facts", {})),
            )
        if self.role1_world is not None:
            self._sync_from_role1_world()
        self.world.ensure_agent(agent_id)
        location_id = self.world.agent_locations[agent_id]
        location = self.world.locations.get(location_id, {})
        nearby_agents = [
            other_id
            for other_id, other_location in sorted(self.world.agent_locations.items())
            if other_id != agent_id and other_location == location_id
        ]
        nearby_objects = [
            object_id
            for object_id, item in sorted(self.world.objects.items())
            if item.get("locationId") == location_id
        ]
        reachable_locations = list(location.get("connectedLocations", []))
        # Role 1's world exposes all legal island actions.  The mapping keeps
        # legacy seed names compatible with Role 2's action contracts.
        available_actions = list(self.world.allowed_actions)
        available_actions = list(dict.fromkeys(available_actions))
        return WorldContext(
            agent_id=agent_id,
            location_id=location_id,
            nearby_entities=[*nearby_agents, "player", *nearby_objects],
            available_actions=available_actions,
            reachable_locations=reachable_locations,
            interactable_targets=[*nearby_agents, "player", *nearby_objects, *reachable_locations],
            world_facts={
                **self.world.public_facts,
                "location_name": location.get("name", location_id),
                "own_inventory": dict(self.world.inventories.get(agent_id, {})),
            },
        )

    def decide(self, agent_id: str):
        return self.integrated.decide(agent_id, self.build_world_context(agent_id))

    def get_frontend_state(self) -> dict[str, Any]:
        """Return Role 1's public view when connected, otherwise a safe view."""
        if self.role1_world is not None:
            return self.role1_world.get_frontend_state()
        return {
            "world": dict(self.world.public_facts),
            "characters": [
                {"id": agent_id, "location_id": location_id}
                for agent_id, location_id in sorted(self.world.agent_locations.items())
            ],
            "recent_events": [event.to_dict() for event in self.event_bus.history("game_event.handled")[-20:]],
        }

    def execute_decision(self, agent_id: str) -> list[ActionExecutionResult]:
        decision = self.decide(agent_id)
        if not decision.validation.is_valid:
            return []
        results: list[ActionExecutionResult] = []
        for step_index, step in enumerate(decision.plan.steps):
            result = self.execute_step(agent_id, step)
            results.append(result)
            self.integrated.record_action_result(
                agent_id=agent_id,
                plan_id=decision.plan_id,
                step_index=step_index,
                success=result.success,
                reason=result.reason,
                event_id=result.event.event_id,
                details=result.details,
            )
            self.handle_event(result.event, [agent_id])
            self.integrated.process_feedback(agent_id, self.build_world_context(agent_id))
        return results

    def execute_step(self, agent_id: str, step: PlanStep) -> ActionExecutionResult:
        if self.world_api is not None:
            return self._execute_via_world_api(agent_id, step)
        action = step.action
        target_id = step.target_id
        success = True
        reason = "Action executed."
        details: dict[str, Any] = {"purpose": step.purpose, "parameters": dict(step.parameters)}

        self.world.ensure_agent(agent_id)
        location_id = self.world.agent_locations[agent_id]
        if action == "move":
            if target_id in self.world.locations.get(location_id, {}).get("connectedLocations", []):
                self.world.agent_locations[agent_id] = str(target_id)
                location_id = str(target_id)
                if self.role1_world is not None:
                    position = self.role1_world.get_position(agent_id) or {"x": 0, "y": 0}
                    self.role1_world.set_position(
                        agent_id,
                        position.get("x", 0),
                        position.get("y", 0),
                        location_id,
                    )
                reason = f"{agent_id} moved to {target_id}."
            else:
                success = False
                reason = f"{target_id} is not reachable from {location_id}."
        elif action == "talk":
            if target_id not in self.build_world_context(agent_id).nearby_entities:
                success = False
                reason = f"{target_id} is not nearby."
            else:
                reason = f"{agent_id} talked to {target_id}."
        elif action == "inspect":
            if target_id not in self.build_world_context(agent_id).interactable_targets:
                success = False
                reason = f"{target_id} is not interactable."
            else:
                reason = f"{agent_id} inspected {target_id}."
        elif action == "wait":
            reason = f"{agent_id} waited."
        elif action == "propose_trade":
            success, reason = self._execute_trade(agent_id, target_id, step.parameters)
        elif action in {"accept_trade", "reject_trade", "promise", "form_team",
                        "choose_cooperate", "choose_betray", "assign_duty",
                        "vote_exile", "listen_in"}:
            success, reason = self._execute_extended_action(agent_id, action, target_id, step.parameters)
        else:
            success = False
            reason = f"Unsupported Role 2 action: {action}."

        event = self.event_from_player_action(
            action=f"action_{action}_{'succeeded' if success else 'failed'}",
            actor_id=agent_id,
            target_id=target_id,
            location_id=location_id,
            payload={
                "success": success,
                "reason": reason,
                "details": details,
                **({"new_location_id": location_id} if action == "move" and success else {}),
            },
            intensity=0.4 if success else 0.7,
        )
        self.event_bus.emit("action.executed", agent_id, {"result": event.to_dict()})
        self.evaluator.record_action_result(agent_id, action, success, reason, details)
        return ActionExecutionResult(agent_id, action, success, reason, event, details)

    def _execute_via_world_api(self, agent_id: str, step: PlanStep) -> ActionExecutionResult:
        """Delegate all mutations to Role1's authoritative WorldAPI."""
        action = step.action
        params = dict(step.parameters)
        target_id = step.target_id
        world_agent_id = agent_id
        world_target_id = target_id
        method = getattr(self.world_api, f"do_{action}", None)
        result: Any = None
        if method is not None:
            try:
                if action == "move":
                    result = method(world_agent_id, world_target_id)
                elif action == "talk":
                    result = method(world_agent_id, world_target_id, params.get("message", ""))
                elif action == "inspect":
                    result = method(world_agent_id, world_target_id)
                elif action == "wait":
                    result = method(world_agent_id)
                elif action == "propose_trade":
                    result = method(world_agent_id, world_target_id, params["offer"], params["request"])
                elif action == "accept_trade":
                    if not isinstance(params.get("give"), dict) or not isinstance(params.get("receive"), dict):
                        raise ValueError("accept_trade requires give and receive resource objects")
                    result = method(world_agent_id, world_target_id, params["trade_id"], params["give"], params["receive"])
                elif action == "reject_trade":
                    result = method(world_agent_id, world_target_id, params["trade_id"], params.get("reason", ""))
                elif action == "promise":
                    result = method(world_agent_id, world_target_id, params["promise_id"], params["content"], params.get("resource"), params.get("deadline"), params.get("conditions"))
                elif action == "form_team":
                    members = list(params.get("members", [target_id] if target_id else []))
                    result = method(world_agent_id, world_target_id, params["team_id"], params.get("team_size", len(members) + 1), params.get("objective", "gather"), members)
                elif action in {"choose_cooperate", "choose_betray"}:
                    raw_team = params.get("team", [world_agent_id, target_id] if target_id else [world_agent_id])
                    if not isinstance(raw_team, list) or not all(isinstance(item, str) for item in raw_team):
                        raise ValueError("team must be a list of agent IDs")
                    result = method(world_agent_id, world_target_id, params["interaction_id"], raw_team, params.get("team_size", len(raw_team)))
                elif action == "assign_duty":
                    targets = list(params.get("duty_targets", [target_id] if target_id else []))
                    result = method(world_agent_id, world_target_id, params["duty"], params.get("shift", "night"), params.get("location_id", ""), targets)
                elif action == "vote_exile":
                    result = method(world_agent_id, world_target_id, params["round_id"], params.get("reason", ""))
                elif action == "listen_in":
                    result = method(world_agent_id, world_target_id, params["conversation_id"], params.get("participants", []), params.get("location_id", ""))
            except (KeyError, TypeError, ValueError) as exc:
                result = None
                failure_reason = str(exc)
        else:
            failure_reason = f"Role1 WorldAPI has no authoritative method for {action}."

        success = bool(getattr(result, "success", False))
        reason = getattr(result, "reason", "") if result is not None else locals().get("failure_reason", "Action failed.")
        event_data = getattr(result, "event", {}) if result is not None else {}
        if not isinstance(event_data, dict):
            event_data = {}
        event = self._game_event_from_world_api(
            event_data,
            agent_id=agent_id,
            target_id=target_id,
            action=action,
            success=success,
            reason=reason,
        )
        details = {
            "purpose": step.purpose,
            "parameters": params,
            "world_api_result": result.to_dict() if result is not None and hasattr(result, "to_dict") else {},
        }
        self.event_bus.emit("action.executed", agent_id, {"result": event.to_dict()})
        self.evaluator.record_action_result(agent_id, action, success, reason, details)
        return ActionExecutionResult(agent_id, action, success, reason, event, details)

    def settle_gather(self, interaction_id: str, team_size: int = 2) -> list[ActionExecutionResult]:
        """Settle a v3 gathering after all choice steps were submitted."""
        if self.world_api is None:
            raise RuntimeError("Gather settlement requires Role1 WorldAPI")
        raw_results = self.world_api.do_gather_settle(interaction_id, team_size)
        results: list[ActionExecutionResult] = []
        for raw in raw_results:
            event = self._game_event_from_world_api(
                raw.event if isinstance(raw.event, dict) else {},
                agent_id=raw.agent_id,
                target_id=None,
                action=raw.action,
                success=raw.success,
                reason=raw.reason,
            )
            result = ActionExecutionResult(raw.agent_id, raw.action, raw.success, raw.reason, event, {"world_api_result": raw.to_dict()})
            results.append(result)
            self.event_bus.emit("action.executed", raw.agent_id, {"result": event.to_dict()})
            self.evaluator.record_action_result(raw.agent_id, raw.action, raw.success, raw.reason, result.details)
            if self.integrated.system.has_agent(raw.agent_id):
                self.handle_event(event, [raw.agent_id])
            else:
                self.event_bus.emit(
                    "game_event.handled", raw.agent_id,
                    {"event": event.to_dict(), "targets": []},
                )
        return results

    def _game_event_from_world_api(
        self,
        data: dict[str, Any],
        *,
        agent_id: str,
        target_id: str | None,
        action: str,
        success: bool,
        reason: str,
    ) -> GameEvent:
        payload = dict(data.get("payload", {}))
        payload.setdefault("success", success)
        payload.setdefault("reason", reason)
        return GameEvent(
            event_id=str(data.get("event_id", f"role1_{uuid4().hex}")),
            event_type=str(data.get("event_type", f"action_{action}_{'succeeded' if success else 'failed'}")),
            actor_id=str(data.get("actor_id", agent_id)),
            target_id=data.get("target_id", target_id),
            location_id=str(data.get("location_id", self.world.agent_locations.get(agent_id, "residential"))),
            intensity=float(data.get("intensity", 0.4 if success else 0.7)),
            timestamp=int(data.get("timestamp", self.world.clock)),
            payload=payload,
        )

    def _map_role1_event_ids(self, data: dict[str, Any]) -> dict[str, Any]:
        return dict(data)

    def _execute_trade(
        self,
        agent_id: str,
        target_id: str | None,
        parameters: dict[str, Any],
    ) -> tuple[bool, str]:
        if not target_id or target_id not in self.world.agent_locations:
            return False, "Trade target is unknown."
        if target_id not in self.build_world_context(agent_id).nearby_entities:
            return False, f"{target_id} is not nearby."
        offer = parameters.get("offer", {})
        request = parameters.get("request", {})
        if not isinstance(offer, dict) or not isinstance(request, dict):
            return False, "Trade offer and request must be objects."
        actor_inv = self.world.inventories.setdefault(agent_id, {})
        target_inv = self.world.inventories.setdefault(target_id, {})
        for item, amount in offer.items():
            if not isinstance(amount, int) or amount < 0 or actor_inv.get(item, 0) < amount:
                return False, f"Insufficient offered inventory: {item}."
        for item, amount in request.items():
            if not isinstance(amount, int) or amount < 0 or target_inv.get(item, 0) < amount:
                return False, f"Insufficient requested inventory: {item}."
        if self.role1_world is not None and set(offer) | set(request) <= {"food", "water", "fresh-water"}:
            food_offer = int(offer.get("food", 0))
            water_offer = int(offer.get("water", offer.get("fresh-water", 0)))
            food_request = int(request.get("food", 0))
            water_request = int(request.get("water", request.get("fresh-water", 0)))
            self.role1_world.transfer_resource(agent_id, target_id, food_offer, water_offer)
            self.role1_world.transfer_resource(target_id, agent_id, food_request, water_request)
        for item, amount in offer.items():
            actor_inv[item] -= amount
            target_inv[item] = target_inv.get(item, 0) + amount
        for item, amount in request.items():
            target_inv[item] -= amount
            actor_inv[item] = actor_inv.get(item, 0) + amount
        return True, f"{agent_id} traded with {target_id}."

    def _execute_extended_action(
        self,
        agent_id: str,
        action: str,
        target_id: str | None,
        parameters: dict[str, Any],
    ) -> tuple[bool, str]:
        if action in {"accept_trade", "reject_trade", "promise", "form_team",
                      "choose_cooperate", "choose_betray"}:
            if not target_id or target_id not in self.build_world_context(agent_id).nearby_entities:
                return False, f"{target_id} is not nearby."
        if action == "assign_duty":
            self.world.public_facts["last_duty_assignment"] = {
                "agent_id": target_id or agent_id,
                "duty": parameters.get("duty"),
            }
        elif action == "vote_exile":
            self.world.public_facts["last_vote"] = {
                "voter": agent_id,
                "target": target_id,
                "round_id": parameters.get("round_id"),
            }
        elif action == "listen_in":
            self.world.public_facts["last_listen_in"] = {
                "listener": agent_id,
                "conversation_id": parameters.get("conversation_id"),
            }
        return True, f"{agent_id} executed {action}."

    def _sync_from_role1_world(self) -> None:
        """Copy only public state plus each agent's own inventory into the adapter."""
        for agent_id, position in getattr(self.role1_world, "agent_positions", {}).items():
            location_id = position.get("location_id")
            if location_id in self.world.locations:
                self.world.agent_locations[agent_id] = location_id
            self.world.inventories[agent_id] = dict(
                self.role1_world.get_private_inventory(agent_id)
            )
        self.world.public_facts.update({
            "day": getattr(self.role1_world, "day", 1),
            "phase": getattr(self.role1_world, "phase", None),
            "alive_count": len(getattr(self.role1_world, "alive_agents", [])),
            "on_shift": list(getattr(self.role1_world, "shift_agents", [])),
        })
