from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Iterable
from uuid import uuid4

from .goal_evaluator import GoalEvaluator
from .goal_manager import GoalManager
from .loaders import load_agent_config, load_agent_configs
from .models import (
    AgentConfig,
    AgentDecisionResult,
    AgentState,
    FeedbackProcessingResult,
    GameEvent,
    Goal,
    GoalStatus,
    Persona,
    Plan,
    PlanRuntimeInfo,
    PlanStep,
    PlanValidationResult,
    RelationshipState,
    ReplanResult,
    WorldContext,
)
from .plan_validator import PlanValidator
from .planner import PlannerProtocol, RuleBasedPlanner
from .replanning import FallbackPlanner, ReplanningService
from .state_manager import StateManager


class AgentSystem:
    """Single public entry point for Role 2.

    The facade owns mutable Agent state, goals, current plans, idempotency
    records, and persistence. Other roles should not coordinate the internal
    managers directly.
    """

    INTERFACE_VERSION = "0.3"
    LLM_REQUEST_VERSION = "0.2"
    SNAPSHOT_VERSION = "role2-agent-system/1"
    _REVISION_KEYS = (
        "global_step",
        "world_step",
        "turn",
        "step",
        "day",
        "timestamp",
        "revision",
    )

    def __init__(
        self,
        planner: PlannerProtocol | None = None,
        action_history_limit: int = 200,
    ) -> None:
        if action_history_limit <= 0:
            raise ValueError("action_history_limit must be positive")

        self.state_manager = StateManager()
        self.goal_manager = GoalManager()
        self.planner = planner or RuleBasedPlanner()
        self.validator = PlanValidator()
        self.evaluator = GoalEvaluator()
        self.fallback_planner = FallbackPlanner()
        self.replanning = ReplanningService(
            primary_planner=self.planner,
            validator=self.validator,
            fallback_planner=self.fallback_planner,
        )

        self._agent_ids: set[str] = set()
        self._current_plans: dict[str, Plan] = {}
        self._plan_runtime: dict[str, PlanRuntimeInfo] = {}
        self._action_history: dict[str, list[dict[str, Any]]] = {}
        self._action_history_limit = int(action_history_limit)

        # Idempotency records are persisted so replay after a service restart
        # does not apply the same event or decision request twice.
        self._processed_events: dict[str, dict[str, Any]] = {}
        self._decision_requests: dict[str, dict[str, Any]] = {}
        self._action_requests: dict[str, dict[str, Any]] = {}

    def register_agent(self, config: AgentConfig) -> str:
        agent_id = config.persona.agent_id
        if agent_id in self._agent_ids:
            raise ValueError(f"Agent already registered: {agent_id}")

        self.state_manager.register_agent(
            config.persona,
            config.initial_state,
        )
        self.goal_manager.register_goals(
            agent_id,
            config.goals,
        )
        self._agent_ids.add(agent_id)
        self._action_history[agent_id] = []
        self._register_planner_persona(config.persona)
        return agent_id

    def load_agent(self, path: str | Path) -> str:
        return self.register_agent(load_agent_config(path))

    def load_agents(self, directory: str | Path) -> list[str]:
        return [
            self.register_agent(config)
            for config in load_agent_configs(directory)
        ]

    def list_agents(self) -> list[str]:
        return sorted(self._agent_ids)

    def has_agent(self, agent_id: str) -> bool:
        return agent_id in self._agent_ids

    def list_active_agents(self) -> list[str]:
        return [
            agent_id
            for agent_id in self.list_agents()
            if self.state_manager.is_active(agent_id)
        ]

    def is_agent_active(self, agent_id: str) -> bool:
        self._require_agent(agent_id)
        return self.state_manager.is_active(agent_id)

    def get_persona(self, agent_id: str) -> Persona:
        self._require_agent(agent_id)
        return self.state_manager.get_persona(agent_id)

    def get_state(self, agent_id: str) -> AgentState:
        self._require_agent(agent_id)
        return self.state_manager.get_state(agent_id)

    def get_goals(self, agent_id: str) -> list[Goal]:
        self._require_agent(agent_id)
        return self.goal_manager.get_goals(agent_id)

    def get_active_goal(self, agent_id: str) -> Goal | None:
        self._require_agent(agent_id)
        return self.goal_manager.get_active_goal(agent_id)

    def get_current_plan(self, agent_id: str) -> Plan | None:
        self._require_agent(agent_id)
        plan = self._current_plans.get(agent_id)
        return deepcopy(plan) if plan is not None else None

    def get_plan_runtime(self, agent_id: str) -> PlanRuntimeInfo | None:
        self._require_agent(agent_id)
        runtime = self._plan_runtime.get(agent_id)
        return deepcopy(runtime) if runtime is not None else None

    def get_action_history(
        self,
        agent_id: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        self._require_agent(agent_id)
        history = self._action_history.get(agent_id, [])
        if limit is None:
            selected = history
        else:
            if limit < 0:
                raise ValueError("limit cannot be negative")
            selected = history[-limit:] if limit else []
        return deepcopy(selected)

    def handle_event(
        self,
        event: GameEvent,
        affected_agent_ids: Iterable[str] | None = None,
    ) -> list[str]:
        targets = self._resolve_event_targets(event, affected_agent_ids)
        fingerprint = self._fingerprint({
            "event": event.to_dict(),
            "targets": targets,
        })

        if event.event_id:
            previous = self._processed_events.get(event.event_id)
            if previous is not None:
                if previous["fingerprint"] != fingerprint:
                    raise ValueError(
                        f"Conflicting duplicate event_id: {event.event_id}"
                    )
                return list(previous["targets"])

        for agent_id in targets:
            was_active = self.state_manager.is_active(agent_id)
            self.state_manager.update_from_event(agent_id, event)
            self._append_event_history(
                agent_id,
                event,
                ignored=not was_active,
            )
            if not self.state_manager.is_active(agent_id):
                self._clear_current_plan(agent_id)
                self.goal_manager.pause_all_goals(agent_id)

        if event.event_id:
            self._processed_events[event.event_id] = {
                "fingerprint": fingerprint,
                "targets": list(targets),
            }
        return targets

    def decide(
        self,
        agent_id: str,
        world: WorldContext,
        request_id: str | None = None,
        plan_ttl_steps: int | float | None = None,
    ) -> AgentDecisionResult:
        self._require_agent(agent_id)
        self._require_active_agent(agent_id)
        self._check_world(agent_id, world)
        normalized_request_id = self._normalize_request_id(request_id)
        request_fingerprint = self._fingerprint({
            "agent_id": agent_id,
            "world": world.to_dict(),
            "plan_ttl_steps": plan_ttl_steps,
        })

        if normalized_request_id is not None:
            cached = self._decision_requests.get(normalized_request_id)
            if cached is not None:
                if (
                    cached["agent_id"] != agent_id
                    or cached["fingerprint"] != request_fingerprint
                ):
                    raise ValueError(
                        f"Conflicting duplicate request_id: "
                        f"{normalized_request_id}"
                    )
                return self._decision_result_from_dict(cached["result"])

        state = self.state_manager.get_state(agent_id)
        active_goal = self.goal_manager.select_active_goal(
            agent_id,
            state,
        )

        used_fallback = False
        planner_error: str | None = None
        try:
            plan = self.planner.generate_plan(
                agent_id,
                active_goal,
                state,
                world,
            )
            validation = self.validator.validate(plan, world)
        except Exception as exc:  # external LLM/planner failures must degrade safely
            planner_error = f"{type(exc).__name__}: {exc}"
            plan = self.fallback_planner.generate_plan(
                agent_id,
                active_goal,
                state,
                world,
            )
            validation = self.validator.validate(plan, world)
            used_fallback = True

        if not validation.is_valid:
            plan = self.fallback_planner.generate_plan(
                agent_id,
                active_goal,
                state,
                world,
            )
            validation = self.validator.validate(plan, world)
            used_fallback = True

        runtime = self._new_plan_runtime(
            world=world,
            request_id=normalized_request_id,
            plan_ttl_steps=plan_ttl_steps,
            planner_error=planner_error,
        )
        self._current_plans[agent_id] = deepcopy(plan)
        self._plan_runtime[agent_id] = runtime

        result = AgentDecisionResult(
            agent_id=agent_id,
            state=state,
            active_goal=active_goal,
            plan=plan,
            validation=validation,
            plan_id=runtime.plan_id,
            used_fallback=used_fallback,
            planner_error=planner_error,
        )

        if normalized_request_id is not None:
            self._decision_requests[normalized_request_id] = {
                "agent_id": agent_id,
                "fingerprint": request_fingerprint,
                "result": result.to_dict(),
            }
        return result

    def decide_all(
        self,
        world_contexts: dict[str, WorldContext],
    ) -> dict[str, AgentDecisionResult]:
        active_agent_ids = set(self.list_active_agents())
        missing = active_agent_ids - set(world_contexts)
        if missing:
            raise ValueError(
                "Missing world contexts for: "
                + ", ".join(sorted(missing))
            )

        return {
            agent_id: self.decide(
                agent_id,
                world_contexts[agent_id],
            )
            for agent_id in self.list_active_agents()
        }

    def validate_current_plan(
        self,
        agent_id: str,
        world: WorldContext,
        plan_id: str | None = None,
    ) -> PlanValidationResult:
        self._require_agent(agent_id)
        self._check_world(agent_id, world)
        errors: list[str] = []

        if not self.state_manager.is_active(agent_id):
            errors.append("agent is inactive")

        plan = self._current_plans.get(agent_id)
        runtime = self._plan_runtime.get(agent_id)
        if plan is None:
            errors.append("no current plan exists")
            return PlanValidationResult(False, errors)
        if runtime is None:
            errors.append("current plan runtime metadata is missing")
        else:
            if plan_id is not None and plan_id != runtime.plan_id:
                errors.append("plan_id does not match the current plan")
            errors.extend(self._plan_runtime_errors(plan, runtime, world))

        structural = self.validator.validate(plan, world)
        errors.extend(structural.errors)

        active_goal = self.goal_manager.get_active_goal(agent_id)
        if active_goal is None or active_goal.goal_id != plan.goal_id:
            errors.append("plan goal is no longer active")

        return PlanValidationResult(
            is_valid=not errors,
            errors=list(dict.fromkeys(errors)),
        )

    def validate_plan_step_for_execution(
        self,
        agent_id: str,
        world: WorldContext,
        plan_id: str,
        step_index: int,
    ) -> PlanValidationResult:
        validation = self.validate_current_plan(
            agent_id,
            world,
            plan_id=plan_id,
        )
        errors = list(validation.errors)
        plan = self._current_plans.get(agent_id)
        runtime = self._plan_runtime.get(agent_id)
        if plan is not None:
            if step_index < 0 or step_index >= len(plan.steps):
                errors.append("step_index is outside the current plan")
        if runtime is not None and step_index in runtime.executed_steps:
            errors.append("plan step has already been executed")
        return PlanValidationResult(
            is_valid=not errors,
            errors=list(dict.fromkeys(errors)),
        )

    def record_action_result(
        self,
        agent_id: str,
        plan_id: str,
        step_index: int,
        success: bool,
        reason: str = "",
        request_id: str | None = None,
        event_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record one Role4 execution result exactly once.

        Role4 should call this after the authoritative Role1 action returns.
        A repeated ``request_id`` returns the original record without adding a
        duplicate history entry.
        """
        self._require_agent(agent_id)
        normalized_request_id = self._normalize_request_id(request_id)
        fingerprint = self._fingerprint({
            "agent_id": agent_id,
            "plan_id": plan_id,
            "step_index": step_index,
            "success": bool(success),
            "reason": reason,
            "event_id": event_id,
            "details": details or {},
        })
        if normalized_request_id is not None:
            cached = self._action_requests.get(normalized_request_id)
            if cached is not None:
                if cached["fingerprint"] != fingerprint:
                    raise ValueError(
                        f"Conflicting duplicate request_id: "
                        f"{normalized_request_id}"
                    )
                return deepcopy(cached["result"])

        plan = self._current_plans.get(agent_id)
        runtime = self._plan_runtime.get(agent_id)
        if plan is None or runtime is None:
            raise ValueError(f"No current plan exists for agent: {agent_id}")
        if runtime.plan_id != plan_id:
            raise ValueError("plan_id does not match the current plan")
        if step_index < 0 or step_index >= len(plan.steps):
            raise ValueError("step_index is outside the current plan")
        if step_index in runtime.executed_steps:
            raise ValueError("plan step has already been executed")

        step = plan.steps[step_index]
        runtime.executed_steps.append(step_index)
        runtime.executed_steps.sort()
        entry = {
            "kind": "action_result",
            "sequence": len(self._action_history[agent_id]) + 1,
            "request_id": normalized_request_id,
            "event_id": event_id,
            "plan_id": plan_id,
            "step_index": step_index,
            "action": step.action,
            "target_id": step.target_id,
            "parameters": deepcopy(step.parameters),
            "success": bool(success),
            "reason": str(reason),
            "details": deepcopy(details or {}),
        }
        self._append_history(agent_id, entry)
        if normalized_request_id is not None:
            self._action_requests[normalized_request_id] = {
                "fingerprint": fingerprint,
                "result": deepcopy(entry),
            }
        return deepcopy(entry)

    def recover_plan(
        self,
        agent_id: str,
        world: WorldContext,
    ) -> ReplanResult:
        self._require_agent(agent_id)
        self._require_active_agent(agent_id)
        self._check_world(agent_id, world)

        existing_plan = self._current_plans.get(agent_id)
        if existing_plan is None:
            raise ValueError(
                f"No current plan exists for agent: {agent_id}"
            )

        state = self.state_manager.get_state(agent_id)
        active_goal = self.goal_manager.get_active_goal(agent_id)
        if active_goal is None:
            active_goal = self.goal_manager.select_active_goal(
                agent_id,
                state,
            )

        original_validation = self.validate_current_plan(agent_id, world)
        result = self.replanning.recover_plan(
            existing_plan=existing_plan,
            active_goal=active_goal,
            state=state,
            world=world,
            original_validation=original_validation,
        )
        self._current_plans[agent_id] = deepcopy(result.final_plan)
        if result.replanned:
            self._plan_runtime[agent_id] = self._new_plan_runtime(world)
        return result

    def process_feedback(
        self,
        agent_id: str,
        world: WorldContext,
    ) -> FeedbackProcessingResult:
        self._require_agent(agent_id)
        self._require_active_agent(agent_id)
        self._check_world(agent_id, world)

        state = self.state_manager.get_state(agent_id)
        current_goal = self.goal_manager.get_active_goal(agent_id)
        if current_goal is None:
            current_goal = self.goal_manager.select_active_goal(
                agent_id,
                state,
            )

        evaluation = self.evaluator.evaluate(
            current_goal,
            state,
            world,
        )
        self.goal_manager.apply_evaluation(
            agent_id,
            evaluation,
        )

        next_goal: Goal | None
        if evaluation.new_status in {
            GoalStatus.COMPLETED,
            GoalStatus.FAILED,
        }:
            self._clear_current_plan(agent_id)
            try:
                next_goal = self.goal_manager.select_active_goal(
                    agent_id,
                    state,
                )
            except ValueError:
                next_goal = None
        else:
            next_goal = self.goal_manager.get_active_goal(agent_id)

        return FeedbackProcessingResult(
            agent_id=agent_id,
            evaluation=evaluation,
            next_goal=next_goal,
        )

    def snapshot(self, agent_id: str) -> dict[str, object]:
        self._require_agent(agent_id)
        current_plan = self.get_current_plan(agent_id)
        runtime = self.get_plan_runtime(agent_id)
        return {
            "agent_id": agent_id,
            "is_active": self.is_agent_active(agent_id),
            "inactive_reason": self.state_manager.get_inactive_reason(
                agent_id
            ),
            "persona": self.get_persona(agent_id).to_dict(),
            "state": self.get_state(agent_id).to_dict(),
            "goals": [goal.to_dict() for goal in self.get_goals(agent_id)],
            "current_plan": (
                current_plan.to_dict() if current_plan is not None else None
            ),
            "plan_runtime": (
                runtime.to_dict() if runtime is not None else None
            ),
            "action_history": self.get_action_history(agent_id),
        }

    def export_snapshot(self) -> dict[str, Any]:
        """Return a complete JSON-serializable Role2 runtime snapshot."""
        return {
            "snapshot_version": self.SNAPSHOT_VERSION,
            "action_history_limit": self._action_history_limit,
            "agents": {
                agent_id: self.snapshot(agent_id)
                for agent_id in self.list_agents()
            },
            "processed_events": deepcopy(self._processed_events),
            "decision_requests": deepcopy(self._decision_requests),
            "action_requests": deepcopy(self._action_requests),
        }

    def import_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Atomically replace Role2 runtime state from a validated snapshot."""
        if not isinstance(snapshot, dict):
            raise ValueError("Role2 snapshot must be a JSON object")
        if snapshot.get("snapshot_version") != self.SNAPSHOT_VERSION:
            raise ValueError(
                "Unsupported Role2 snapshot version: "
                f"{snapshot.get('snapshot_version')!r}"
            )
        raw_agents = snapshot.get("agents")
        if not isinstance(raw_agents, dict) or not raw_agents:
            raise ValueError("Role2 snapshot agents must be a non-empty object")

        history_limit = snapshot.get(
            "action_history_limit",
            self._action_history_limit,
        )
        if not isinstance(history_limit, int) or history_limit <= 0:
            raise ValueError("Invalid action_history_limit in snapshot")

        # Build every component off to the side first. Assignment occurs only
        # after all records validate, so a damaged snapshot cannot half-restore.
        new_state_manager = StateManager()
        new_goal_manager = GoalManager()
        new_agent_ids: set[str] = set()
        new_plans: dict[str, Plan] = {}
        new_runtime: dict[str, PlanRuntimeInfo] = {}
        new_history: dict[str, list[dict[str, Any]]] = {}
        personas: list[Persona] = []

        for agent_id, raw_agent in raw_agents.items():
            if not isinstance(agent_id, str) or not agent_id:
                raise ValueError("Snapshot agent IDs must be non-empty strings")
            if not isinstance(raw_agent, dict):
                raise ValueError(f"Snapshot agent entry must be an object: {agent_id}")

            persona = Persona(**self._require_dict(raw_agent, "persona"))
            if persona.agent_id != agent_id:
                raise ValueError("Snapshot persona.agent_id does not match key")
            state = AgentState(**self._require_dict(raw_agent, "state"))
            if state.agent_id != agent_id:
                raise ValueError("Snapshot state.agent_id does not match key")
            raw_goals = raw_agent.get("goals")
            if not isinstance(raw_goals, list):
                raise ValueError(f"Snapshot goals must be a list: {agent_id}")
            goals = [Goal(**goal) for goal in raw_goals]

            new_state_manager.register_agent(persona, state)
            new_goal_manager.register_goals(agent_id, goals)
            inactive_reason = raw_agent.get("inactive_reason")
            if inactive_reason is not None:
                if not isinstance(inactive_reason, str):
                    raise ValueError("inactive_reason must be a string or null")
                new_state_manager.deactivate_agent(agent_id, inactive_reason)

            raw_plan = raw_agent.get("current_plan")
            raw_runtime = raw_agent.get("plan_runtime")
            if raw_plan is not None:
                if not isinstance(raw_plan, dict):
                    raise ValueError("current_plan must be an object or null")
                new_plans[agent_id] = self._plan_from_dict(raw_plan)
                if not isinstance(raw_runtime, dict):
                    raise ValueError(
                        "plan_runtime is required when current_plan exists"
                    )
                new_runtime[agent_id] = self._runtime_from_dict(raw_runtime)
            elif raw_runtime is not None:
                raise ValueError("plan_runtime cannot exist without current_plan")

            raw_history = raw_agent.get("action_history", [])
            if not isinstance(raw_history, list) or not all(
                isinstance(item, dict) for item in raw_history
            ):
                raise ValueError("action_history must be a list of objects")
            new_history[agent_id] = deepcopy(raw_history[-history_limit:])
            new_agent_ids.add(agent_id)
            personas.append(persona)

        processed_events = snapshot.get("processed_events", {})
        decision_requests = snapshot.get("decision_requests", {})
        action_requests = snapshot.get("action_requests", {})
        for name, value in (
            ("processed_events", processed_events),
            ("decision_requests", decision_requests),
            ("action_requests", action_requests),
        ):
            if not isinstance(value, dict):
                raise ValueError(f"{name} must be an object")

        self.state_manager = new_state_manager
        self.goal_manager = new_goal_manager
        self._agent_ids = new_agent_ids
        self._current_plans = new_plans
        self._plan_runtime = new_runtime
        self._action_history = new_history
        self._action_history_limit = history_limit
        self._processed_events = deepcopy(processed_events)
        self._decision_requests = deepcopy(decision_requests)
        self._action_requests = deepcopy(action_requests)
        for persona in personas:
            self._register_planner_persona(persona)

    def save_snapshot(
        self,
        path: str | Path,
        keep_backup: bool = True,
    ) -> str:
        """Atomically write a snapshot and optionally retain the prior file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        backup = destination.with_name(destination.name + ".bak")

        payload = json.dumps(
            self.export_snapshot(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        if keep_backup and destination.exists():
            shutil.copy2(destination, backup)

        try:
            with temporary.open("w", encoding="utf-8") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        return str(destination)

    def load_snapshot(
        self,
        path: str | Path,
        allow_backup: bool = True,
    ) -> str:
        """Load a snapshot, falling back to ``.bak`` if the main file is bad."""
        destination = Path(path)
        candidates = [destination]
        backup = destination.with_name(destination.name + ".bak")
        if allow_backup:
            candidates.append(backup)

        errors: list[str] = []
        for candidate in candidates:
            if not candidate.exists():
                errors.append(f"missing: {candidate}")
                continue
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                self.import_snapshot(payload)
                return str(candidate)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                errors.append(f"{candidate}: {exc}")

        raise ValueError("Unable to restore Role2 snapshot; " + " | ".join(errors))

    def _resolve_event_targets(
        self,
        event: GameEvent,
        affected_agent_ids: Iterable[str] | None,
    ) -> list[str]:
        if affected_agent_ids is not None:
            targets = list(dict.fromkeys(affected_agent_ids))
        else:
            payload_targets = event.payload.get("affected_agent_ids")
            if isinstance(payload_targets, list):
                targets = list(dict.fromkeys(
                    str(value) for value in payload_targets
                ))
            elif event.target_id is not None:
                targets = [event.target_id]
            else:
                raise ValueError(
                    "Event requires target_id, affected_agent_ids, "
                    "or payload.affected_agent_ids"
                )

        for agent_id in targets:
            self._require_agent(agent_id)
        return targets

    def _new_plan_runtime(
        self,
        world: WorldContext,
        request_id: str | None = None,
        plan_ttl_steps: int | float | None = None,
        planner_error: str | None = None,
    ) -> PlanRuntimeInfo:
        revision = self._world_revision(world)
        expires_raw = world.world_facts.get(
            "plan_expires_at",
            world.world_facts.get("plan_expires_revision"),
        )
        ttl = (
            plan_ttl_steps
            if plan_ttl_steps is not None
            else world.world_facts.get("plan_ttl_steps")
        )
        expires: int | float | None = None
        if isinstance(expires_raw, (int, float)) and not isinstance(expires_raw, bool):
            expires = expires_raw
        elif (
            isinstance(ttl, (int, float))
            and not isinstance(ttl, bool)
            and isinstance(revision, (int, float))
            and not isinstance(revision, bool)
        ):
            if ttl < 0:
                raise ValueError("plan_ttl_steps cannot be negative")
            expires = revision + ttl
        return PlanRuntimeInfo(
            plan_id=f"plan_{uuid4().hex}",
            created_revision=revision,
            expires_revision=expires,
            request_id=request_id,
            planner_error=planner_error,
        )

    def _plan_runtime_errors(
        self,
        plan: Plan,
        runtime: PlanRuntimeInfo,
        world: WorldContext,
    ) -> list[str]:
        errors: list[str] = []
        if world.world_facts.get("plan_expired") is True:
            errors.append("current plan is expired")
        current_revision = self._world_revision(world)
        if (
            runtime.expires_revision is not None
            and isinstance(current_revision, (int, float))
            and not isinstance(current_revision, bool)
            and current_revision > runtime.expires_revision
        ):
            errors.append("current plan is expired")
        valid_plan_ids = world.world_facts.get("valid_plan_ids")
        if (
            isinstance(valid_plan_ids, list)
            and runtime.plan_id not in valid_plan_ids
        ):
            errors.append("current plan is no longer authorized by the world")
        if plan.steps and len(set(runtime.executed_steps)) >= len(plan.steps):
            errors.append("current plan has already been fully executed")
        return errors

    def _clear_current_plan(self, agent_id: str) -> None:
        self._current_plans.pop(agent_id, None)
        self._plan_runtime.pop(agent_id, None)

    def _append_event_history(
        self,
        agent_id: str,
        event: GameEvent,
        ignored: bool,
    ) -> None:
        event_type = event.event_type.strip().lower()
        action: str | None = None
        success: bool | None = None
        if event_type.startswith("action_"):
            action = event_type[len("action_"):]
            for suffix, value in (("_succeeded", True), ("_failed", False)):
                if action.endswith(suffix):
                    action = action[:-len(suffix)]
                    success = value
                    break
        elif event_type in {
            "trade_result", "promise", "breach", "team_result",
            "duty_assignment", "vote_result", "overheard", "elimination",
        }:
            action = event_type
            raw_success = event.payload.get("success")
            if isinstance(raw_success, bool):
                success = raw_success

        entry = {
            "kind": "event",
            "sequence": len(self._action_history[agent_id]) + 1,
            "event_id": event.event_id,
            "event_type": event.event_type,
            "action": action,
            "actor_id": event.actor_id,
            "target_id": event.target_id,
            "location_id": event.location_id,
            "timestamp": event.timestamp,
            "success": success,
            "ignored": ignored,
            "payload": deepcopy(event.payload),
        }
        self._append_history(agent_id, entry)

    def _append_history(
        self,
        agent_id: str,
        entry: dict[str, Any],
    ) -> None:
        history = self._action_history.setdefault(agent_id, [])
        history.append(deepcopy(entry))
        overflow = len(history) - self._action_history_limit
        if overflow > 0:
            del history[:overflow]

    def _register_planner_persona(self, persona: Persona) -> None:
        register_persona = getattr(self.planner, "register_persona", None)
        if callable(register_persona):
            register_persona(persona)

    @classmethod
    def _world_revision(cls, world: WorldContext) -> int | float | str | None:
        for key in cls._REVISION_KEYS:
            value = world.world_facts.get(key)
            if isinstance(value, (int, float, str)) and not isinstance(value, bool):
                return value
        return None

    @staticmethod
    def _fingerprint(value: Any) -> str:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _normalize_request_id(request_id: str | None) -> str | None:
        if request_id is None:
            return None
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a non-empty string")
        return request_id.strip()

    @staticmethod
    def _require_dict(data: dict[str, Any], key: str) -> dict[str, Any]:
        value = data.get(key)
        if not isinstance(value, dict):
            raise ValueError(f"Snapshot field must be an object: {key}")
        return dict(value)

    @staticmethod
    def _plan_from_dict(data: dict[str, Any]) -> Plan:
        raw_steps = data.get("steps")
        if not isinstance(raw_steps, list):
            raise ValueError("Snapshot plan steps must be a list")
        steps: list[PlanStep] = []
        for raw_step in raw_steps:
            if not isinstance(raw_step, dict):
                raise ValueError("Snapshot plan step must be an object")
            parameters = raw_step.get("parameters", {})
            if not isinstance(parameters, dict):
                raise ValueError("Snapshot plan parameters must be an object")
            steps.append(PlanStep(
                action=str(raw_step.get("action", "")),
                target_id=raw_step.get("target_id"),
                purpose=str(raw_step.get("purpose", "")),
                parameters=dict(parameters),
            ))
        return Plan(
            agent_id=str(data.get("agent_id", "")),
            goal_id=str(data.get("goal_id", "")),
            steps=steps,
            planner_type=str(data.get("planner_type", "rule_based")),
            reasoning_summary=str(data.get("reasoning_summary", "")),
        )

    @staticmethod
    def _runtime_from_dict(data: dict[str, Any]) -> PlanRuntimeInfo:
        executed_steps = data.get("executed_steps", [])
        if not isinstance(executed_steps, list) or not all(
            isinstance(item, int) and item >= 0 for item in executed_steps
        ):
            raise ValueError("executed_steps must be a list of non-negative integers")
        expires = data.get("expires_revision")
        if expires is not None and (
            not isinstance(expires, (int, float)) or isinstance(expires, bool)
        ):
            raise ValueError("expires_revision must be numeric or null")
        plan_id = data.get("plan_id")
        if not isinstance(plan_id, str) or not plan_id:
            raise ValueError("plan_runtime.plan_id must be a non-empty string")
        return PlanRuntimeInfo(
            plan_id=plan_id,
            created_revision=data.get("created_revision"),
            expires_revision=expires,
            request_id=data.get("request_id"),
            executed_steps=list(dict.fromkeys(executed_steps)),
            planner_error=data.get("planner_error"),
        )

    @classmethod
    def _decision_result_from_dict(
        cls,
        data: dict[str, Any],
    ) -> AgentDecisionResult:
        state_data = dict(data["state"])
        relationships = {
            target_id: RelationshipState.from_dict(value)
            for target_id, value in state_data.get("relationships", {}).items()
        }
        state_data["relationships"] = relationships
        validation_data = data["validation"]
        return AgentDecisionResult(
            agent_id=str(data["agent_id"]),
            state=AgentState(**state_data),
            active_goal=Goal(**data["active_goal"]),
            plan=cls._plan_from_dict(data["plan"]),
            validation=PlanValidationResult(
                is_valid=bool(validation_data["is_valid"]),
                errors=list(validation_data.get("errors", [])),
            ),
            plan_id=data.get("plan_id"),
            used_fallback=bool(data.get("used_fallback", False)),
            planner_error=data.get("planner_error"),
        )

    def _require_agent(self, agent_id: str) -> None:
        if agent_id not in self._agent_ids:
            raise KeyError(f"Unknown agent: {agent_id}")

    def _require_active_agent(self, agent_id: str) -> None:
        if self.state_manager.is_active(agent_id):
            return
        reason = self.state_manager.get_inactive_reason(agent_id)
        raise ValueError(
            f"Inactive agent cannot decide or replan: "
            f"{agent_id} ({reason})"
        )

    @staticmethod
    def _check_world(agent_id: str, world: WorldContext) -> None:
        if world.agent_id != agent_id:
            raise ValueError(
                "world.agent_id must match requested agent_id"
            )
