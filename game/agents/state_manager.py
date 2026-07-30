from __future__ import annotations

from copy import deepcopy
from typing import Any

from .models import AgentState, GameEvent, Persona


class StateManager:
    """Own persona, mutable agent state, and event-to-state mappings."""

    _SYSTEM_ACTORS = {
        "system",
        "world",
        "role1",
        "role4",
        "game_master",
    }

    def __init__(self) -> None:
        self._personas: dict[str, Persona] = {}
        self._states: dict[str, AgentState] = {}
        self._inactive_reasons: dict[str, str] = {}

    def register_agent(
        self,
        persona: Persona,
        initial_state: AgentState | None = None,
    ) -> None:
        if persona.agent_id in self._personas:
            raise ValueError(
                f"Agent already registered: {persona.agent_id}"
            )

        if initial_state is not None:
            if initial_state.agent_id != persona.agent_id:
                raise ValueError(
                    "initial_state.agent_id must match persona.agent_id"
                )
            state = deepcopy(initial_state)
        else:
            state = AgentState(agent_id=persona.agent_id)

        self._personas[persona.agent_id] = deepcopy(persona)
        self._states[persona.agent_id] = state

    def get_persona(self, agent_id: str) -> Persona:
        try:
            return deepcopy(self._personas[agent_id])
        except KeyError as exc:
            raise KeyError(f"Unknown agent: {agent_id}") from exc

    def get_state(self, agent_id: str) -> AgentState:
        try:
            return deepcopy(self._states[agent_id])
        except KeyError as exc:
            raise KeyError(f"Unknown agent: {agent_id}") from exc

    def is_active(self, agent_id: str) -> bool:
        self._require_agent(agent_id)
        return agent_id not in self._inactive_reasons

    def get_inactive_reason(self, agent_id: str) -> str | None:
        self._require_agent(agent_id)
        return self._inactive_reasons.get(agent_id)

    def deactivate_agent(
        self,
        agent_id: str,
        reason: str,
    ) -> None:
        self._require_agent(agent_id)
        normalized_reason = reason.strip().lower() or "eliminated"
        self._inactive_reasons[agent_id] = normalized_reason

        state = self._states[agent_id]
        state.task_state = normalized_reason
        if normalized_reason in {"dead", "death", "eliminated"}:
            state.health = 0.0

    def update_from_event(
        self,
        agent_id: str,
        event: GameEvent,
    ) -> None:
        self._require_agent(agent_id)

        # Eliminated agents no longer react to ordinary world events.
        if not self.is_active(agent_id):
            return

        state = self._states[agent_id]
        intensity = event.intensity
        event_type = event.event_type.strip().lower()
        outcome = self._event_outcome(event)
        relationship_target = self._relationship_target(
            agent_id,
            event,
        )

        if event_type == "player_helped_npc":
            state.update_emotions({
                "joy": 0.30 * intensity,
                "fear": -0.10 * intensity,
            })
            self._update_relationship_if_present(
                state,
                event.actor_id,
                {
                    "trust": 0.25 * intensity,
                    "suspicion": -0.15 * intensity,
                    "affinity": 0.20 * intensity,
                },
            )

        elif event_type == "player_threatened_npc":
            state.update_emotions({
                "fear": 0.35 * intensity,
                "anger": 0.20 * intensity,
                "joy": -0.10 * intensity,
            })
            self._update_relationship_if_present(
                state,
                event.actor_id,
                {
                    "trust": -0.30 * intensity,
                    "suspicion": 0.25 * intensity,
                    "affinity": -0.20 * intensity,
                },
            )

        elif event_type == "npc_learned_secret":
            state.update_emotions({
                "fear": 0.20 * intensity,
                "sadness": 0.10 * intensity,
            })
            state.task_state = "protecting_secret"

        elif event_type == "location_changed":
            new_location = event.payload.get("new_location_id")
            if new_location:
                state.location_id = str(new_location)

        elif event_type in {
            "trade_result",
            "trade_success",
            "trade_succeeded",
            "trade_rejected",
            "trade_failed",
        }:
            self._apply_trade_result(
                state,
                event_type,
                outcome,
                relationship_target,
                intensity,
            )

        elif event_type in {
            "promise",
            "promise_established",
            "promise_fulfilled",
            "promise_breached",
            "promise_violated",
            "breach",
        }:
            self._apply_promise_result(
                state,
                event_type,
                outcome,
                relationship_target,
                intensity,
            )

        elif event_type in {
            "team_result",
            "team_formed",
            "cooperation_result",
            "choose_cooperate_result",
            "betrayal",
            "betrayed",
            "choose_betray_result",
        }:
            self._apply_team_result(
                state,
                event_type,
                outcome,
                relationship_target,
                intensity,
            )

        elif event_type in {
            "gather_result",
            "collection_result",
            "scavenge_result",
        }:
            self._apply_gather_result(
                state,
                outcome,
                intensity,
            )

        elif event_type in {
            "duty_assignment",
            "duty_assigned",
        }:
            self._apply_duty_assignment(
                state,
                event,
                relationship_target,
                intensity,
            )

        elif event_type in {
            "vote_result",
            "vote_cast",
        }:
            self._apply_vote_result(
                agent_id,
                state,
                event_type,
                outcome,
                relationship_target,
                intensity,
            )

        elif event_type in {
            "exile",
            "agent_exiled",
            "role_exiled",
        }:
            self._apply_exile(agent_id, state, intensity)

        elif event_type in {
            "overheard",
            "overheard_result",
            "listen_in_result",
        }:
            self._apply_overheard_result(
                state,
                outcome,
                relationship_target,
                intensity,
            )

        elif event_type in {
            "elimination",
            "agent_eliminated",
            "character_eliminated",
            "role_eliminated",
        }:
            self._apply_elimination(agent_id, state, event, intensity)

    def update_emotions(
        self,
        agent_id: str,
        changes: dict[str, float],
    ) -> None:
        self._require_agent(agent_id)
        self._states[agent_id].update_emotions(changes)

    def update_relationship(
        self,
        agent_id: str,
        target_id: str,
        changes: dict[str, float],
    ) -> None:
        self._require_agent(agent_id)
        self._states[agent_id].update_relationship(
            target_id,
            changes,
        )

    def set_task_state(
        self,
        agent_id: str,
        task_state: str,
    ) -> None:
        self._require_agent(agent_id)
        self._states[agent_id].task_state = task_state

    def apply_decay(
        self,
        agent_id: str,
        decay_rate: float = 0.05,
    ) -> None:
        self._require_agent(agent_id)
        self._states[agent_id].apply_emotion_decay(decay_rate)

    def _apply_trade_result(
        self,
        state: AgentState,
        event_type: str,
        outcome: str,
        relationship_target: str | None,
        intensity: float,
    ) -> None:
        if event_type in {"trade_success", "trade_succeeded"}:
            outcome = "success"
        elif event_type == "trade_rejected":
            outcome = "rejected"
        elif event_type == "trade_failed":
            outcome = "failed"

        if outcome in {"success", "succeeded", "accepted", "completed"}:
            state.update_emotions({
                "joy": 0.20 * intensity,
                "fear": -0.05 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": 0.15 * intensity,
                    "suspicion": -0.08 * intensity,
                    "affinity": 0.10 * intensity,
                },
            )
            state.task_state = "trade_completed"
            return

        if outcome in {"rejected", "declined"}:
            state.update_emotions({
                "sadness": 0.10 * intensity,
                "anger": 0.08 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": -0.05 * intensity,
                    "suspicion": 0.06 * intensity,
                    "affinity": -0.05 * intensity,
                },
            )
            state.task_state = "trade_rejected"
            return

        state.update_emotions({
            "sadness": 0.15 * intensity,
            "anger": 0.08 * intensity,
            "fear": 0.05 * intensity,
        })
        state.task_state = "trade_failed"

    def _apply_promise_result(
        self,
        state: AgentState,
        event_type: str,
        outcome: str,
        relationship_target: str | None,
        intensity: float,
    ) -> None:
        if event_type == "promise" and not outcome:
            outcome = "established"
        elif event_type == "promise_established":
            outcome = "established"
        elif event_type == "promise_fulfilled":
            outcome = "fulfilled"
        elif event_type in {
            "promise_breached",
            "promise_violated",
            "breach",
        }:
            outcome = "breached"

        if outcome in {"established", "created", "made", "active"}:
            state.update_emotions({"joy": 0.08 * intensity})
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": 0.12 * intensity,
                    "affinity": 0.10 * intensity,
                },
            )
            state.task_state = "promise_active"
            return

        if outcome in {"fulfilled", "kept", "completed"}:
            state.update_emotions({
                "joy": 0.18 * intensity,
                "fear": -0.05 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": 0.20 * intensity,
                    "suspicion": -0.10 * intensity,
                    "affinity": 0.15 * intensity,
                },
            )
            state.task_state = "promise_fulfilled"
            return

        state.update_emotions({
            "anger": 0.30 * intensity,
            "sadness": 0.20 * intensity,
            "fear": 0.10 * intensity,
        })
        self._update_relationship_if_present(
            state,
            relationship_target,
            {
                "trust": -0.35 * intensity,
                "suspicion": 0.30 * intensity,
                "affinity": -0.25 * intensity,
            },
        )
        state.task_state = "promise_breached"

    def _apply_team_result(
        self,
        state: AgentState,
        event_type: str,
        outcome: str,
        relationship_target: str | None,
        intensity: float,
    ) -> None:
        if event_type == "team_formed":
            outcome = "formed"
        elif event_type in {
            "cooperation_result",
            "choose_cooperate_result",
        } and not outcome:
            outcome = "cooperated"
        elif event_type in {
            "betrayal",
            "betrayed",
            "choose_betray_result",
        }:
            outcome = "betrayed"

        if outcome in {
            "formed",
            "cooperated",
            "cooperate",
            "success",
            "succeeded",
        }:
            state.update_emotions({
                "joy": 0.15 * intensity,
                "fear": -0.05 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": 0.18 * intensity,
                    "suspicion": -0.08 * intensity,
                    "affinity": 0.15 * intensity,
                },
            )
            state.task_state = "teamed"
            return

        if outcome in {"betrayed", "betrayal", "betray"}:
            state.update_emotions({
                "anger": 0.35 * intensity,
                "sadness": 0.20 * intensity,
                "fear": 0.15 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": -0.40 * intensity,
                    "suspicion": 0.35 * intensity,
                    "affinity": -0.30 * intensity,
                },
            )
            state.task_state = "betrayed"
            return

        state.update_emotions({
            "sadness": 0.10 * intensity,
            "anger": 0.05 * intensity,
        })
        self._update_relationship_if_present(
            state,
            relationship_target,
            {
                "trust": -0.08 * intensity,
                "suspicion": 0.05 * intensity,
            },
        )
        state.task_state = "team_failed"

    @staticmethod
    def _apply_gather_result(
        state: AgentState,
        outcome: str,
        intensity: float,
    ) -> None:
        if outcome in {"success", "succeeded", "completed"}:
            state.update_emotions({
                "joy": 0.12 * intensity,
                "fear": -0.05 * intensity,
            })
            state.task_state = "gather_succeeded"
            return

        state.update_emotions({
            "sadness": 0.10 * intensity,
            "anger": 0.05 * intensity,
            "fear": 0.08 * intensity,
        })
        state.task_state = "gather_failed"

    def _apply_duty_assignment(
        self,
        state: AgentState,
        event: GameEvent,
        relationship_target: str | None,
        intensity: float,
    ) -> None:
        duty = self._normalize_identifier(event.payload.get("duty"))
        forced = bool(event.payload.get("forced", False))
        accepted = bool(event.payload.get("accepted", not forced))

        if forced:
            state.update_emotions({
                "anger": 0.12 * intensity,
                "fear": 0.05 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": -0.08 * intensity,
                    "affinity": -0.05 * intensity,
                },
            )
        elif accepted:
            state.update_emotions({"joy": 0.05 * intensity})
            self._update_relationship_if_present(
                state,
                relationship_target,
                {"trust": 0.05 * intensity},
            )

        state.task_state = (
            f"duty_{duty}" if duty else "assigned_duty"
        )

    def _apply_vote_result(
        self,
        agent_id: str,
        state: AgentState,
        event_type: str,
        outcome: str,
        relationship_target: str | None,
        intensity: float,
    ) -> None:
        if event_type == "vote_cast" and not outcome:
            outcome = "against"

        if outcome in {"exiled", "eliminated"}:
            self._apply_exile(agent_id, state, intensity)
            return

        if outcome in {
            "accused",
            "targeted",
            "against",
            "failed",
        }:
            state.update_emotions({
                "fear": 0.20 * intensity,
                "anger": 0.10 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": -0.15 * intensity,
                    "suspicion": 0.20 * intensity,
                    "affinity": -0.10 * intensity,
                },
            )
            state.task_state = "under_vote"
            return

        state.update_emotions({
            "joy": 0.12 * intensity,
            "fear": -0.10 * intensity,
        })
        state.task_state = "vote_cleared"

    def _apply_exile(
        self,
        agent_id: str,
        state: AgentState,
        intensity: float,
    ) -> None:
        state.update_emotions({
            "fear": 0.30 * intensity,
            "sadness": 0.30 * intensity,
            "anger": 0.15 * intensity,
        })
        self.deactivate_agent(agent_id, "exiled")

    def _apply_overheard_result(
        self,
        state: AgentState,
        outcome: str,
        relationship_target: str | None,
        intensity: float,
    ) -> None:
        if not outcome:
            outcome = "success"

        if outcome in {"success", "succeeded", "overheard"}:
            state.update_emotions({
                "joy": 0.05 * intensity,
                "fear": 0.05 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {"suspicion": 0.12 * intensity},
            )
            state.task_state = "processing_overheard_information"
            return

        if outcome in {"discovered", "caught", "exposed"}:
            state.update_emotions({
                "fear": 0.25 * intensity,
                "sadness": 0.08 * intensity,
            })
            self._update_relationship_if_present(
                state,
                relationship_target,
                {
                    "trust": -0.15 * intensity,
                    "suspicion": 0.20 * intensity,
                    "affinity": -0.10 * intensity,
                },
            )
            state.task_state = "caught_listening"
            return

        state.update_emotions({"sadness": 0.05 * intensity})
        state.task_state = "listen_in_failed"

    def _apply_elimination(
        self,
        agent_id: str,
        state: AgentState,
        event: GameEvent,
        intensity: float,
    ) -> None:
        reason = str(
            event.payload.get("reason")
            or event.payload.get("elimination_type")
            or "eliminated"
        ).strip().lower()
        if reason in {"exile", "exiled"}:
            self._apply_exile(agent_id, state, intensity)
            return

        state.update_emotions({
            "fear": 0.50 * intensity,
            "sadness": 0.40 * intensity,
        })
        self.deactivate_agent(agent_id, "dead")

    @staticmethod
    def _event_outcome(event: GameEvent) -> str:
        for key in ("outcome", "result", "status"):
            value = event.payload.get(key)
            if value is not None:
                return str(value).strip().lower()

        success = event.payload.get("success")
        if isinstance(success, bool):
            return "success" if success else "failed"

        return ""

    def _relationship_target(
        self,
        agent_id: str,
        event: GameEvent,
    ) -> str | None:
        for key in (
            "counterparty_id",
            "other_agent_id",
            "partner_id",
            "source_agent_id",
            "subject_id",
        ):
            value = event.payload.get(key)
            if value is not None:
                target_id = str(value)
                if target_id and target_id != agent_id:
                    return target_id

        actor_id = event.actor_id.strip()
        if (
            actor_id
            and actor_id != agent_id
            and actor_id.lower() not in self._SYSTEM_ACTORS
        ):
            return actor_id

        return None

    @staticmethod
    def _update_relationship_if_present(
        state: AgentState,
        target_id: str | None,
        changes: dict[str, float],
    ) -> None:
        if target_id:
            state.update_relationship(target_id, changes)

    @staticmethod
    def _normalize_identifier(value: Any) -> str:
        if value is None:
            return ""
        normalized = "".join(
            character if character.isalnum() else "_"
            for character in str(value).strip().lower()
        )
        return "_".join(part for part in normalized.split("_") if part)

    def _require_agent(self, agent_id: str) -> None:
        if agent_id not in self._states:
            raise KeyError(f"Unknown agent: {agent_id}")
