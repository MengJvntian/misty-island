from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.loaders import load_agent_config
from game.agents.models import GameEvent
from game.agents.state_manager import StateManager


class ExtendedEventStateTests(unittest.TestCase):
    def setUp(self) -> None:
        config = load_agent_config(
            PROJECT_ROOT / "data" / "agents" / "doctor.json"
        )
        self.agent_id = config.persona.agent_id
        self.manager = StateManager()
        self.manager.register_agent(
            config.persona,
            config.initial_state,
        )

    def _event(
        self,
        event_type: str,
        *,
        actor_id: str = "npc_mayor",
        payload: dict | None = None,
    ) -> GameEvent:
        return GameEvent(
            event_id=f"event_{event_type}",
            event_type=event_type,
            actor_id=actor_id,
            target_id=self.agent_id,
            location_id="residential",
            intensity=1.0,
            payload=payload or {},
        )

    def test_trade_success_improves_relationship(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event(
                "trade_result",
                payload={"outcome": "success"},
            ),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertEqual(state.task_state, "trade_completed")
        self.assertAlmostEqual(state.emotions["joy"], 0.4)
        self.assertAlmostEqual(
            state.relationships["npc_mayor"].trust,
            0.65,
        )
        self.assertAlmostEqual(
            state.relationships["npc_mayor"].affinity,
            0.60,
        )

    def test_trade_rejection_reduces_trust(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event("trade_rejected"),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertEqual(state.task_state, "trade_rejected")
        self.assertGreater(state.emotions["anger"], 0.0)
        self.assertLess(
            state.relationships["npc_mayor"].trust,
            0.5,
        )

    def test_plain_promise_event_means_established(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event("promise"),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertEqual(state.task_state, "promise_active")
        self.assertGreater(
            state.relationships["npc_mayor"].trust,
            0.5,
        )

    def test_promise_breach_has_strong_social_effect(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event("promise_violated"),
        )
        state = self.manager.get_state(self.agent_id)
        relationship = state.relationships["npc_mayor"]

        self.assertEqual(state.task_state, "promise_breached")
        self.assertAlmostEqual(state.emotions["anger"], 0.30)
        self.assertAlmostEqual(relationship.trust, 0.15)
        self.assertAlmostEqual(relationship.suspicion, 0.30)
        self.assertAlmostEqual(relationship.affinity, 0.25)

    def test_betrayal_updates_emotion_and_relationship(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event("betrayal"),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertEqual(state.task_state, "betrayed")
        self.assertAlmostEqual(state.emotions["anger"], 0.35)
        self.assertAlmostEqual(
            state.relationships["npc_mayor"].trust,
            0.10,
        )
        self.assertAlmostEqual(
            state.relationships["npc_mayor"].suspicion,
            0.35,
        )

    def test_gather_success_updates_task_state(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event(
                "gather_result",
                actor_id="role1",
                payload={"success": True},
            ),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertEqual(state.task_state, "gather_succeeded")
        self.assertGreater(state.emotions["joy"], 0.2)

    def test_duty_assignment_records_normalized_duty(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event(
                "duty_assignment",
                payload={"duty": "Night Watch", "accepted": True},
            ),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertEqual(state.task_state, "duty_night_watch")
        self.assertGreater(
            state.relationships["npc_mayor"].trust,
            0.5,
        )

    def test_vote_cast_without_outcome_means_vote_against(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event("vote_cast"),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertEqual(state.task_state, "under_vote")
        self.assertGreater(state.emotions["fear"], 0.05)

    def test_vote_exile_deactivates_agent(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event(
                "vote_result",
                actor_id="role1",
                payload={"outcome": "exiled"},
            ),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertFalse(self.manager.is_active(self.agent_id))
        self.assertEqual(
            self.manager.get_inactive_reason(self.agent_id),
            "exiled",
        )
        self.assertEqual(state.task_state, "exiled")
        self.assertEqual(state.health, 1.0)

    def test_overheard_discovery_increases_fear(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event(
                "listen_in_result",
                payload={"outcome": "discovered"},
            ),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertEqual(state.task_state, "caught_listening")
        self.assertAlmostEqual(state.emotions["fear"], 0.45)
        self.assertGreater(
            state.relationships["npc_mayor"].suspicion,
            0.0,
        )

    def test_death_elimination_sets_health_to_zero(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event(
                "elimination",
                actor_id="role1",
                payload={"reason": "death"},
            ),
        )
        state = self.manager.get_state(self.agent_id)

        self.assertFalse(self.manager.is_active(self.agent_id))
        self.assertEqual(state.task_state, "dead")
        self.assertEqual(state.health, 0.0)

    def test_inactive_agent_ignores_later_events(self) -> None:
        self.manager.update_from_event(
            self.agent_id,
            self._event(
                "elimination",
                actor_id="role1",
                payload={"reason": "death"},
            ),
        )
        before = self.manager.get_state(self.agent_id)

        self.manager.update_from_event(
            self.agent_id,
            self._event("player_helped_npc", actor_id="player"),
        )
        after = self.manager.get_state(self.agent_id)

        self.assertEqual(after.to_dict(), before.to_dict())

    def test_event_deltas_are_clamped(self) -> None:
        for _ in range(10):
            self.manager.update_from_event(
                self.agent_id,
                self._event("promise_violated"),
            )
        state = self.manager.get_state(self.agent_id)

        for value in state.emotions.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        relationship = state.relationships["npc_mayor"]
        self.assertGreaterEqual(relationship.trust, 0.0)
        self.assertLessEqual(relationship.suspicion, 1.0)
        self.assertGreaterEqual(relationship.affinity, 0.0)


if __name__ == "__main__":
    unittest.main()
