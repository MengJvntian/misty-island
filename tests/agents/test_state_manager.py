from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.loaders import load_agent_config
from game.agents.models import GameEvent
from game.agents.state_manager import StateManager


class StateManagerTests(unittest.TestCase):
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

    def test_initial_state_is_loaded(self) -> None:
        state = self.manager.get_state(self.agent_id)
        self.assertEqual(state.location_id, "residential")
        self.assertEqual(state.task_state, "surviving")
        self.assertAlmostEqual(state.emotions["joy"], 0.2)

    def test_threat_updates_existing_relationship(self) -> None:
        event = GameEvent(
            event_id="event_001",
            event_type="player_threatened_npc",
            actor_id="player",
            target_id=self.agent_id,
            location_id="residential",
            intensity=1.0,
        )

        self.manager.update_from_event(self.agent_id, event)
        state = self.manager.get_state(self.agent_id)

        self.assertGreater(state.emotions["fear"], 0.05)
        self.assertLess(state.relationships["player"].trust, 0.5)
        self.assertGreater(state.relationships["player"].suspicion, 0.0)


if __name__ == "__main__":
    unittest.main()
