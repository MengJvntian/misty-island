from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.goal_manager import GoalManager
from game.agents.loaders import load_agent_config
from game.agents.models import GameEvent
from game.agents.state_manager import StateManager


class GoalManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_agent_config(
            PROJECT_ROOT / "data" / "agents" / "doctor.json"
        )

        self.state_manager = StateManager()
        self.state_manager.register_agent(
            self.config.persona,
            self.config.initial_state,
        )

        self.goal_manager = GoalManager()
        self.goal_manager.register_goals(
            self.config.persona.agent_id,
            self.config.goals,
        )

    def test_initial_goal_is_survival(self) -> None:
        agent_id = self.config.persona.agent_id
        selected = self.goal_manager.select_active_goal(
            agent_id,
            self.state_manager.get_state(agent_id),
        )
        self.assertEqual(selected.goal_id, "survive_day")

    def test_threat_keeps_the_single_survival_goal(self) -> None:
        agent_id = self.config.persona.agent_id

        event = GameEvent(
            event_id="event_test",
            event_type="player_threatened_npc",
            actor_id="player",
            target_id=agent_id,
            location_id="residential",
            intensity=1.0,
        )
        self.state_manager.update_from_event(agent_id, event)

        selected = self.goal_manager.select_active_goal(
            agent_id,
            self.state_manager.get_state(agent_id),
        )
        self.assertEqual(selected.goal_id, "survive_day")


if __name__ == "__main__":
    unittest.main()
