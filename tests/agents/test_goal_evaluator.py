from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.goal_evaluator import GoalEvaluator
from game.agents.loaders import load_agent_config, load_world_context
from game.agents.models import Goal, GoalStatus
from game.agents.state_manager import StateManager


class GoalEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_agent_config(
            PROJECT_ROOT / "data" / "agents" / "doctor.json"
        )
        self.world = load_world_context(
            PROJECT_ROOT / "data" / "world_contexts" / "doctor.json"
        )
        self.state_manager = StateManager()
        self.state_manager.register_agent(
            self.config.persona,
            self.config.initial_state,
        )
        self.agent_id = self.config.persona.agent_id
        self.goal = Goal(
            goal_id="secure_water",
            description="确保孤岛上的淡水供应",
            base_priority=0.9,
            status=GoalStatus.ACTIVE,
            success_conditions=[{"type": "world_fact_true", "key": "water_secured"}],
            failure_conditions=[{"type": "world_fact_true", "key": "water_lost"}],
        )

    def test_world_fact_can_complete_goal(self) -> None:
        self.world.world_facts["water_secured"] = True
        result = GoalEvaluator().evaluate(
            self.goal,
            self.state_manager.get_state(self.agent_id),
            self.world,
        )
        self.assertEqual(result.new_status, GoalStatus.COMPLETED)

    def test_failure_takes_precedence_over_success(self) -> None:
        self.world.world_facts["water_secured"] = True
        self.world.world_facts["water_lost"] = True
        result = GoalEvaluator().evaluate(
            self.goal,
            self.state_manager.get_state(self.agent_id),
            self.world,
        )
        self.assertEqual(result.new_status, GoalStatus.FAILED)

    def test_unmet_conditions_keep_status(self) -> None:
        result = GoalEvaluator().evaluate(
            self.goal,
            self.state_manager.get_state(self.agent_id),
            self.world,
        )
        self.assertEqual(result.new_status, GoalStatus.ACTIVE)


if __name__ == "__main__":
    unittest.main()
