from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.loaders import load_world_context
from game.agents.models import Plan, PlanStep
from game.agents.plan_validator import PlanValidator


class PlanValidatorTests(unittest.TestCase):
    def test_invalid_move_target_is_rejected(self) -> None:
        world = load_world_context(
            PROJECT_ROOT / "data" / "mock_world.json"
        )
        plan = Plan(
            agent_id="npc_doctor",
            goal_id="test_goal",
            steps=[
                PlanStep(
                    action="move",
                    target_id="moon",
                    purpose="测试非法地点",
                )
            ],
        )

        result = PlanValidator().validate(plan, world)

        self.assertFalse(result.is_valid)
        self.assertTrue(result.errors)


if __name__ == "__main__":
    unittest.main()
