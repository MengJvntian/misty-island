from copy import deepcopy
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.loaders import load_agent_config, load_world_context
from game.agents.models import Goal, Plan, PlanStep
from game.agents.plan_validator import PlanValidator
from game.agents.planner import RuleBasedPlanner
from game.agents.replanning import ReplanningService
from game.agents.state_manager import StateManager


class InvalidPlanner:
    def generate_plan(self, agent_id, active_goal, state, world):
        return Plan(
            agent_id=agent_id,
            goal_id=active_goal.goal_id,
            steps=[
                PlanStep(
                    action="move",
                    target_id="nonexistent_place",
                    purpose="故意生成非法计划",
                )
            ],
            planner_type="invalid_test",
        )


class ReplanningTests(unittest.TestCase):
    def setUp(self) -> None:
        config = load_agent_config(
            PROJECT_ROOT / "data" / "agents" / "doctor.json"
        )
        self.world = load_world_context(
            PROJECT_ROOT / "data" / "world_contexts" / "doctor.json"
        )
        state_manager = StateManager()
        state_manager.register_agent(
            config.persona,
            config.initial_state,
        )
        self.state = state_manager.get_state(
            config.persona.agent_id
        )
        self.goal = Goal(
            goal_id="find_water",
            description="前往毒雾区寻找淡水",
            base_priority=0.8,
            metadata={"plan_template": [{
                "action": "move", "target_id": "fog",
                "purpose": "前往毒雾搜集区寻找淡水", "parameters": {},
            }]},
        )
        self.agent_id = config.persona.agent_id

    def test_invalid_old_plan_is_replanned(self) -> None:
        planner = RuleBasedPlanner()
        original_plan = Plan(
            agent_id=self.agent_id,
            goal_id=self.goal.goal_id,
            steps=[PlanStep(
                action="move", target_id="fog",
                purpose="前往毒雾搜集区寻找淡水", parameters={},
            )],
        )
        changed_world = deepcopy(self.world)
        changed_world.reachable_locations = []

        result = ReplanningService(
            planner,
            PlanValidator(),
        ).recover_plan(
            original_plan,
            self.goal,
            self.state,
            changed_world,
        )

        self.assertTrue(result.replanned)
        self.assertFalse(result.used_fallback)
        self.assertTrue(result.final_validation.is_valid)
        self.assertEqual(len(result.final_plan.steps), 1)
        self.assertEqual(result.final_plan.steps[0].action, "wait")

    def test_fallback_is_used_when_primary_plan_is_invalid(self) -> None:
        existing_plan = Plan(
            agent_id=self.agent_id,
            goal_id=self.goal.goal_id,
            steps=[
                PlanStep(
                    action="move",
                    target_id="blocked_place",
                )
            ],
        )
        wait_world = deepcopy(self.world)
        wait_world.available_actions = ["wait"]
        wait_world.nearby_entities = []
        wait_world.reachable_locations = []
        wait_world.interactable_targets = []

        result = ReplanningService(
            InvalidPlanner(),
            PlanValidator(),
        ).recover_plan(
            existing_plan,
            self.goal,
            self.state,
            wait_world,
        )

        self.assertTrue(result.used_fallback)
        self.assertTrue(result.final_validation.is_valid)
        self.assertEqual(result.final_plan.planner_type, "fallback")
        self.assertEqual(result.final_plan.steps[0].action, "wait")


if __name__ == "__main__":
    unittest.main()
