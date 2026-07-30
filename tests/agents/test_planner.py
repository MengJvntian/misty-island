from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.goal_manager import GoalManager
from game.agents.loaders import (
    load_agent_config,
    load_world_context,
)
from game.agents.models import (
    AgentState,
    GameEvent,
    Goal,
    WorldContext,
)

from game.agents.planner import RuleBasedPlanner
from game.agents.plan_validator import PlanValidator
from game.agents.state_manager import StateManager


class PlannerTests(unittest.TestCase):
    def test_survival_plan_falls_back_to_wait(self) -> None:
        config = load_agent_config(
            PROJECT_ROOT / "data" / "agents" / "doctor.json"
        )
        world = load_world_context(
            PROJECT_ROOT / "data" / "world_contexts" / "doctor.json"
        )

        state_manager = StateManager()
        state_manager.register_agent(
            config.persona,
            config.initial_state,
        )

        goal_manager = GoalManager()
        goal_manager.register_goals(
            config.persona.agent_id,
            config.goals,
        )

        state = state_manager.get_state(config.persona.agent_id)
        goal = goal_manager.select_active_goal(
            config.persona.agent_id,
            state,
        )
        plan = RuleBasedPlanner().generate_plan(
            config.persona.agent_id,
            goal,
            state,
            world,
        )
        result = PlanValidator().validate(plan, world)

        self.assertEqual(goal.goal_id, "survive_day")
        self.assertTrue(result.is_valid)
        self.assertEqual(plan.steps[0].action, "wait")
        self.assertIsNone(plan.steps[0].target_id)

    def test_plan_template_can_generate_trade_action(self) -> None:
        goal = Goal(
            goal_id="obtain_food",
            description="通过交易获得食物。",
            base_priority=0.8,
            metadata={
                "category": "resource",
                "plan_template": [
                    {
                        "action": "propose_trade",
                        "target_id": "npc_mayor",
                        "purpose": "用药品交换食物",
                        "parameters": {
                            "offer": {
                                "medicine": 1,
                            },
                            "request": {
                                "food": 2,
                            },
                        },
                    }
                ],
            },
        )

        state = AgentState(
            agent_id="npc_doctor",
            location_id="residential",
        )

        world = WorldContext(
            agent_id="npc_doctor",
            location_id="residential",
            nearby_entities=[
                "npc_mayor",
            ],
            available_actions=[
                "propose_trade",
                "wait",
            ],
            reachable_locations=[],
            interactable_targets=[],
            world_facts={},
        )

        plan = RuleBasedPlanner().generate_plan(
            agent_id="npc_doctor",
            active_goal=goal,
            state=state,
            world=world,
        )

        validation = PlanValidator().validate(
            plan,
            world,
        )

        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(
            plan.steps[0].action,
            "propose_trade",
        )
        self.assertEqual(
            plan.steps[0].target_id,
            "npc_mayor",
        )
        self.assertEqual(
            plan.steps[0].parameters["offer"],
            {
                "medicine": 1,
            },
        )
        self.assertTrue(
            validation.is_valid,
            validation.errors,
        )

    def test_invalid_template_step_falls_back_to_wait(
        self,
    ) -> None:
        goal = Goal(
            goal_id="obtain_food",
            description="通过交易获得食物。",
            base_priority=0.8,
            metadata={
                "category": "resource",
                "plan_template": [
                    {
                        "action": "propose_trade",
                        "target_id": "npc_mayor",
                        "purpose": "提出一个缺少请求内容的交易",
                        "parameters": {
                            "offer": {
                                "medicine": 1,
                            },
                            # 故意缺少 request
                        },
                    }
                ],
            },
        )

        state = AgentState(
            agent_id="npc_doctor",
            location_id="residential",
        )

        world = WorldContext(
            agent_id="npc_doctor",
            location_id="residential",
            nearby_entities=[
                "npc_mayor",
            ],
            available_actions=[
                "propose_trade",
                "wait",
            ],
            reachable_locations=[],
            interactable_targets=[],
            world_facts={},
        )

        plan = RuleBasedPlanner().generate_plan(
            agent_id="npc_doctor",
            active_goal=goal,
            state=state,
            world=world,
        )

        validation = PlanValidator().validate(
            plan,
            world,
        )

        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(
            plan.steps[0].action,
            "wait",
        )
        self.assertEqual(
            plan.steps[0].target_id,
            None,
        )
        self.assertTrue(
            validation.is_valid,
            validation.errors,
        )


if __name__ == "__main__":
    unittest.main()
