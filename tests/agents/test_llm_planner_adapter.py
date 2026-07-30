from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents import AgentSystem, LLMPlannerAdapter
from game.agents.loaders import load_world_context


class LLMPlannerAdapterTests(unittest.TestCase):
    def test_adapter_builds_request_and_parses_plan(self) -> None:
        captured = {}

        def fake_llm(request):
            captured.update(request)
            return {
                "agent_id": request["agent_id"],
                "goal_id": request["active_goal"]["goal_id"],
                "steps": [
                    {
                        "action": "wait",
                        "target_id": None,
                        "purpose": "等待新的信息"
                    }
                ],
                "planner_type": "llm",
                "reasoning_summary": "测试适配器"
            }

        system = AgentSystem(
            planner=LLMPlannerAdapter(fake_llm)
        )
        system.load_agent(
            PROJECT_ROOT / "data" / "agents" / "doctor.json"
        )
        world = load_world_context(
            PROJECT_ROOT / "data" / "world_contexts" / "doctor.json"
        )

        decision = system.decide("npc_doctor", world)

        self.assertEqual(captured["interface_version"], "0.2")
        self.assertEqual(
            captured["persona"]["name"],
            "林霜",
        )
        self.assertEqual(
            decision.plan.planner_type,
            "llm",
        )
        self.assertTrue(decision.validation.is_valid)

    def test_adapter_exposes_extended_action_specs(
        self,
    ) -> None:
        captured = {}

        def fake_llm(request):
            captured.update(request)

            return {
                "agent_id": request["agent_id"],
                "goal_id": request["active_goal"]["goal_id"],
                "steps": [
                    {
                        "action": "wait",
                        "target_id": None,
                        "purpose": "等待新的信息",
                        "parameters": {},
                    }
                ],
                "planner_type": "llm",
                "reasoning_summary": "测试动作合同传递。",
            }

        system = AgentSystem(
            planner=LLMPlannerAdapter(fake_llm)
        )
        system.load_agent(
            PROJECT_ROOT
            / "data"
            / "agents"
            / "doctor.json"
        )

        world = load_world_context(
            PROJECT_ROOT
            / "data"
            / "world_contexts"
            / "doctor.json"
        )

        # 模拟 Role4 在当前场景中开放交易动作。
        world.available_actions.append(
            "propose_trade"
        )
        world.nearby_entities.append(
            "npc_mayor"
        )

        decision = system.decide(
            "npc_doctor",
            world,
        )

        action_specs = captured[
            "available_action_specs"
        ]
        trade_spec = action_specs[
            "propose_trade"
        ]

        self.assertEqual(
            captured["interface_version"],
            "0.2",
        )
        self.assertIn(
            "propose_trade",
            action_specs,
        )
        self.assertTrue(
            trade_spec["requires_target"]
        )
        self.assertEqual(
            trade_spec["target_scope"],
            "nearby",
        )
        self.assertEqual(
            trade_spec["required_parameters"],
            {
                "offer": "dict",
                "request": "dict",
            },
        )
        self.assertEqual(
            trade_spec["optional_parameters"],
            {
                "trade_id": "str",
                "message": "str",
            },
        )
        self.assertTrue(
            decision.validation.is_valid,
            decision.validation.errors,
        )

    def test_llm_can_generate_valid_trade_plan(
        self,
    ) -> None:
        captured = {}

        def fake_llm(request):
            captured.update(request)

            return {
                "agent_id": request["agent_id"],
                "goal_id": request[
                    "active_goal"
                ]["goal_id"],
                "steps": [
                    {
                        "action": "propose_trade",
                        "target_id": "npc_mayor",
                        "purpose": "用一份药品交换两份食物",
                        "parameters": {
                            "offer": {
                                "medicine": 1,
                            },
                            "request": {
                                "food": 2,
                            },
                            "message": "诊所愿意提供药品。",
                        },
                    }
                ],
                "planner_type": "llm",
                "reasoning_summary": (
                    "镇长在附近，当前世界允许交易，"
                    "因此提出药品换食物的交易。"
                ),
            }

        system = AgentSystem(
            planner=LLMPlannerAdapter(fake_llm)
        )
        system.load_agent(
            PROJECT_ROOT
            / "data"
            / "agents"
            / "doctor.json"
        )

        world = load_world_context(
            PROJECT_ROOT
            / "data"
            / "world_contexts"
            / "doctor.json"
        )

        world.available_actions.append(
            "propose_trade"
        )
        world.nearby_entities.append(
            "npc_mayor"
        )

        decision = system.decide(
            "npc_doctor",
            world,
        )

        self.assertIn(
            "propose_trade",
            captured["available_action_specs"],
        )

        self.assertTrue(
            decision.validation.is_valid,
            decision.validation.errors,
        )

        self.assertEqual(
            decision.plan.planner_type,
            "llm",
        )
        self.assertEqual(
            len(decision.plan.steps),
            1,
        )
        self.assertEqual(
            decision.plan.steps[0].action,
            "propose_trade",
        )
        self.assertEqual(
            decision.plan.steps[0].target_id,
            "npc_mayor",
        )
        self.assertEqual(
            decision.plan.steps[0].parameters["offer"],
            {
                "medicine": 1,
            },
        )
        self.assertEqual(
            decision.plan.steps[0].parameters["request"],
            {
                "food": 2,
            },
        )


if __name__ == "__main__":
    unittest.main()
