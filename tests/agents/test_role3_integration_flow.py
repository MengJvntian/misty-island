from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents import (  # noqa: E402
    AgentSystem,
    LLMPlannerAdapter,
    WorldContext,
)


class FakeRole3Planner:
    """模拟 Role3 的记忆检索、LLM 调用与原始结果记录。"""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.memory_queries: list[dict[str, Any]] = []
        self.raw_outputs: list[dict[str, Any]] = []

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(deepcopy(request))

        query = (
            request["active_goal"]["description"]
            + " "
            + str(request["world_context"])
        )

        memories = self._retrieve_memories(
            agent_id=request["agent_id"],
            query=query,
            top_k=5,
        )

        response = self._generate_plan(
            request=request,
            memories=memories,
        )

        self.raw_outputs.append(deepcopy(response))
        return response

    def _retrieve_memories(
        self,
        agent_id: str,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        self.memory_queries.append(
            {
                "agent_id": agent_id,
                "query": query,
                "top_k": top_k,
            }
        )

        return [
            {
                "memory_id": "memory_trade_001",
                "agent_id": agent_id,
                "content": "镇长此前表示愿意用食物交换医疗物资。",
                "importance": 0.8,
            }
        ]

    @staticmethod
    def _generate_plan(
        request: dict[str, Any],
        memories: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not memories:
            raise RuntimeError("Role3 did not retrieve any memories")

        return {
            "agent_id": request["agent_id"],
            "goal_id": request["active_goal"]["goal_id"],
            "steps": [
                {
                    "action": "propose_trade",
                    "target_id": "npc_mayor",
                    "purpose": "根据既有记忆向镇长提出医疗物资交易",
                    "parameters": {
                        "offer": {
                            "medicine": 1,
                        },
                        "request": {
                            "food": 2,
                        },
                        "message": "诊所愿意提供一份药品。",
                    },
                }
            ],
            "planner_type": "llm",
            "reasoning_summary": (
                "记忆显示镇长有交易意愿，"
                "且当前世界允许向附近的镇长提出交易。"
            ),
        }


class Role3IntegrationFlowTests(unittest.TestCase):
    def test_memory_augmented_llm_plan_reaches_validator(
        self,
    ) -> None:
        role3 = FakeRole3Planner()

        system = AgentSystem(
            planner=LLMPlannerAdapter(role3),
        )
        system.load_agent(
            PROJECT_ROOT / "data" / "agents" / "doctor.json"
        )

        world = WorldContext(
            agent_id="npc_doctor",
            location_id="clinic",
            nearby_entities=[
                "npc_mayor",
            ],
            available_actions=[
                "wait",
                "propose_trade",
            ],
            reachable_locations=[],
            interactable_targets=[],
            world_facts={},
        )

        result = system.decide(
            "npc_doctor",
            world,
        )

        # Role3 确实被调用。
        self.assertEqual(len(role3.requests), 1)
        self.assertEqual(len(role3.memory_queries), 1)
        self.assertEqual(len(role3.raw_outputs), 1)

        request = role3.requests[0]

        # Role2 向 Role3 提供的是 v0.2 接口。
        self.assertEqual(
            request["interface_version"],
            "0.2",
        )
        self.assertEqual(
            request["agent_id"],
            "npc_doctor",
        )

        # Request 包含规划所需的完整上下文。
        self.assertIsNotNone(request["persona"])
        self.assertEqual(
            request["state"]["agent_id"],
            "npc_doctor",
        )
        self.assertEqual(
            request["world_context"]["location_id"],
            "clinic",
        )

        # 只向 LLM 暴露当前世界中开放且已注册的动作合同。
        self.assertEqual(
            set(request["available_action_specs"]),
            {
                "wait",
                "propose_trade",
            },
        )

        trade_spec = request["available_action_specs"][
            "propose_trade"
        ]

        self.assertTrue(trade_spec["requires_target"])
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

        # Role3 使用活动目标和世界上下文构造了记忆查询。
        memory_query = role3.memory_queries[0]

        self.assertEqual(
            memory_query["agent_id"],
            "npc_doctor",
        )
        self.assertEqual(
            memory_query["top_k"],
            5,
        )
        self.assertIn(
            result.active_goal.description,
            memory_query["query"],
        )
        self.assertIn(
            "npc_mayor",
            memory_query["query"],
        )

        # LLM 计划通过了 Role2 的最终结构校验。
        self.assertTrue(
            result.validation.is_valid,
            result.validation.errors,
        )
        self.assertEqual(
            result.plan.planner_type,
            "llm",
        )
        self.assertEqual(
            result.plan.agent_id,
            "npc_doctor",
        )
        self.assertEqual(
            result.plan.goal_id,
            result.active_goal.goal_id,
        )
        self.assertEqual(
            len(result.plan.steps),
            1,
        )

        step = result.plan.steps[0]

        self.assertEqual(
            step.action,
            "propose_trade",
        )
        self.assertEqual(
            step.target_id,
            "npc_mayor",
        )
        self.assertEqual(
            step.parameters["offer"],
            {
                "medicine": 1,
            },
        )
        self.assertEqual(
            step.parameters["request"],
            {
                "food": 2,
            },
        )

        # AgentSystem 已将通过校验的计划保存为当前计划。
        current_plan = system.get_current_plan("npc_doctor")

        self.assertIsNotNone(current_plan)
        self.assertEqual(
            current_plan.to_dict(),
            result.plan.to_dict(),
        )


if __name__ == "__main__":
    unittest.main()
