from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents import (
    AgentConfig,
    AgentState,
    AgentSystem,
    GameEvent,
    Goal,
    GoalStatus,
    Persona,
    Plan,
    PlanStep,
    WorldContext,
)


TRADER_ID = "npc_trader"
TARGET_ID = "npc_mayor"


class FixedTradePlanner:
    """模拟 Role3，为 Role2 提供一份结构化交易计划。"""

    def generate_plan(
        self,
        agent_id: str,
        active_goal: Goal,
        state: AgentState,
        world: WorldContext,
    ) -> Plan:
        return Plan(
            agent_id=agent_id,
            goal_id=active_goal.goal_id,
            steps=[
                PlanStep(
                    action="propose_trade",
                    target_id=TARGET_ID,
                    purpose="用一份药品交换两份食物",
                    parameters={
                        "trade_id": "trade_001",
                        "offer": {
                            "medicine": 1,
                        },
                        "request": {
                            "food": 2,
                        },
                    },
                )
            ],
            planner_type="integration_test",
            reasoning_summary="食物不足，因此向附近角色提出交易。",
        )


class FakeRole4Runtime:
    """模拟 Role4 的权威世界与动作执行层。"""

    def __init__(self) -> None:
        self.inventories = {
            TRADER_ID: {
                "medicine": 2,
                "food": 0,
            },
            TARGET_ID: {
                "medicine": 0,
                "food": 3,
            },
        }

    def execute_decision(
        self,
        decision,
        world: WorldContext,
    ) -> tuple[WorldContext, list[GameEvent]]:
        if not decision.validation.is_valid:
            raise ValueError(
                "Role4 must not execute an invalid plan"
            )

        updated_world = deepcopy(world)
        result_events: list[GameEvent] = []

        for index, step in enumerate(decision.plan.steps):
            if step.action != "propose_trade":
                raise ValueError(
                    f"Unsupported test action: {step.action}"
                )

            self._execute_trade(
                actor_id=decision.agent_id,
                target_id=step.target_id,
                parameters=step.parameters,
            )

            updated_world.world_facts[
                "trade_completed"
            ] = True
            updated_world.world_facts[
                "completed_trade_id"
            ] = step.parameters["trade_id"]

            result_events.append(
                GameEvent(
                    event_id=f"role4_result_{index + 1}",
                    event_type="trade_completed",
                    actor_id=decision.agent_id,
                    target_id=step.target_id,
                    location_id=updated_world.location_id,
                    intensity=1.0,
                    timestamp=index + 1,
                    payload={
                        "trade_id": step.parameters[
                            "trade_id"
                        ],
                        "offer": deepcopy(
                            step.parameters["offer"]
                        ),
                        "request": deepcopy(
                            step.parameters["request"]
                        ),
                    },
                )
            )

        return updated_world, result_events

    def _execute_trade(
        self,
        actor_id: str,
        target_id: str | None,
        parameters: dict,
    ) -> None:
        if target_id is None:
            raise ValueError("Trade target is required")

        if actor_id not in self.inventories:
            raise KeyError(
                f"Unknown actor inventory: {actor_id}"
            )

        if target_id not in self.inventories:
            raise KeyError(
                f"Unknown target inventory: {target_id}"
            )

        offer = parameters["offer"]
        request = parameters["request"]

        actor_inventory = self.inventories[actor_id]
        target_inventory = self.inventories[target_id]

        self._check_inventory(actor_inventory, offer)
        self._check_inventory(target_inventory, request)

        self._transfer(
            source=actor_inventory,
            destination=target_inventory,
            items=offer,
        )
        self._transfer(
            source=target_inventory,
            destination=actor_inventory,
            items=request,
        )

    @staticmethod
    def _check_inventory(
        inventory: dict[str, int],
        items: dict[str, int],
    ) -> None:
        for item_id, quantity in items.items():
            if inventory.get(item_id, 0) < quantity:
                raise ValueError(
                    f"Insufficient inventory: {item_id}"
                )

    @staticmethod
    def _transfer(
        source: dict[str, int],
        destination: dict[str, int],
        items: dict[str, int],
    ) -> None:
        for item_id, quantity in items.items():
            source[item_id] = (
                source.get(item_id, 0) - quantity
            )
            destination[item_id] = (
                destination.get(item_id, 0) + quantity
            )


class Role4IntegrationFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = AgentSystem(
            planner=FixedTradePlanner()
        )

        self.system.register_agent(
            AgentConfig(
                persona=Persona(
                    agent_id=TRADER_ID,
                    name="交易测试角色",
                    role="医生",
                    background="用于验证 Role2 与 Role4 的交易接口。",
                    personality={
                        "openness": 0.5,
                        "conscientiousness": 0.7,
                        "extraversion": 0.4,
                        "agreeableness": 0.6,
                        "neuroticism": 0.3,
                    },
                ),
                initial_state=AgentState(
                    agent_id=TRADER_ID,
                    location_id="town_square",
                    task_state="seeking_food",
                ),
                goals=[
                    Goal(
                        goal_id="obtain_food",
                        description="通过交易获得食物。",
                        base_priority=1.0,
                        success_conditions=[
                            {
                                "type": "world_fact_true",
                                "key": "trade_completed",
                            }
                        ],
                    )
                ],
            )
        )

        self.world = WorldContext(
            agent_id=TRADER_ID,
            location_id="town_square",
            nearby_entities=[TARGET_ID],
            available_actions=[
                "propose_trade",
                "wait",
            ],
            reachable_locations=[],
            interactable_targets=[],
            world_facts={
                "trade_completed": False,
            },
        )

        self.runtime = FakeRole4Runtime()

    def test_trade_plan_is_executed_and_returned_as_feedback(
        self,
    ) -> None:
        # Role2：生成并验证计划。
        decision = self.system.decide(
            TRADER_ID,
            self.world,
        )

        self.assertTrue(
            decision.validation.is_valid,
            decision.validation.errors,
        )
        self.assertEqual(
            decision.active_goal.goal_id,
            "obtain_food",
        )
        self.assertEqual(
            decision.plan.steps[0].action,
            "propose_trade",
        )

        # Role4：只执行已经通过 Role2 校验的计划。
        updated_world, result_events = (
            self.runtime.execute_decision(
                decision,
                self.world,
            )
        )

        # Role4：将动作结果事件回传给 Role2。
        for event in result_events:
            affected = self.system.handle_event(
                event,
                affected_agent_ids=[TRADER_ID],
            )
            self.assertEqual(
                affected,
                [TRADER_ID],
            )

        # 验证 Role4 的权威世界确实发生变化。
        self.assertEqual(
            self.runtime.inventories[TRADER_ID],
            {
                "medicine": 1,
                "food": 2,
            },
        )
        self.assertEqual(
            self.runtime.inventories[TARGET_ID],
            {
                "medicine": 1,
                "food": 1,
            },
        )
        self.assertTrue(
            updated_world.world_facts[
                "trade_completed"
            ]
        )
        self.assertEqual(
            updated_world.world_facts[
                "completed_trade_id"
            ],
            "trade_001",
        )

        # Role2：读取更新后的世界事实并处理目标反馈。
        feedback = self.system.process_feedback(
            TRADER_ID,
            updated_world,
        )

        self.assertEqual(
            feedback.evaluation.goal_id,
            "obtain_food",
        )
        self.assertEqual(
            feedback.evaluation.new_status,
            GoalStatus.COMPLETED,
        )
        self.assertIsNone(feedback.next_goal)

        # 目标结束后，旧计划应从 Role2 中清除。
        self.assertIsNone(
            self.system.get_current_plan(TRADER_ID)
        )


if __name__ == "__main__":
    unittest.main()
