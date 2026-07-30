from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]

from game.world.unified_api import WorldAPI
from game.agents import PlanStep
from game import Role4IntegrationAdapter


class FakeClient:
    def generate(self, system_prompt: str, user_prompt: str, *, json_mode: bool | None = None, temperature: float | None = None) -> str:
        return (
            '{"agent_id":"npc_doctor",'
            '"goal_id":"protect_patients",'
            '"steps":[{"action":"wait","target_id":null,'
            '"purpose":"safe","parameters":{}}]}'
        )


class UnifiedRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        api = WorldAPI(str(ROOT / "game" / "world" / "npc_data.json"))
        self.adapter = Role4IntegrationAdapter.from_world_api(FakeClient(), api)
        self.adapter.load_agents(ROOT / "data" / "agents")

    def test_role1_world_api_is_authoritative_for_action_execution(self) -> None:
        result = self.adapter.execute_step("npc_doctor", PlanStep(action="wait"))
        self.assertTrue(result.success)
        self.assertEqual(result.event.event_type, "wait")
        self.assertEqual(self.adapter.world_api.day, 1)
        self.assertEqual(self.adapter.world_api.world_state.global_step, 1)

    def test_role1_event_is_mapped_and_written_to_role3_memory(self) -> None:
        targets = self.adapter.handle_role1_event({
            "type": "trade_betray",
            "source": "npc_doctor",
            "targets": ["npc_mayor"],
            "data": {"food": 1},
        })
        self.assertEqual(targets, ["npc_doctor", "npc_mayor"])
        memories = self.adapter.integrated.planner.memory.list_for_agent("npc_doctor")
        self.assertEqual(len(memories), 1)
        self.assertIn("breach", memories[0].tags)

    def test_gather_choice_uses_world_api_settlement(self) -> None:
        result = self.adapter.execute_step(
            "npc_doctor",
            PlanStep(
                action="choose_cooperate",
                target_id="npc_mayor",
                parameters={"interaction_id": "gather_1"},
            ),
        )
        self.assertTrue(result.success, result.reason)
        self.assertEqual(result.event.event_type, "choose_cooperate")
        settled = self.adapter.settle_gather("gather_1", team_size=2)
        self.assertEqual(len(settled), 1)
        self.assertEqual(settled[0].event.event_type, "team_result")

    def test_five_day_authoritative_flow(self) -> None:
        for agent_id in ("npc_doctor", "npc_mayor", "npc_witness"):
            self.adapter.world_api.world_state.set_private_inventory(agent_id, 20, 20)

        for day in range(1, 6):
            interaction_id = f"day_{day}_gather"
            self.adapter.execute_step(
                "npc_doctor",
                PlanStep(
                    action="form_team",
                    target_id="npc_mayor",
                    parameters={
                        "team_id": interaction_id,
                        "team_size": 2,
                        "members": ["npc_mayor"],
                    },
                ),
            )
            for agent_id, target_id in (("npc_doctor", "npc_mayor"), ("npc_mayor", "npc_doctor")):
                result = self.adapter.execute_step(
                    agent_id,
                    PlanStep(
                        action="choose_cooperate",
                        target_id=target_id,
                        parameters={
                            "interaction_id": interaction_id,
                            "team": ["npc_doctor", "npc_mayor"],
                            "team_size": 2,
                        },
                    ),
                )
                self.assertTrue(result.success, result.reason)
            settled = self.adapter.settle_gather(interaction_id, 2)
            self.assertEqual(len(settled), 2)
            duty = self.adapter.execute_step(
                "npc_doctor",
                PlanStep(
                    action="assign_duty",
                    target_id="npc_witness",
                    parameters={
                        "duty": "night_watch",
                        "duty_targets": ["npc_doctor", "npc_mayor", "npc_witness"],
                    },
                ),
            )
            self.assertTrue(duty.success, duty.reason)
            self.adapter.world_api.settle_daily_survival()

        self.assertEqual(self.adapter.world_api.day, 6)
        self.assertEqual(self.adapter.world_api.world_state.global_step > 0, True)


if __name__ == "__main__":
    unittest.main()
