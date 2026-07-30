from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents import AgentSystem
from game.agents.loaders import (
    load_event,
    load_world_contexts,
)


class AgentSystemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = AgentSystem()
        self.agent_ids = self.system.load_agents(
            PROJECT_ROOT / "data" / "agents"
        )
        self.worlds = load_world_contexts(
            PROJECT_ROOT / "data" / "world_contexts"
        )

    def test_loads_three_agents(self) -> None:
        self.assertEqual(len(self.agent_ids), 3)
        self.assertEqual(
            self.system.list_agents(),
            ["npc_doctor", "npc_mayor", "npc_witness"],
        )

    def test_event_is_routed_to_target_agent(self) -> None:
        event = load_event(
            PROJECT_ROOT / "data" / "mock_event.json"
        )
        before = self.system.get_state("npc_doctor")
        affected = self.system.handle_event(event)
        after = self.system.get_state("npc_doctor")

        self.assertEqual(affected, ["npc_doctor"])
        self.assertGreater(
            after.emotions["fear"],
            before.emotions["fear"],
        )
        self.assertEqual(
            self.system.get_state("npc_mayor").emotions["fear"],
            0.20,
        )

    def test_decide_all_returns_valid_plans(self) -> None:
        decisions = self.system.decide_all(self.worlds)

        self.assertEqual(set(decisions), set(self.agent_ids))
        self.assertTrue(
            all(
                result.validation.is_valid
                for result in decisions.values()
            )
        )
        self.assertEqual(decisions["npc_mayor"].plan.steps[0].action, "wait")
        self.assertEqual(decisions["npc_witness"].plan.steps[0].action, "wait")

    def test_snapshot_contains_current_plan(self) -> None:
        self.system.decide(
            "npc_doctor",
            self.worlds["npc_doctor"],
        )
        snapshot = self.system.snapshot("npc_doctor")

        self.assertIsNotNone(snapshot["current_plan"])
        self.assertEqual(
            snapshot["agent_id"],
            "npc_doctor",
        )


if __name__ == "__main__":
    unittest.main()
