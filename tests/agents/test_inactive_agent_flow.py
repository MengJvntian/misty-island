from copy import deepcopy
from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents import AgentSystem, GoalStatus
from game.agents.loaders import load_world_contexts
from game.agents.models import GameEvent, Plan, PlanStep


class InactiveAgentFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = AgentSystem()
        self.system.load_agents(PROJECT_ROOT / "data" / "agents")
        self.worlds = load_world_contexts(
            PROJECT_ROOT / "data" / "world_contexts"
        )

    @staticmethod
    def _elimination_event(agent_id: str) -> GameEvent:
        return GameEvent(
            event_id=f"eliminate_{agent_id}",
            event_type="elimination",
            actor_id="role1",
            target_id=agent_id,
            location_id="residential",
            intensity=1.0,
            payload={"reason": "death"},
        )

    def test_elimination_clears_plan_and_pauses_goals(self) -> None:
        self.system.decide(
            "npc_doctor",
            self.worlds["npc_doctor"],
        )
        self.assertIsNotNone(
            self.system.get_current_plan("npc_doctor")
        )

        self.system.handle_event(
            self._elimination_event("npc_doctor")
        )

        self.assertFalse(self.system.is_agent_active("npc_doctor"))
        self.assertIsNone(
            self.system.get_current_plan("npc_doctor")
        )
        self.assertIsNone(self.system.get_active_goal("npc_doctor"))
        self.assertTrue(
            all(
                goal.status == GoalStatus.PAUSED
                for goal in self.system.get_goals("npc_doctor")
            )
        )
        snapshot = self.system.snapshot("npc_doctor")
        self.assertFalse(snapshot["is_active"])
        self.assertEqual(snapshot["inactive_reason"], "dead")

    def test_inactive_agent_cannot_decide_replan_or_process_feedback(self) -> None:
        self.system.handle_event(
            self._elimination_event("npc_doctor")
        )

        with self.assertRaisesRegex(ValueError, "Inactive agent"):
            self.system.decide(
                "npc_doctor",
                self.worlds["npc_doctor"],
            )
        with self.assertRaisesRegex(ValueError, "Inactive agent"):
            self.system.recover_plan(
                "npc_doctor",
                self.worlds["npc_doctor"],
            )
        with self.assertRaisesRegex(ValueError, "Inactive agent"):
            self.system.process_feedback(
                "npc_doctor",
                self.worlds["npc_doctor"],
            )

    def test_decide_all_skips_inactive_agents(self) -> None:
        self.system.handle_event(
            self._elimination_event("npc_doctor")
        )
        worlds_without_doctor = {
            agent_id: world
            for agent_id, world in self.worlds.items()
            if agent_id != "npc_doctor"
        }

        decisions = self.system.decide_all(worlds_without_doctor)

        self.assertEqual(
            set(decisions),
            {"npc_mayor", "npc_witness"},
        )
        self.assertEqual(
            self.system.list_active_agents(),
            ["npc_mayor", "npc_witness"],
        )

    def test_social_event_updates_state_without_creating_legacy_goal(self) -> None:
        initial = self.system.decide(
            "npc_doctor",
            self.worlds["npc_doctor"],
        )
        self.assertEqual(
            initial.active_goal.goal_id,
            "survive_day",
        )

        self.system.handle_event(GameEvent(
            event_id="promise_breach_001",
            event_type="promise_violated",
            actor_id="player",
            target_id="npc_doctor",
            location_id="residential",
            intensity=1.0,
        ))
        decision = self.system.decide(
            "npc_doctor",
            self.worlds["npc_doctor"],
        )

        self.assertEqual(
            decision.active_goal.goal_id,
            "survive_day",
        )
        self.assertEqual(
            decision.state.task_state,
            "promise_breached",
        )

    def test_location_event_then_world_change_triggers_replanning(self) -> None:
        initial = self.system.decide(
            "npc_doctor",
            self.worlds["npc_doctor"],
        )
        self.assertEqual(initial.plan.steps[0].action, "wait")
        self.system._current_plans["npc_doctor"] = Plan(
            agent_id="npc_doctor",
            goal_id="survive_day",
            steps=[PlanStep(
                action="move", target_id="fog",
                purpose="前往毒雾搜集区寻找资源", parameters={},
            )],
        )

        self.system.handle_event(GameEvent(
            event_id="move_001",
            event_type="location_changed",
            actor_id="role1",
            target_id="npc_doctor",
            location_id="square",
            intensity=1.0,
            payload={"new_location_id": "square"},
        ))
        changed_world = deepcopy(self.worlds["npc_doctor"])
        changed_world.location_id = "square"

        result = self.system.recover_plan(
            "npc_doctor",
            changed_world,
        )

        self.assertTrue(result.replanned)
        self.assertTrue(result.final_validation.is_valid)
        self.assertEqual(result.final_plan.steps[0].action, "wait")
        self.assertEqual(
            self.system.get_state("npc_doctor").location_id,
            "square",
        )


if __name__ == "__main__":
    unittest.main()
