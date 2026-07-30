from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from game.agents import (  # noqa: E402
    AgentSystem,
    GameEvent,
    LLMPlannerAdapter,
    WorldContext,
)


class LLMValidatorExecutionFlowTests(unittest.TestCase):
    @staticmethod
    def world(day: int = 1) -> WorldContext:
        return WorldContext(
            agent_id="npc_doctor",
            location_id="residential",
            nearby_entities=["npc_mayor", "player"],
            available_actions=["wait", "talk"],
            reachable_locations=[],
            interactable_targets=[],
            world_facts={"day": day},
        )

    def test_structured_llm_plan_is_validated_recorded_and_recoverable(self) -> None:
        def llm(request):
            return {
                "agent_id": request["agent_id"],
                "goal_id": request["active_goal"]["goal_id"],
                "steps": [{
                    "action": "wait",
                    "target_id": None,
                    "purpose": "observe before acting",
                    "parameters": {},
                }],
                "planner_type": "llm",
            }

        system = AgentSystem(planner=LLMPlannerAdapter(llm))
        system.load_agents(ROOT / "data" / "agents")
        world = self.world()

        decision = system.decide(
            "npc_doctor",
            world,
            request_id="npc-turn-1",
            plan_ttl_steps=1,
        )
        self.assertTrue(decision.validation.is_valid)
        self.assertEqual(decision.plan.planner_type, "llm")
        self.assertIsNotNone(decision.plan_id)

        authorization = system.validate_plan_step_for_execution(
            "npc_doctor", world, decision.plan_id, 0
        )
        self.assertTrue(authorization.is_valid, authorization.errors)

        recorded = system.record_action_result(
            agent_id="npc_doctor",
            plan_id=decision.plan_id,
            step_index=0,
            success=True,
            reason="Role1 accepted wait",
            request_id="role4-execute-1",
            event_id="role1-event-1",
        )
        self.assertEqual(recorded["action"], "wait")

        feedback_event = GameEvent(
            event_id="role1-event-1",
            event_type="action_wait_succeeded",
            actor_id="npc_doctor",
            target_id="npc_doctor",
            location_id="residential",
            payload={"success": True},
        )
        system.handle_event(feedback_event, ["npc_doctor"])
        self.assertEqual(len(system.get_action_history("npc_doctor")), 2)

        restored = AgentSystem(planner=LLMPlannerAdapter(llm))
        restored.import_snapshot(system.export_snapshot())
        duplicate_decision = restored.decide(
            "npc_doctor",
            world,
            request_id="npc-turn-1",
            plan_ttl_steps=1,
        )
        self.assertEqual(duplicate_decision.plan_id, decision.plan_id)
        stale = restored.validate_current_plan(
            "npc_doctor", world, decision.plan_id
        )
        self.assertFalse(stale.is_valid)
        self.assertIn(
            "current plan has already been fully executed",
            stale.errors,
        )


if __name__ == "__main__":
    unittest.main()
