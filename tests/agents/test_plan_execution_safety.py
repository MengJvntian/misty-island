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
    Plan,
    PlanStep,
    WorldContext,
)


class CountingPlanner:
    def __init__(self, raises: bool = False) -> None:
        self.calls = 0
        self.raises = raises

    def generate_plan(self, agent_id, active_goal, state, world):
        self.calls += 1
        if self.raises:
            raise TimeoutError("planner timeout")
        return Plan(
            agent_id=agent_id,
            goal_id=active_goal.goal_id,
            steps=[PlanStep(action="wait")],
            planner_type="counting",
        )


class PlanExecutionSafetyTests(unittest.TestCase):
    @staticmethod
    def world(day: int = 1, **facts) -> WorldContext:
        return WorldContext(
            agent_id="npc_doctor",
            location_id="residential",
            nearby_entities=["npc_mayor", "player"],
            available_actions=["wait", "talk", "propose_trade"],
            reachable_locations=[],
            interactable_targets=[],
            world_facts={"day": day, **facts},
        )

    def make_system(self, planner=None) -> AgentSystem:
        system = AgentSystem(planner=planner)
        system.load_agents(ROOT / "data" / "agents")
        return system

    def test_duplicate_event_is_applied_once_and_conflict_is_rejected(self) -> None:
        system = self.make_system()
        event = GameEvent(
            event_id="event-1",
            event_type="player_threatened_npc",
            actor_id="player",
            target_id="npc_doctor",
            location_id="residential",
            intensity=1.0,
        )
        first_targets = system.handle_event(event)
        fear = system.get_state("npc_doctor").emotions["fear"]
        second_targets = system.handle_event(event)
        self.assertEqual(first_targets, second_targets)
        self.assertEqual(system.get_state("npc_doctor").emotions["fear"], fear)

        conflicting = GameEvent(
            event_id="event-1",
            event_type="player_helped_npc",
            actor_id="player",
            target_id="npc_doctor",
            location_id="residential",
        )
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate event_id"):
            system.handle_event(conflicting)

    def test_duplicate_decision_request_reuses_plan_without_replanning(self) -> None:
        planner = CountingPlanner()
        system = self.make_system(planner)
        world = self.world()
        first = system.decide("npc_doctor", world, request_id="turn-1")
        second = system.decide("npc_doctor", world, request_id="turn-1")
        self.assertEqual(planner.calls, 1)
        self.assertEqual(first.plan_id, second.plan_id)
        self.assertEqual(first.plan.to_dict(), second.plan.to_dict())

        changed = self.world(day=2)
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate request_id"):
            system.decide("npc_doctor", changed, request_id="turn-1")

    def test_planner_exception_degrades_to_valid_fallback(self) -> None:
        planner = CountingPlanner(raises=True)
        system = self.make_system(planner)
        decision = system.decide("npc_doctor", self.world())
        self.assertTrue(decision.validation.is_valid)
        self.assertTrue(decision.used_fallback)
        self.assertEqual(decision.plan.planner_type, "fallback")
        self.assertIn("TimeoutError", decision.planner_error)

    def test_invalid_llm_action_is_stopped_before_execution(self) -> None:
        def invalid_llm(request):
            return {
                "agent_id": request["agent_id"],
                "goal_id": request["active_goal"]["goal_id"],
                "steps": [{
                    "action": "propose_trade",
                    "target_id": "not_nearby",
                    "purpose": "invalid target and missing parameters",
                    "parameters": {},
                }],
            }

        system = self.make_system(LLMPlannerAdapter(invalid_llm))
        decision = system.decide("npc_doctor", self.world())
        self.assertTrue(decision.validation.is_valid)
        self.assertTrue(decision.used_fallback)
        self.assertEqual(decision.plan.steps[0].action, "wait")

    def test_expired_plan_is_rejected_and_replanned(self) -> None:
        planner = CountingPlanner()
        system = self.make_system(planner)
        decision = system.decide(
            "npc_doctor",
            self.world(day=1),
            plan_ttl_steps=0,
        )
        expired_world = self.world(day=2)
        validation = system.validate_current_plan(
            "npc_doctor",
            expired_world,
            plan_id=decision.plan_id,
        )
        self.assertFalse(validation.is_valid)
        self.assertIn("current plan is expired", validation.errors)

        result = system.recover_plan("npc_doctor", expired_world)
        self.assertTrue(result.replanned)
        self.assertTrue(result.final_validation.is_valid)
        self.assertNotEqual(
            system.get_plan_runtime("npc_doctor").plan_id,
            decision.plan_id,
        )

    def test_world_can_revoke_plan_id(self) -> None:
        system = self.make_system()
        decision = system.decide("npc_doctor", self.world())
        validation = system.validate_current_plan(
            "npc_doctor",
            self.world(valid_plan_ids=["another-plan"]),
            plan_id=decision.plan_id,
        )
        self.assertFalse(validation.is_valid)
        self.assertIn(
            "current plan is no longer authorized by the world",
            validation.errors,
        )

    def test_action_result_request_is_idempotent_and_step_cannot_repeat(self) -> None:
        system = self.make_system(CountingPlanner())
        world = self.world()
        decision = system.decide("npc_doctor", world)
        authorization = system.validate_plan_step_for_execution(
            "npc_doctor",
            world,
            decision.plan_id,
            0,
        )
        self.assertTrue(authorization.is_valid, authorization.errors)

        first = system.record_action_result(
            agent_id="npc_doctor",
            plan_id=decision.plan_id,
            step_index=0,
            success=True,
            request_id="execute-1",
        )
        second = system.record_action_result(
            agent_id="npc_doctor",
            plan_id=decision.plan_id,
            step_index=0,
            success=True,
            request_id="execute-1",
        )
        self.assertEqual(first, second)
        self.assertEqual(len(system.get_action_history("npc_doctor")), 1)

        with self.assertRaisesRegex(ValueError, "already been executed"):
            system.record_action_result(
                agent_id="npc_doctor",
                plan_id=decision.plan_id,
                step_index=0,
                success=True,
                request_id="execute-2",
            )
        final_validation = system.validate_current_plan(
            "npc_doctor", world, decision.plan_id
        )
        self.assertFalse(final_validation.is_valid)
        self.assertIn(
            "current plan has already been fully executed",
            final_validation.errors,
        )


if __name__ == "__main__":
    unittest.main()
