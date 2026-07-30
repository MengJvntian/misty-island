from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
import sys
sys.path.insert(0, str(SRC))

from game.agents import AgentSystem, GameEvent, WorldContext  # noqa: E402


class RuntimePersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.system = AgentSystem()
        self.system.load_agents(ROOT / "data" / "agents")

    @staticmethod
    def wait_world(agent_id: str = "npc_doctor", day: int = 1) -> WorldContext:
        return WorldContext(
            agent_id=agent_id,
            location_id="residential",
            nearby_entities=["npc_mayor", "player"],
            available_actions=["wait", "talk"],
            reachable_locations=[],
            interactable_targets=[],
            world_facts={"day": day},
        )

    def test_snapshot_round_trip_restores_plan_history_and_inactive_state(self) -> None:
        world = self.wait_world()
        decision = self.system.decide(
            "npc_doctor",
            world,
            request_id="decision-1",
            plan_ttl_steps=2,
        )
        self.system.record_action_result(
            agent_id="npc_doctor",
            plan_id=decision.plan_id,
            step_index=0,
            success=True,
            reason="executed",
            request_id="action-1",
            event_id="world-event-1",
        )
        elimination = GameEvent(
            event_id="eliminate-mayor",
            event_type="elimination",
            actor_id="system",
            target_id="npc_mayor",
            location_id="square",
            payload={"reason": "exiled"},
        )
        self.system.handle_event(elimination)

        restored = AgentSystem()
        restored.import_snapshot(self.system.export_snapshot())

        self.assertEqual(restored.list_agents(), self.system.list_agents())
        self.assertEqual(
            restored.get_current_plan("npc_doctor").to_dict(),
            self.system.get_current_plan("npc_doctor").to_dict(),
        )
        self.assertEqual(
            restored.get_plan_runtime("npc_doctor").plan_id,
            decision.plan_id,
        )
        self.assertEqual(len(restored.get_action_history("npc_doctor")), 1)
        self.assertFalse(restored.is_agent_active("npc_mayor"))
        self.assertEqual(
            restored.state_manager.get_inactive_reason("npc_mayor"),
            "exiled",
        )
        self.assertTrue(all(
            goal.status.value in {"paused", "completed", "failed"}
            for goal in restored.get_goals("npc_mayor")
        ))

        duplicate = restored.decide(
            "npc_doctor",
            world,
            request_id="decision-1",
            plan_ttl_steps=2,
        )
        self.assertEqual(duplicate.plan_id, decision.plan_id)

    def test_duplicate_event_remains_idempotent_after_restart(self) -> None:
        event = GameEvent(
            event_id="threat-1",
            event_type="player_threatened_npc",
            actor_id="player",
            target_id="npc_doctor",
            location_id="residential",
            intensity=1.0,
        )
        self.system.handle_event(event)
        fear_after_first = self.system.get_state("npc_doctor").emotions["fear"]

        restored = AgentSystem()
        restored.import_snapshot(self.system.export_snapshot())
        restored.handle_event(event)
        self.assertEqual(
            restored.get_state("npc_doctor").emotions["fear"],
            fear_after_first,
        )
        self.assertEqual(len(restored.get_action_history("npc_doctor")), 1)

    def test_corrupt_primary_snapshot_uses_backup(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "role2.json"
            self.system.save_snapshot(path)
            expected = self.system.export_snapshot()

            event = GameEvent(
                event_id="threat-after-first-save",
                event_type="player_threatened_npc",
                actor_id="player",
                target_id="npc_doctor",
                location_id="residential",
                intensity=1.0,
            )
            self.system.handle_event(event)
            self.system.save_snapshot(path)
            path.write_text("{not valid json", encoding="utf-8")

            restored = AgentSystem()
            loaded_from = restored.load_snapshot(path)
            self.assertTrue(loaded_from.endswith(".bak"))
            self.assertEqual(
                restored.export_snapshot()["agents"],
                expected["agents"],
            )

    def test_invalid_snapshot_does_not_partially_replace_state(self) -> None:
        original = self.system.export_snapshot()
        damaged = deepcopy(original)
        damaged["agents"]["npc_doctor"]["state"]["agent_id"] = "wrong"

        with self.assertRaises(ValueError):
            self.system.import_snapshot(damaged)

        self.assertEqual(self.system.export_snapshot(), original)

    def test_snapshot_is_json_serializable(self) -> None:
        encoded = json.dumps(self.system.export_snapshot(), ensure_ascii=False)
        self.assertIn("role2-agent-system/1", encoded)


if __name__ == "__main__":
    unittest.main()
