import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from game.llm import MemoryStore, Role3Planner


class FakeClient:
    def generate(self, system_prompt: str, user_prompt: str, *, json_mode: bool | None = None, temperature: float | None = None) -> str:
        return "{}"


def private_event(sequence: int = 7) -> dict:
    return {
        "event_id": f"event-{sequence}",
        "event_sequence": sequence,
        "type": "overheard",
        "description": "The listener heard a private supply plan.",
        "payload": {
            "listener_id": "npc_witness",
            "speaker_ids": ["npc_doctor", "npc_mayor"],
            "private_text": "private supply plan",
        },
    }


class Role3SnapshotTests(unittest.TestCase):
    def make_planner(self) -> Role3Planner:
        return Role3Planner(MemoryStore(), FakeClient())

    def test_snapshot_round_trip_restores_memories_cursor_and_ids(self):
        source = self.make_planner()
        recipients = source.record_event(
            private_event(),
            ["npc_doctor", "npc_mayor", "npc_witness"],
        )
        self.assertEqual(recipients, ["npc_witness"])

        snapshot = source.export_snapshot()
        restored = self.make_planner()
        restored.restore_snapshot(snapshot)

        records = restored.memory.list_for_agent("npc_witness")
        self.assertEqual(len(records), 1)
        self.assertIn("overheard", records[0].tags)
        self.assertEqual(restored.event_cursor, 7)
        self.assertEqual(restored.export_snapshot(), snapshot)

    def test_replayed_event_is_not_written_twice_after_restore(self):
        source = self.make_planner()
        source.record_event(private_event(), ["npc_witness"])

        restored = self.make_planner()
        restored.restore_snapshot(source.export_snapshot())
        recipients = restored.record_event(private_event(), ["npc_witness"])

        self.assertEqual(recipients, [])
        self.assertEqual(len(restored.memory.list_for_agent("npc_witness")), 1)

    def test_private_event_remains_isolated_after_restore(self):
        planner = self.make_planner()
        planner.record_event(
            private_event(),
            ["npc_doctor", "npc_mayor", "npc_witness", "npc_other"],
        )
        restored = self.make_planner()
        restored.restore_snapshot(planner.export_snapshot())

        self.assertEqual(len(restored.memory.list_for_agent("npc_witness")), 1)
        for agent_id in ("npc_doctor", "npc_mayor", "npc_other"):
            self.assertEqual(restored.memory.list_for_agent(agent_id), [])

    def test_invalid_snapshot_does_not_replace_live_state(self):
        planner = self.make_planner()
        planner.memory.add("npc_doctor", "Keep this memory.", timestamp=1)
        before = planner.export_snapshot()
        damaged = json.loads(json.dumps(before))
        damaged["memory"]["records_by_agent"]["npc_doctor"][0]["importance"] = 99

        with self.assertRaises(ValueError):
            planner.restore_snapshot(damaged)

        self.assertEqual(planner.export_snapshot(), before)

    def test_file_save_is_loadable_and_keeps_previous_backup(self):
        planner = self.make_planner()
        planner.memory.add("npc_doctor", "First memory.", timestamp=1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "role3.snapshot.json"
            planner.save_snapshot(path)
            first_payload = path.read_text(encoding="utf-8")

            planner.memory.add("npc_doctor", "Second memory.", timestamp=2)
            planner.save_snapshot(path)
            backup = path.with_name(path.name + ".bak")
            self.assertTrue(backup.exists())
            self.assertEqual(backup.read_text(encoding="utf-8"), first_payload)

            restored = self.make_planner()
            restored.load_snapshot(path)
            self.assertEqual(
                len(restored.memory.list_for_agent("npc_doctor")),
                2,
            )


if __name__ == "__main__":
    unittest.main()
