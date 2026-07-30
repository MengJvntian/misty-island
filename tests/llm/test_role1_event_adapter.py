from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from game.llm import normalize_role1_event


class Role1EventAdapterTests(unittest.TestCase):
    def test_v2_canonical_vote_action_is_not_changed_to_vote_result(self):
        event = normalize_role1_event({
            "event_id": "vote_exile-3-abc123",
            "event_type": "vote_exile",
            "actor_id": "npc_doctor",
            "target_id": "npc_witness",
            "location_id": "campfire",
            "timestamp": 3,
            "intensity": 0.6,
            "payload": {
                "affected_agent_ids": ["npc_doctor", "npc_witness"],
            },
        })

        self.assertEqual(event["event_id"], "vote_exile-3-abc123")
        self.assertEqual(event["event_type"], "vote_exile")
        self.assertEqual(event["target_id"], "npc_witness")
        self.assertEqual(event["location_id"], "campfire")
        self.assertEqual(
            event["payload"]["affected_agent_ids"],
            ["npc_doctor", "npc_witness"],
        )

    def test_role1_trade_betray_becomes_canonical_breach(self):
        event = normalize_role1_event({
            "type": "trade_betray",
            "source": "npc_doctor",
            "targets": ["npc_witness"],
            "data": {"food": 1, "location_id": "hobbs-cafe"},
            "description": "交易背刺",
        }, timestamp=120)

        self.assertEqual(event["event_type"], "breach")
        self.assertEqual(event["actor_id"], "npc_doctor")
        self.assertEqual(event["target_id"], "npc_witness")
        self.assertEqual(event["payload"]["result"], "betrayed")
        self.assertEqual(event["payload"]["affected_agent_ids"], ["npc_doctor", "npc_witness"])

    def test_player_overhear_uses_iso_timestamp_and_only_writes_listener(self):
        event = normalize_role1_event({
            "type": "overhear",
            "source": "player",
            "targets": ["npc_witness"],
            "timestamp": "2026-07-17T12:00:00+00:00",
            "data": {"listener_id": "npc_witness", "secret": "救援船只有两个席位"},
        })

        self.assertEqual(event["event_type"], "overheard")
        self.assertGreater(event["timestamp"], 0)
        self.assertEqual(event["payload"]["affected_agent_ids"], ["npc_witness"])


if __name__ == "__main__":
    unittest.main()
