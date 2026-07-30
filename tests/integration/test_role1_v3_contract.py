from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]

from game.world.unified_api import WorldAPI


class Role1V3ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.api = WorldAPI(str(ROOT / "game" / "world" / "npc_data.json"), seed=7)
        self.api.init_game(["npc_doctor", "npc_mayor", "npc_witness"])

    def test_v3_trade_signature_records_trade_id(self) -> None:
        result = self.api.do_accept_trade(
            "npc_doctor", "npc_mayor", "trade_1", {"food": 1}, {"water": 1}
        )
        self.assertTrue(result.success, result.reason)
        self.assertEqual(result.event["payload"]["trade_id"], "trade_1")

    def test_v3_gather_is_choice_then_settlement(self) -> None:
        choice = self.api.do_choose_cooperate(
            "npc_doctor", "npc_mayor", "interaction_1",
            ["npc_doctor", "npc_mayor"], 2,
        )
        self.assertTrue(choice.success, choice.reason)
        settled = self.api.do_gather_settle("interaction_1", 2)
        self.assertEqual(len(settled), 1)
        self.assertEqual(settled[0].event["event_type"], "team_result")

    def test_seeded_random_source_is_reproducible(self) -> None:
        first = WorldAPI(seed=42)
        second = WorldAPI(seed=42)
        self.assertEqual(first._rng.random(), second._rng.random())


if __name__ == "__main__":
    unittest.main()
