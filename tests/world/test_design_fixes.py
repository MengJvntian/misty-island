"""GAME_INTRO 设计一致性回归测试（修复后新增）。"""
import unittest
from pathlib import Path
from game.world.unified_api import WorldAPI
from game.world.game_config import (
    INIT_FOOD_MIN, INIT_FOOD_MAX, INIT_WATER_MIN, INIT_WATER_MAX,
    ESCAPE_SLOTS, MAX_EXILE_PER_DAY,
)

WORLD_ROOT = Path(__file__).resolve().parents[2] / "game" / "world"
ALL_NPCS = ["npc_doctor","npc_mayor","npc_witness","npc_04","npc_05","npc_06","npc_07","npc_08"]
ALL_AGENTS = ALL_NPCS + ["player"]


class TestRandomInitialInventory(unittest.TestCase):
    def test_within_range(self):
        api = WorldAPI(npc_data_path=str(WORLD_ROOT / "npc_data.json"), seed=7)
        api.init_game(ALL_AGENTS)
        for aid in ALL_AGENTS:
            inv = api.get_private_inventory(aid)
            self.assertTrue(INIT_FOOD_MIN <= inv["food"] <= INIT_FOOD_MAX,
                            f"{aid} food {inv['food']} out of range")
            self.assertTrue(INIT_WATER_MIN <= inv["water"] <= INIT_WATER_MAX)


class TestExileMultiple(unittest.TestCase):
    def _fresh(self):
        api = WorldAPI(npc_data_path=str(WORLD_ROOT / "npc_data.json"), seed=42)
        api.init_game(ALL_AGENTS)
        for a in ALL_AGENTS:
            api.world_state.set_private_inventory(a, 4, 4)
        return api

    def test_below_majority_not_exiled(self):
        api = self._fresh()
        # 只有 2 张针对 npc_08 的票，未过半（9 人存活，需 > 4.5）
        api.do_vote_exile("npc_doctor", "npc_08")
        api.do_vote_exile("npc_mayor", "npc_08")
        exiled = api.settle_exile_votes()
        self.assertEqual(exiled, [])

    def test_two_targets_can_be_exiled_same_day(self):
        api = self._fresh()
        # 8 人投 npc_08 —— 过半，5 人投 npc_07 —— 过半
        for v in ["npc_doctor","npc_mayor","npc_witness","npc_04","npc_05","npc_06","npc_07","player"]:
            api.do_vote_exile(v, "npc_08")
        for v in ["npc_doctor","npc_mayor","npc_witness","npc_04","npc_05"]:
            api.do_vote_exile(v, "npc_07")
        exiled = api.settle_exile_votes()
        self.assertIn("npc_08", exiled)
        self.assertIn("npc_07", exiled)
        self.assertLessEqual(len(exiled), MAX_EXILE_PER_DAY)


class TestEscapeVoteCap(unittest.TestCase):
    def test_voter_capped_at_escape_slots(self):
        api = WorldAPI(npc_data_path=str(WORLD_ROOT / "npc_data.json"), seed=1)
        api.init_game(ALL_AGENTS)
        for a in ALL_AGENTS:
            api.world_state.set_private_inventory(a, 4, 4)
        while api.day < 5:
            api.advance_day()
        self.assertTrue(api.do_vote_escape("player", "npc_04").success)
        self.assertTrue(api.do_vote_escape("player", "npc_05").success)
        # 已用完 2 张不同票，第 3 张不同目标必须失败
        r = api.do_vote_escape("player", "npc_06")
        self.assertFalse(r.success)
        self.assertIn("already used", r.reason.lower())


if __name__ == "__main__":
    unittest.main()
