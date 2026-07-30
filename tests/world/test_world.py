"""Role1 test suite v3.0"""
import unittest
from pathlib import Path

WORLD_ROOT = Path(__file__).resolve().parents[2] / "game" / "world"
from game.world.unified_api import WorldAPI

ALL_NPCS = ["npc_doctor","npc_mayor","npc_witness","npc_04","npc_05","npc_06","npc_07","npc_08"]
ALL_AGENTS = ALL_NPCS + ["player"]

def _fresh(seed=42):
    api = WorldAPI(npc_data_path=str(WORLD_ROOT / "npc_data.json"), seed=seed)
    api.init_game(ALL_AGENTS)
    for a in ALL_AGENTS:
        api.world_state.set_private_inventory(a, 4, 4)
    return api

class TestTrade(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_full_trade_flow(self):
        r = self.api.do_propose_trade("npc_doctor","npc_mayor",offer={"food":1},request={"water":1})
        self.assertTrue(r.success)
        self.assertEqual(r.event["event_type"],"propose_trade")
        r = self.api.do_accept_trade("npc_doctor","npc_mayor","t001",give={"food":1},receive={"water":1})
        self.assertTrue(r.success, r.reason)
        self.assertEqual(self.api.get_private_inventory("npc_doctor")["food"],3)
        r = self.api.do_reject_trade("npc_doctor","npc_witness","t002","no")
        self.assertTrue(r.success)
    def test_trade_dead(self):
        self.api.world_state.kill_agent("npc_doctor","starvation")
        self.assertFalse(self.api.do_propose_trade("npc_doctor","npc_mayor",offer={"food":1},request={"water":1}).success)
    def test_trade_insufficient(self):
        self.api.world_state.set_private_inventory("npc_doctor",0,4)
        r = self.api.do_accept_trade("npc_doctor","npc_mayor","t001",give={"food":5},receive={"water":1})
        self.assertFalse(r.success)
    def test_trade_fresh_water(self):
        r = self.api.do_accept_trade("npc_doctor","npc_mayor","t001",give={"food":1},receive={"fresh-water":1})
        self.assertTrue(r.success)
        self.assertEqual(self.api.get_private_inventory("npc_doctor")["water"],5)
    def test_trade_zero(self):
        before = dict(self.api.get_private_inventory("npc_doctor"))
        r = self.api.do_accept_trade("npc_doctor","npc_mayor","t001",give={"food":0,"water":0},receive={"food":0,"water":0})
        self.assertTrue(r.success)
        self.assertEqual(self.api.get_private_inventory("npc_doctor"),before)

class TestPromise(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_promise_register(self):
        r = self.api.do_promise("npc_doctor","npc_mayor","pm001","give food",resource={"food":2},deadline=2,conditions="if you cover")
        self.assertTrue(r.success)
        self.assertEqual(self.api.world_state.get_pending_promises("npc_doctor")[0]["content"],"give food")
    def test_breach(self):
        r = self.api.do_promise("npc_doctor","npc_mayor","pm001","water")
        int_pid = r.event["payload"].get("internal_promise_id",0)
        r2 = self.api.do_breach("npc_doctor",int_pid)
        self.assertTrue(r2.success)
        self.assertEqual(r2.details["victim"],"npc_mayor")
    def test_fulfill(self):
        r = self.api.do_promise("npc_doctor","npc_mayor","pm001","help")
        int_pid = r.event["payload"].get("internal_promise_id",0)
        self.api.do_fulfill_promise("npc_doctor",int_pid)
        self.assertTrue(self.api.world_state.promise_registry[int_pid]["fulfilled"])
    def test_dead_promise(self):
        self.api.world_state.kill_agent("npc_doctor","starvation")
        self.assertFalse(self.api.do_promise("npc_doctor","npc_mayor","pm001","give").success)

class TestGather(unittest.TestCase):
    def setUp(self):
        self.api = _fresh(seed=42)
    def test_all_cooperate(self):
        r = self.api.do_gather_settle_direct([("npc_04","cooperate"),("npc_05","cooperate")],team_size=2)
        for x in r:
            self.assertTrue(x.success)
            self.assertEqual(x.details["status"],"cooperate")
            # 新规：每人 2 点，独立随机 food/water
            self.assertEqual(x.details["food"] + x.details["water"], 2)
    def test_single_betray(self):
        r = self.api.do_gather_settle_direct([("npc_04","betray"),("npc_05","cooperate")],team_size=2)
        betrayer = [x for x in r if x.action=="choose_betray"][0]
        cheated = [x for x in r if x.action=="choose_cooperate"][0]
        # 新规：背叛者独吞 4 点，合作者 0
        self.assertEqual(betrayer.details["food"] + betrayer.details["water"], 4)
        self.assertEqual(cheated.details["food"], 0)
        self.assertEqual(cheated.details["water"], 0)
        self.assertEqual(cheated.details["status"], "cheated")
    def test_all_betray(self):
        r = self.api.do_gather_settle_direct([("npc_04","betray"),("npc_05","betray")],team_size=2)
        for x in r:
            self.assertEqual(x.details["status"],"all_betray")
            # 新规：双背叛各 1 点
            self.assertEqual(x.details["food"] + x.details["water"], 1)
    def test_dead_gather(self):
        self.api.world_state.kill_agent("npc_04","starvation")
        r = self.api.do_gather_settle_direct([("npc_04","cooperate"),("npc_05","cooperate")],team_size=2)
        self.assertFalse(r[0].success)
    def test_deterministic(self):
        api2 = _fresh(seed=42)
        r1 = self.api.do_gather_settle_direct([("npc_04","betray"),("npc_05","cooperate")],team_size=2)
        r2 = api2.do_gather_settle_direct([("npc_04","betray"),("npc_05","cooperate")],team_size=2)
        self.assertEqual([x.details["status"] for x in r1],[x.details["status"] for x in r2])
    def test_interaction_flow(self):
        self.api.do_form_team("npc_04","npc_05","team01",team_size=2,members=["npc_05"])
        self.api.do_choose_cooperate("npc_04","npc_05","gather01",team=["npc_04","npc_05"],team_size=2)
        self.api.do_choose_betray("npc_05","npc_04","gather01",team=["npc_04","npc_05"],team_size=2)
        r = self.api.do_gather_settle("gather01",team_size=2)
        self.assertEqual(len(r),2)
    def test_3p_all_cooperate(self):
        r = self.api.do_gather_settle_direct(
            [("npc_04","cooperate"),("npc_05","cooperate"),("npc_06","cooperate")],team_size=3)
        for x in r:
            self.assertEqual(x.details["status"], "cooperate")
            self.assertEqual(x.details["food"] + x.details["water"], 2)
    def test_3p_alliance_betray(self):
        # 先给受害者一些库存，才能被掠夺
        self.api.world_state.set_private_inventory("npc_06", 3, 3)
        r = self.api.do_gather_settle_direct(
            [("npc_04","betray"),("npc_05","betray"),("npc_06","cooperate")],team_size=3)
        allies = [x for x in r if x.details["status"] == "alliance_betray"]
        victim = [x for x in r if x.details["status"] == "victim_of_alliance"][0]
        self.assertEqual(len(allies), 2)
        for a in allies:
            self.assertEqual(a.details["food"] + a.details["water"], 2)
        # 受害者本轮无正收益，且私库合计损失 2
        self.assertEqual(victim.details["stolen_food"] + victim.details["stolen_water"], 2)
    def test_3p_lone_betray_failed(self):
        r = self.api.do_gather_settle_direct(
            [("npc_04","betray"),("npc_05","cooperate"),("npc_06","cooperate")],team_size=3)
        betrayer = [x for x in r if x.details["status"] == "lone_betray_failed"][0]
        cooperators = [x for x in r if x.details["status"] == "cooperate"]
        self.assertEqual(betrayer.details["food"], 0)
        self.assertEqual(betrayer.details["water"], 0)
        # 无辜的合作者仍拿满 2 点
        for c in cooperators:
            self.assertEqual(c.details["food"] + c.details["water"], 2)
    def test_gather_blocked_at_night(self):
        self.api.set_time_of_day("night")
        r = self.api.do_gather_settle_direct(
            [("npc_04","cooperate"),("npc_05","cooperate")], team_size=2)
        self.assertFalse(r[0].success)

class TestEscapeVote(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
        # 把 day 推到最后一天
        while self.api.day < 5:
            self.api.advance_day()
    def test_only_on_final_day(self):
        api = _fresh()
        r = api.do_vote_escape("player", "npc_04")
        self.assertFalse(r.success)
    def test_settle_selects_top_two(self):
        self.api.do_vote_escape("player", "npc_04")
        self.api.do_vote_escape("npc_04", "npc_05")
        self.api.do_vote_escape("npc_05", "npc_04")
        result = self.api.settle_escape()
        # npc_04 拿 2 票，npc_05 拿 1 票，其余 0 — 上船 2 人：npc_04 必在
        self.assertIn("npc_04", result["escaped"])
        self.assertEqual(len(result["escaped"]), 2)
    def test_no_duplicate_vote(self):
        self.assertTrue(self.api.do_vote_escape("player", "npc_04").success)
        self.assertFalse(self.api.do_vote_escape("player", "npc_04").success)

class TestDuty(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_assign(self):
        r = self.api.do_assign_duty("player","npc_doctor","night_watch",duty_targets=["npc_doctor","npc_mayor","npc_witness"])
        self.assertTrue(r.success)
        self.assertEqual(len(self.api.shift_agents),3)
    def test_wrong_count(self):
        self.assertFalse(self.api.do_assign_duty("player","npc_doctor","watch",duty_targets=["npc_doctor"]).success)
    def test_dead(self):
        self.api.world_state.kill_agent("npc_doctor","test")
        self.assertFalse(self.api.do_assign_duty("player","npc_doctor","watch",duty_targets=["npc_doctor","npc_mayor","npc_witness"]).success)
    def test_double_consumption(self):
        for a in ["npc_doctor","npc_mayor","npc_witness","npc_04"]:
            self.api.world_state.set_private_inventory(a,3,3)
        self.api.do_assign_duty("player","npc_doctor","watch",duty_targets=["npc_doctor","npc_mayor","npc_witness"])
        self.api.settle_daily_survival()
        for a in ["npc_doctor","npc_mayor","npc_witness"]:
            inv = self.api.get_private_inventory(a)
            self.assertEqual(inv["food"],1,f"{a}:{inv}")
        self.assertEqual(self.api.get_private_inventory("npc_04")["food"],2)
    def test_reset(self):
        self.api.do_assign_duty("player","npc_doctor","watch",duty_targets=["npc_doctor","npc_mayor","npc_witness"])
        self.api.settle_daily_survival()
        self.assertEqual(len(self.api.shift_agents),0)

class TestVote(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_single(self):
        r = self.api.do_vote_exile("npc_doctor","npc_mayor",round_id="r1",reason="suspicious")
        self.assertTrue(r.success)
        self.assertEqual(r.event["event_type"],"vote_result")
    def test_dead_target(self):
        self.api.world_state.kill_agent("npc_mayor","starvation")
        self.assertFalse(self.api.do_vote_exile("npc_doctor","npc_mayor").success)
    def test_dead_voter(self):
        self.api.world_state.kill_agent("npc_doctor","starvation")
        self.assertFalse(self.api.do_vote_exile("npc_doctor","npc_mayor").success)
    def test_majority(self):
        for v in ["npc_doctor","npc_mayor","npc_witness","npc_04","npc_05"]:
            self.api.do_vote_exile(v,"npc_08")
        exiled = self.api.settle_exile_votes()
        self.assertIn("npc_08",exiled)

class TestSurvival(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_starvation(self):
        self.api.world_state.set_private_inventory("npc_doctor",0,4)
        d = self.api.settle_daily_survival()
        self.assertIn("npc_doctor",[x["agent_id"] for x in d["deaths"]])
    def test_dehydration(self):
        self.api.world_state.set_private_inventory("npc_doctor",4,0)
        d = self.api.settle_daily_survival()
        self.assertIn("npc_doctor",[x["agent_id"] for x in d["deaths"]])
    def test_barely(self):
        self.api.world_state.set_private_inventory("npc_doctor",1,1)
        d = self.api.settle_daily_survival()
        self.assertNotIn("npc_doctor",[x["agent_id"] for x in d["deaths"]])
    def test_day(self):
        day = self.api.day
        self.api.settle_daily_survival()
        self.assertEqual(self.api.day, day+1)

class TestPrivacy(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_frontend(self):
        for c in self.api.get_frontend_state()["characters"]:
            for key in ["inventory","food","water"]:
                self.assertNotIn(key, c)
    def test_world_context(self):
        ctx = self.api.build_world_context("npc_doctor")
        self.assertIn("own_inventory",ctx["world_facts"])
        for k in ctx["world_facts"]:
            self.assertNotIn("npc_mayor",k)

class TestDeadGuards(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
        self.api.world_state.kill_agent("npc_doctor","test")
    def test_move(self):
        self.assertFalse(self.api.do_move("npc_doctor","square").success)
    def test_talk(self):
        self.assertFalse(self.api.do_talk("npc_doctor","npc_mayor").success)
    def test_trade(self):
        self.assertFalse(self.api.do_propose_trade("npc_doctor","npc_mayor",offer={"food":1},request={"water":1}).success)
    def test_promise(self):
        self.assertFalse(self.api.do_promise("npc_doctor","npc_mayor","pm001","help").success)
    def test_form_team(self):
        self.assertFalse(self.api.do_form_team("npc_doctor","npc_mayor","team01",team_size=2,members=["npc_mayor"]).success)
    def test_gather(self):
        r = self.api.do_gather_settle_direct([("npc_doctor","cooperate"),("npc_mayor","cooperate")],team_size=2)
        self.assertFalse(r[0].success)
    def test_duty(self):
        self.assertFalse(self.api.do_assign_duty("npc_doctor","npc_mayor","watch",duty_targets=["npc_mayor","npc_witness","npc_04"]).success)
    def test_vote(self):
        self.assertFalse(self.api.do_vote_exile("npc_doctor","npc_mayor").success)


class TestTalkValidation(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()

    def test_validate_talk_is_side_effect_free_and_requires_same_location(self):
        initial_step = self.api.world_state.global_step
        initial_events = list(self.api.world_state.game_events)
        self.api.set_position("npc_doctor", 0, 0, "fog")
        with self.assertRaises(ValueError):
            self.api.validate_talk("player", "npc_doctor")
        self.assertEqual(self.api.world_state.global_step, initial_step)
        self.assertEqual(self.api.world_state.game_events, initial_events)
        self.assertFalse(self.api.do_talk("player", "npc_doctor", "远距离交谈").success)

    def test_validate_talk_rejects_missing_and_dead_entities(self):
        with self.assertRaises(ValueError):
            self.api.validate_talk("player", "unknown_npc")
        self.api.world_state.kill_agent("npc_doctor", "test")
        with self.assertRaises(ValueError):
            self.api.validate_talk("player", "npc_doctor")

class TestListen(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_valid(self):
        r = self.api.do_listen_in("npc_doctor","npc_mayor","conv001",participants=["npc_mayor"],location_id="square")
        self.assertTrue(r.success)
        self.assertEqual(r.event["event_type"],"overheard")

class TestFrontend(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_keys(self):
        for k in ["world","survival_config","characters","recent_events","shift"]:
            self.assertIn(k, self.api.get_frontend_state())
    def test_dead_info(self):
        self.api.world_state.kill_agent("npc_doctor","starvation")
        dead = [c for c in self.api.get_frontend_state()["characters"] if c["id"]=="npc_doctor"]
        self.assertFalse(dead[0]["alive"])
        self.assertEqual(dead[0]["death_cause"],"starvation")

class TestMove(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_valid(self):
        r = self.api.do_move("npc_doctor","square")
        self.assertTrue(r.success)
        self.assertEqual(self.api.get_position("npc_doctor")["location_id"],"square")
    def test_invalid(self):
        self.assertFalse(self.api.do_move("npc_doctor","atlantis").success)
    def test_nearby(self):
        self.api.do_move("npc_doctor","campfire")
        self.api.do_move("npc_mayor","campfire")
        self.assertIn("npc_mayor",self.api.world_state.get_nearby_agents("npc_doctor"))

class TestFullDay(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_complete(self):
        self.api.do_talk("npc_doctor","npc_mayor","trade?")
        self.api.do_propose_trade("npc_doctor","npc_mayor",offer={"food":1},request={"water":1})
        self.api.do_accept_trade("npc_doctor","npc_mayor","t01",give={"food":1},receive={"water":1})
        self.api.do_form_team("npc_04","npc_05","team01",team_size=2,members=["npc_05"])
        self.api.do_gather_settle_direct([("npc_04","cooperate"),("npc_05","cooperate")],team_size=2)
        self.api.do_promise("npc_witness","npc_06","pm001","cover duty",resource={"food":1},deadline=2)
        self.api.do_assign_duty("player","npc_doctor","watch",duty_targets=["npc_doctor","npc_mayor","npc_witness"])
        for v in ["npc_doctor","npc_mayor","npc_witness","npc_04","npc_05"]:
            self.api.do_vote_exile(v,"npc_08",round_id="r1")
        self.api.settle_exile_votes()
        self.api.do_listen_in("player","npc_mayor","conv001",location_id="square")
        self.api.settle_daily_survival()
        for c in self.api.get_frontend_state()["characters"]:
            self.assertNotIn("inventory",c)
        self.assertGreater(len(self.api.world_state.game_events),0)

class TestEdge(unittest.TestCase):
    def setUp(self):
        self.api = _fresh()
    def test_zero_trade(self):
        self.api.world_state.set_private_inventory("npc_doctor",0,0)
        self.assertTrue(self.api.do_accept_trade("npc_doctor","npc_mayor","t01",give={"food":0,"water":0},receive={"food":0,"water":0}).success)
    def test_double_kill(self):
        self.api.world_state.kill_agent("npc_doctor","starvation")
        self.api.world_state.kill_agent("npc_doctor","dehydration")
        self.assertFalse(self.api.is_alive("npc_doctor"))
    def test_event_fields(self):
        ev = self.api.do_talk("npc_doctor","npc_mayor","hello").event
        for k in ["event_id","event_type","actor_id","location_id","intensity","timestamp","day","payload"]:
            self.assertIn(k, ev)
        self.assertIn("affected_agent_ids",ev["payload"])

if __name__ == "__main__":
    unittest.main(verbosity=2)
