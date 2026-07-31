from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from game.server import (
    AuthoritativeProgressError,
    ChatValidationError,
    GameService,
    PhaseError,
    RoundNotCompletedError,
    SafeFallbackClient,
    WrongRoundError,
    create_server,
)


class FakeClient:
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        del system_prompt, user_prompt, temperature
        if json_mode is False:
            return "我会记住这次交谈。"
        return ('{"agent_id":"npc_doctor","goal_id":"protect_patients",'
                '"steps":[{"action":"wait","target_id":null,'
                '"purpose":"safe","parameters":{}}]}')


class ExplodingClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        del system_prompt, user_prompt
        self.calls.append({"json_mode": json_mode, "temperature": temperature})
        raise RuntimeError("controlled model failure")


class UniqueReplyClient:
    REPLY = "唯一回复-BUG023-alpha：今晚先确保饮水，再谈信任。"

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        del system_prompt, user_prompt
        self.calls.append({"json_mode": json_mode, "temperature": temperature})
        if json_mode is False:
            return self.REPLY
        return ('{"agent_id":"npc_doctor","goal_id":"protect_patients",'
                '"steps":[{"action":"wait","target_id":null,'
                '"purpose":"safe","parameters":{}}]}')


class DialogueClient:
    MESSAGES = [
        {"speaker": "林霜", "content": "唯一对话-BUG023：先确认饮水，再谈结盟。"},
        {"speaker": "苏野", "content": "唯一对话-BUG023：我会记住你的提议。"},
    ]

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        del system_prompt, user_prompt
        self.calls.append({"json_mode": json_mode, "temperature": temperature})
        return json.dumps({"dialogue": self.MESSAGES}, ensure_ascii=False)


class PromptCaptureClient(FakeClient):
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "json_mode": json_mode,
            "temperature": temperature,
        })
        if json_mode is False:
            return "我记得这件事，我们接着之前说的安排谈。"
        if "one NPC's round-2 private teaming action" in system_prompt:
            data = json.loads(user_prompt)
            actor_id = data["actor"]["id"]
            partner = next(item["id"] for item in data["available_npcs"] if item["id"] != actor_id)
            return json.dumps({"action": "talk", "partners": [partner]})
        return json.dumps({
            "dialogue": [
                {"speaker": "林霜", "content": "我记得之前那条线索，先别声张。"},
                {"speaker": "苏野", "content": "那就看谁更值得信。"},
                {"speaker": "林霜", "content": "明天再决定同行。"},
            ],
            "team_intent": {"林霜": False, "苏野": False},
        }, ensure_ascii=False)


class Round2PartnerClient(FakeClient):
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        if json_mode is False:
            return super().generate(
                system_prompt,
                user_prompt,
                json_mode=json_mode,
                temperature=temperature,
            )
        if "one NPC's round-2 private teaming action" in system_prompt:
            data = json.loads(user_prompt)
            actor_id = data["actor"]["id"]
            partners = [
                item["id"] for item in data["available_npcs"]
                if item["id"] != actor_id
            ][:1]
            return json.dumps({
                "action": "talk",
                "partners": partners,
            })
        return json.dumps({
            "dialogue": [
                {"speaker": "placeholder", "content": "round2 negotiation"},
            ],
            "team_intent": {},
        })


class Round2DynamicChoiceClient(FakeClient):
    def __init__(self) -> None:
        self.actor_calls: list[dict[str, object]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        if json_mode is False:
            return super().generate(
                system_prompt,
                user_prompt,
                json_mode=json_mode,
                temperature=temperature,
            )
        if "one NPC's round-2 private teaming action" in system_prompt:
            data = json.loads(user_prompt)
            actor_id = data["actor"]["id"]
            relationships = data.get("relationships", {})
            self.actor_calls.append({
                "actor": actor_id,
                "relationships": relationships,
            })
            ranked = [
                npc_id for npc_id, _ in sorted(
                    relationships.items(),
                    key=lambda item: (
                        item[1].get("trust", 0) + item[1].get("affinity", 0) - item[1].get("suspicion", 0)
                    ) if isinstance(item[1], dict) else 0,
                    reverse=True,
                )
                if npc_id != actor_id
            ]
            fallback = [
                item["id"] for item in data["available_npcs"]
                if item["id"] != actor_id and item["id"] not in ranked
            ]
            partners = [*ranked, *fallback][:2]
            return json.dumps({
                "action": "talk",
                "partners": partners,
            })
        return json.dumps({
            "dialogue": [
                {"speaker": "placeholder", "content": "round2 dynamic negotiation"},
            ],
            "team_intent": {},
        })


class Round2RejectingClient(FakeClient):
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        if json_mode is False:
            return super().generate(
                system_prompt,
                user_prompt,
                json_mode=json_mode,
                temperature=temperature,
            )
        if "one NPC's round-2 private teaming action" in system_prompt:
            data = json.loads(user_prompt)
            partners = [item["id"] for item in data["available_npcs"]][:1]
            return json.dumps({"action": "talk", "partners": partners})
        return json.dumps({
            "dialogue": [
                {"speaker": "placeholder", "content": "not this time"},
            ],
            "team_intent": {
                "npc_doctor": False,
                "npc_mayor": False,
                "npc_witness": False,
                "npc_04": False,
                "npc_05": False,
                "npc_06": False,
                "npc_07": False,
                "npc_08": False,
            },
        })


class CountingReplyClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        del system_prompt, user_prompt
        self.calls.append({"json_mode": json_mode, "temperature": temperature})
        return "合法回复-BUG025"


class BlockingReplyClient(CountingReplyClient):
    def __init__(self) -> None:
        super().__init__()
        self.started = Event()
        self.release = Event()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        self.started.set()
        if not self.release.wait(timeout=3):
            raise RuntimeError("blocking test client timed out")
        return super().generate(
            system_prompt, user_prompt, json_mode=json_mode, temperature=temperature,
        )


class GameServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.service = GameService(FakeClient())

    def _progress(self) -> dict[str, object]:
        return {
            "asked_presets": {
                "npc_doctor": ["你是怎么来到这座岛的？", "你是怎么来到这座岛的？"],
            },
            "presets_hidden": True,
            "round4": {
                "day": 2, "voted": True, "voted_target": "npc_mayor",
                "duty": ["player", "npc_doctor", "npc_mayor"], "duty_ready": True,
                "duty_vote_results": {"npc_doctor": 2}, "duty_vote_open": False,
                "player_duty_vote": "npc_doctor",
                "group_messages": [{"speaker": "玩家", "content": "今晚我可以值班。"}],
                "volunteers": ["npc_doctor", "npc_doctor"], "player_volunteer": True,
            },
        }

    def _complete_round_one(self) -> None:
        self.service.chat_talk("npc_doctor", "请和我说说这里的情况。")

    def _set_round(self, round_number: int) -> None:
        if round_number < 2 or round_number > 4:
            raise ValueError("test setup supports rounds 2 through 4")
        if not self.service.game_status()["session"]["active"]:
            self.service.reset_game()
        if not self.service.get_game_progress()["round_completed"][0]:
            self._complete_round_one()
        snapshot = self.service.export_snapshot()
        snapshot["game_progress"]["current_round"] = round_number
        snapshot["game_progress"]["round_completed"][0] = True
        snapshot["flow"] = {
            "day": snapshot["world"]["day"],
            "round": round_number,
            "phase": self.service._PHASES_BY_ROUND[round_number],
        }
        self.service.import_snapshot(snapshot)

    def _complete_round3_grouping(self, teammate: str = "npc_doctor") -> None:
        others = [aid for aid in self.service.agent_ids if aid != teammate]
        self.service._round3_teams = [
            {"team_id": "player_team", "members": ["player", teammate]},
            {"team_id": "npc_team", "members": others},
        ]
        self.service._round3_skipped = set()

    def _advance_to_round2(self) -> None:
        self._complete_round_one()
        self.service.advance_game()

    @staticmethod
    def _chat_side_effect_counts(service: GameService) -> tuple[int, int, int, dict[str, object]]:
        return (
            len(service.chat_history()),
            len(service.adapter.event_bus.history()),
            len(service.adapter.integrated.planner.memory.list_for_agent("npc_doctor")),
            service.get_game_progress(),
        )

    def test_public_state_does_not_expose_private_inventory(self) -> None:
        state = self.service.public_state()
        serialized = str(state)
        self.assertNotIn("private_inventory", serialized)
        self.assertNotIn('"own_inventory"', serialized)

    def test_session_starts_inactive_and_status_is_json_serializable(self) -> None:
        status = self.service.game_status()
        self.assertTrue(status["ok"])
        self.assertFalse(status["session"]["active"])
        self.assertIsInstance(status["session"]["active"], bool)
        self.assertIsInstance(status["session"]["game_instance_id"], str)
        self.assertFalse(self.service.public_state()["session"]["active"])
        json.dumps(status)

    def test_default_game_progress_is_safe_copy_and_inactive_session_rejects_writes(self) -> None:
        progress = self.service.get_game_progress()
        self.assertEqual(progress["current_round"], 1)
        self.assertEqual(progress["round_completed"], [False, False, False, False])
        progress["round_completed"][0] = True
        self.assertEqual(self.service.get_game_progress()["round_completed"], [False, False, False, False])
        with self.assertRaises(RuntimeError):
            self.service.update_game_progress(self._progress())

    def test_progress_validation_normalizes_valid_data_and_rejects_bad_fields(self) -> None:
        self.service.reset_game()
        self._complete_round_one()
        saved = self.service.update_game_progress(self._progress())
        self.assertEqual(saved["talked_npc_ids"], ["npc_doctor"])
        self.assertEqual(saved["asked_presets"]["npc_doctor"], ["你是怎么来到这座岛的？"])
        self.assertEqual(saved["round4"]["volunteers"], ["npc_doctor"])
        invalid_round = self.service.get_game_progress()
        invalid_round["current_round"] = 5
        with self.assertRaises(ValueError):
            self.service.update_game_progress(invalid_round)
        invalid_npc = self.service.get_game_progress()
        invalid_npc["talked_npc_ids"] = ["unknown"]
        with self.assertRaises(ValueError):
            self.service.update_game_progress(invalid_npc)
        invalid_tutorial = self._progress()
        invalid_tutorial["presets_hidden"] = "true"
        with self.assertRaises(ValueError):
            self.service.update_game_progress(invalid_tutorial)

    def test_round_one_requires_real_successful_npc_talk(self) -> None:
        self.service.reset_game()
        initial = self.service.get_game_progress()
        self.assertEqual(initial["talked_npc_ids"], [])
        self.assertFalse(initial["round_completed"][0])

        forged = self.service.get_game_progress()
        forged["current_round"] = 2
        forged["round_completed"][0] = True
        forged["talked_npc_ids"] = ["npc_doctor"]
        with self.assertRaises(AuthoritativeProgressError):
            self.service.update_game_progress(forged)
        self.assertEqual(self.service.get_game_progress()["talked_npc_ids"], [])
        self.assertFalse(self.service.get_game_progress()["round_completed"][0])

        result = self.service.chat_talk("npc_doctor", "你好，能聊聊吗？")
        self.assertTrue(result["progress"]["round_completed"][0])
        self.assertEqual(result["progress"]["talked_npc_ids"], ["npc_doctor"])
        self.service.chat_talk("npc_doctor", "再聊一次。")
        self.assertEqual(self.service.get_game_progress()["talked_npc_ids"], ["npc_doctor"])

        self.assertEqual(self.service.advance_game()["progress"]["current_round"], 2)

    def test_authoritative_flow_requires_explicit_single_step_advance(self) -> None:
        self.service.reset_game()
        initial = self.service.game_status()["flow"]
        self.assertEqual(initial, {"day": 1, "round": 1, "phase": "round_1_chat"})
        before = self._chat_side_effect_counts(self.service)
        with self.assertRaises(RoundNotCompletedError):
            self.service.advance_game()
        self.assertEqual(self.service.game_status()["flow"], initial)
        self.assertEqual(self._chat_side_effect_counts(self.service), before)

        chat = self.service.chat_talk("npc_doctor", "请介绍一下岛上的情况。")
        self.assertTrue(chat["progress"]["round_completed"][0])
        self.assertEqual(self.service.game_status()["flow"], initial)
        advanced = self.service.advance_game()
        self.assertEqual(advanced["flow"], {"day": 1, "round": 2, "phase": "round_2_entry"})
        with self.assertRaises(RoundNotCompletedError):
            self.service.advance_game()
        self.assertEqual(self.service.game_status()["flow"], advanced["flow"])

    def test_concurrent_advance_only_transitions_once(self) -> None:
        self.service.reset_game()
        self._complete_round_one()
        instance_id = self.service.game_status()["session"]["game_instance_id"]
        gate = Event()
        outcomes: list[str] = []

        def advance() -> None:
            gate.wait(timeout=2)
            try:
                self.service.advance_game(instance_id)
                outcomes.append("advanced")
            except RoundNotCompletedError:
                outcomes.append("ROUND_NOT_COMPLETED")
            except PhaseError as exc:
                outcomes.append(exc.code)

        threads = [Thread(target=advance), Thread(target=advance)]
        for thread in threads:
            thread.start()
        gate.set()
        for thread in threads:
            thread.join(timeout=2)
        self.assertCountEqual(outcomes, ["advanced", "ROUND_NOT_COMPLETED"])
        self.assertEqual(self.service.game_status()["flow"], {"day": 1, "round": 2, "phase": "round_2_entry"})

    def test_round_one_phase_rejects_future_writes_before_side_effects(self) -> None:
        self.service.reset_game()
        baseline = (
            self.service.world_api.world_state.global_step,
            list(self.service.events()),
            self.service.get_game_progress(),
        )
        for operation in (
            lambda: self.service.start_gather("npc_doctor", "cooperate"),
            lambda: self.service.invite_companion_move("npc_doctor", "fog"),
            self.service.settle_exile,
            lambda: self.service.vote_escape("player", "npc_doctor"),
            self.service.settle_escape,
            self.service.settle_daily,
        ):
            with self.assertRaises((PhaseError, WrongRoundError)):
                operation()
            self.assertEqual(
                (self.service.world_api.world_state.global_step, list(self.service.events()), self.service.get_game_progress()),
                baseline,
            )

    def test_legacy_flow_snapshot_migrates_and_invalid_flow_keeps_runtime(self) -> None:
        self.service.reset_game()
        legacy = self.service.export_snapshot()
        legacy.pop("flow")
        self.service.import_snapshot(legacy)
        self.assertEqual(self.service.game_status()["flow"], {"day": 1, "round": 1, "phase": "round_1_chat"})
        current = self.service.game_status()["flow"]
        damaged = self.service.export_snapshot()
        damaged["flow"] = {"day": 1, "round": 2, "phase": "round_1_chat"}
        with self.assertRaises(ValueError):
            self.service.import_snapshot(damaged)
        self.assertEqual(self.service.game_status()["flow"], current)

    def test_unknown_or_failed_dialogue_does_not_complete_round_one(self) -> None:
        self.service.reset_game()
        with self.assertRaises(ValueError):
            self.service.chat_talk("unknown_npc", "你好")
        self.assertFalse(self.service.get_game_progress()["round_completed"][0])

    def test_invalid_chat_targets_are_rejected_before_client_or_side_effects(self) -> None:
        client = CountingReplyClient()
        service = GameService(client)
        service.reset_game()
        baseline = self._chat_side_effect_counts(service)
        for target, code in (("npc_does_not_exist", "NPC_NOT_FOUND"), ("player", "INVALID_TALK_TARGET")):
            with self.assertRaises(ChatValidationError) as raised:
                service.chat_talk(target, "这条消息必须被拒绝。")
            self.assertEqual(raised.exception.code, code)
            self.assertEqual(client.calls, [])
            self.assertEqual(self._chat_side_effect_counts(service), baseline)

    def test_dead_player_or_npc_cannot_chat_without_side_effects(self) -> None:
        for agent_id, code in (("npc_doctor", "NPC_NOT_ALIVE"), ("player", "PLAYER_NOT_ALIVE")):
            client = CountingReplyClient()
            service = GameService(client)
            service.reset_game()
            service.world_api.world_state.kill_agent(agent_id, "test")
            baseline = self._chat_side_effect_counts(service)
            with self.assertRaises(ChatValidationError) as raised:
                service.chat_talk("npc_doctor", "死亡状态不应生成回复。")
            self.assertEqual(raised.exception.code, code)
            self.assertEqual(client.calls, [])
            self.assertEqual(self._chat_side_effect_counts(service), baseline)

    def test_missing_player_or_distant_npc_cannot_chat_without_side_effects(self) -> None:
        client = CountingReplyClient()
        service = GameService(client)
        service.reset_game()
        service.world_api.world_state.alive_agents.discard("player")
        service.world_api.world_state.agent_positions.pop("player")
        baseline = self._chat_side_effect_counts(service)
        with self.assertRaises(ChatValidationError) as raised:
            service.chat_talk("npc_doctor", "不存在的玩家不能交谈。")
        self.assertEqual(raised.exception.code, "PLAYER_NOT_FOUND")
        self.assertEqual(client.calls, [])
        self.assertEqual(self._chat_side_effect_counts(service), baseline)

        client = CountingReplyClient()
        service = GameService(client)
        service.reset_game()
        service.world_api.set_position("player", 0, 0, "fog")
        baseline = self._chat_side_effect_counts(service)
        with self.assertRaises(ChatValidationError) as raised:
            service.chat_talk("npc_doctor", "不同地点不能交谈。")
        self.assertEqual(raised.exception.code, "NPC_OUT_OF_RANGE")
        self.assertEqual(client.calls, [])
        self.assertEqual(self._chat_side_effect_counts(service), baseline)

    def test_chat_reuses_world_talk_validation_and_legal_chat_preserves_reply_chain(self) -> None:
        client = CountingReplyClient()
        service = GameService(client)
        service.reset_game()
        service.world_api.set_position("player", 0, 0, "fog")
        action = service.world_api.do_talk("player", "npc_doctor", "same rule")
        self.assertFalse(action.success)
        with self.assertRaises(ChatValidationError):
            service.chat_talk("npc_doctor", "same rule")

        service.world_api.set_position("player", 0, 0, "residential")
        action = service.world_api.do_talk("player", "npc_doctor", "same rule")
        self.assertTrue(action.success)
        response = service.chat_talk("npc_doctor", "合法聊天")
        event = service.adapter.event_bus.history("game_event.handled")[-1].payload["event"]
        memory = service.adapter.integrated.planner.memory.list_for_agent("npc_doctor")[-1]
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(response["reply"], "合法回复-BUG025")
        self.assertEqual(service.chat_history()[-1]["npc_reply"], response["reply"])
        self.assertEqual(event["payload"]["reply"], response["reply"])
        self.assertEqual(memory.metadata["reply"], response["reply"])
        self.assertEqual(response["progress"]["talked_npc_ids"], ["npc_doctor"])

    def test_player_npc_chat_prompt_includes_recent_memory(self) -> None:
        client = PromptCaptureClient()
        service = GameService(client)
        service.reset_game()
        service.adapter.integrated.planner.memory.add(
            "npc_doctor",
            "玩家昨天承诺会把水源线索告诉林霜。",
            timestamp=1,
        )

        service.chat_talk("npc_doctor", "你还记得我昨天说过什么吗？")

        prompt = str(client.calls[0]["system_prompt"])
        self.assertIn("【你的近期记忆】", prompt)
        self.assertIn("玩家昨天承诺会把水源线索告诉林霜。", prompt)
        self.assertIn("不要表现得像第一次见面", prompt)

    def test_snapshot_restores_chat_validation_state(self) -> None:
        client = CountingReplyClient()
        service = GameService(client)
        with tempfile.TemporaryDirectory() as directory:
            service.snapshot_path = Path(directory) / "game.json"
            service.reset_game()
            service.world_api.set_position("player", 0, 0, "fog")
            service.world_api.world_state.kill_agent("npc_doctor", "test")
            service.save_snapshot()
            restored = GameService(CountingReplyClient())
            restored.snapshot_path = service.snapshot_path
            restored.load_snapshot()
            with self.assertRaises(ChatValidationError) as raised:
                restored.chat_talk("npc_doctor", "读档后仍应拒绝死亡目标。")
            self.assertEqual(raised.exception.code, "NPC_NOT_ALIVE")
            self.assertEqual(restored._chat_client.calls, [])

    def test_reset_restores_new_game_chat_validation_state(self) -> None:
        client = CountingReplyClient()
        service = GameService(client)
        service.reset_game()
        service.world_api.set_position("player", 0, 0, "fog")
        with self.assertRaises(ChatValidationError):
            service.chat_talk("npc_doctor", "旧局跨地点应被拒绝。")
        service.reset_game()
        response = service.chat_talk("npc_doctor", "新局同地点可以交谈。")
        self.assertEqual(response["reply"], "合法回复-BUG025")
        self.assertEqual(len(client.calls), 1)

    def test_reset_waits_for_inflight_chat_then_discards_its_old_state(self) -> None:
        client = BlockingReplyClient()
        service = GameService(client)
        service.reset_game()
        old_instance = service.game_status()["session"]["game_instance_id"]
        chat_thread = Thread(
            target=lambda: service.chat_talk("npc_doctor", "旧局请求", old_instance),
        )
        chat_thread.start()
        self.assertTrue(client.started.wait(timeout=1))
        reset_thread = Thread(target=service.reset_game)
        reset_thread.start()
        self.assertTrue(reset_thread.is_alive())
        client.release.set()
        chat_thread.join(timeout=2)
        reset_thread.join(timeout=2)
        self.assertFalse(chat_thread.is_alive())
        self.assertFalse(reset_thread.is_alive())
        self.assertEqual(service.chat_history(), [])
        self.assertEqual(service.adapter.event_bus.history(), [])
        self.assertEqual(service.get_game_progress()["talked_npc_ids"], [])
        with self.assertRaises(Exception):
            service.chat_talk("npc_doctor", "过期实例", old_instance)
        self.assertEqual(len(client.calls), 1)

    def test_safe_fallback_client_accepts_text_and_json_contract(self) -> None:
        client = SafeFallbackClient()
        text = client.generate("system", "user", json_mode=False, temperature=0.85)
        structured = client.generate("system", "user", json_mode=True, temperature=0.2)
        self.assertIsInstance(text, str)
        self.assertTrue(text.strip())
        self.assertIsInstance(json.loads(structured), dict)

    def test_fake_client_accepts_production_client_contract(self) -> None:
        client = FakeClient()
        self.assertTrue(client.generate("system", "user", json_mode=False, temperature=0.85))
        self.assertIsInstance(json.loads(client.generate("system", "user", json_mode=True)), dict)

    def test_offline_chat_does_not_need_parameter_error_fallback(self) -> None:
        service = GameService(SafeFallbackClient())
        service.reset_game()
        result = service.chat_talk("npc_doctor", "你好，能介绍一下当前情况吗？")
        self.assertTrue(result["reply"].strip())
        self.assertTrue(result["progress"]["round_completed"][0])
        self.assertEqual(result["progress"]["talked_npc_ids"], ["npc_doctor"])

    def test_offline_agent_planning_accepts_json_mode_contract(self) -> None:
        service = GameService(SafeFallbackClient())
        service.reset_game()
        service.chat_talk("npc_doctor", "请说说孤岛情况。")
        service.advance_game()
        results = service.run_npc_turn("npc_doctor")
        self.assertTrue(results)

    def test_real_model_errors_are_not_retried_as_signature_fallbacks(self) -> None:
        client = ExplodingClient()
        service = GameService(client)
        service.reset_game()
        result = service.chat_talk("npc_doctor", "这是一次受控错误测试。")
        self.assertEqual(client.calls, [{"json_mode": False, "temperature": 0.85}])
        self.assertEqual(result["reply"], service._fallback_chat_reply("npc_doctor"))
        event = service.adapter.event_bus.history("game_event.handled")[-1].payload["event"]
        memory = service.adapter.integrated.planner.memory.list_for_agent("npc_doctor")[-1]
        self.assertEqual(event["payload"]["reply"], result["reply"])
        self.assertEqual(memory.summary, result["reply"])

    def test_player_chat_reply_is_shared_by_event_history_and_memory(self) -> None:
        client = UniqueReplyClient()
        service = GameService(client)
        service.reset_game()

        response = service.chat_talk("npc_doctor", "请说一句独特的话。")
        event = service.adapter.event_bus.history("game_event.handled")[-1].payload["event"]
        history = service.chat_history(kind="player_npc", npc_id="npc_doctor")
        memories = service.adapter.integrated.planner.memory.list_for_agent("npc_doctor")

        self.assertEqual(client.calls, [{"json_mode": False, "temperature": 0.85}])
        self.assertEqual(response["reply"], UniqueReplyClient.REPLY)
        self.assertEqual(event["event_type"], "talk_response")
        self.assertEqual(event["actor_id"], "npc_doctor")
        self.assertEqual(event["target_id"], "player")
        self.assertIsInstance(event["timestamp"], int)
        self.assertEqual(event["payload"]["reply"], response["reply"])
        self.assertEqual(event["payload"]["player_message"], response["message"])
        self.assertEqual(event["payload"]["description"], response["reply"])
        self.assertEqual(event["payload"]["visibility"], "private")
        self.assertNotIn("林雾", event["payload"]["reply"])
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["npc_reply"], response["reply"])
        self.assertEqual(history[0]["npc_id"], "npc_doctor")
        self.assertEqual(len(memories), 1)
        self.assertEqual(memories[0].summary, response["reply"])
        self.assertEqual(memories[0].metadata["reply"], response["reply"])

    def test_player_chat_reply_survives_snapshot_and_reset_isolation(self) -> None:
        client = UniqueReplyClient()
        service = GameService(client)
        with tempfile.TemporaryDirectory() as directory:
            service.snapshot_path = Path(directory) / "game.json"
            service.reset_game()
            response = service.chat_talk("npc_doctor", "请保存这句唯一回复。")
            service.save_snapshot()

            restored = GameService(UniqueReplyClient())
            restored.snapshot_path = service.snapshot_path
            restored.load_snapshot()
            event = restored.adapter.event_bus.history("game_event.handled")[-1].payload["event"]
            history = restored.chat_history(kind="player_npc", npc_id="npc_doctor")
            memories = restored.adapter.integrated.planner.memory.list_for_agent("npc_doctor")
            self.assertEqual(event["payload"]["reply"], response["reply"])
            self.assertEqual(history[0]["npc_reply"], response["reply"])
            self.assertEqual(memories[0].summary, response["reply"])

            restored.reset_game()
            self.assertEqual(restored.chat_history(), [])
            self.assertEqual(restored.adapter.event_bus.history(), [])
            self.assertEqual(restored.adapter.integrated.planner.memory.list_for_agent("npc_doctor"), [])

    def test_action_talk_keeps_world_event_without_fabricated_npc_reply(self) -> None:
        self.service.world_api.set_position("player", 0, 0, "residential")
        self.service.world_api.set_position("npc_doctor", 0, 0, "residential")
        result = self.service.submit_player_action({
            "agent_id": "player", "action": "talk", "target_id": "npc_doctor",
            "parameters": {"message": "这是一个行动，不是聊天回复。"},
        })
        events = self.service.events()

        self.assertTrue(result["success"])
        self.assertEqual(result["event"]["event_type"], "talk")
        self.assertEqual(result["event"]["actor_id"], "player")
        self.assertEqual(result["event"]["target_id"], "npc_doctor")
        self.assertEqual(result["event"]["payload"]["message"], "这是一个行动，不是聊天回复。")
        self.assertEqual([event["event_type"] for event in events], ["talk"])
        self.assertEqual(self.service.chat_history(), [])
        self.assertEqual(self.service.adapter.integrated.planner.memory.list_for_agent("npc_doctor"), [])

    def test_npc_dialogue_records_actual_messages_in_event_and_memory(self) -> None:
        client = DialogueClient()
        service = GameService(client)
        service.reset_game()
        service.chat_talk("npc_doctor", "请说说孤岛情况。")
        service.advance_game()
        result = service.npc_dialogue("npc_doctor", "npc_mayor", turns=1)
        event = service.adapter.event_bus.history("game_event.handled")[-1].payload["event"]
        doctor_memory = service.adapter.integrated.planner.memory.list_for_agent("npc_doctor")[-1]
        mayor_memory = service.adapter.integrated.planner.memory.list_for_agent("npc_mayor")[-1]

        self.assertEqual(client.calls, [
            {"json_mode": False, "temperature": 0.85},
            {"json_mode": True, "temperature": 0.85},
        ])
        self.assertEqual(result["messages"], DialogueClient.MESSAGES)
        self.assertEqual(event["event_type"], "npc_dialogue")
        self.assertEqual(event["actor_id"], "npc_doctor")
        self.assertEqual(event["target_id"], "npc_mayor")
        self.assertEqual(event["payload"]["messages"], result["messages"])
        self.assertIn(DialogueClient.MESSAGES[0]["content"], event["payload"]["description"])
        self.assertEqual(service.chat_history(kind="npc_npc", npc_id="npc_doctor"), [])
        self.assertIn(DialogueClient.MESSAGES[1]["content"], doctor_memory.summary)
        self.assertEqual(mayor_memory.summary, doctor_memory.summary)
        self.assertNotIn("林雾", event["payload"]["description"])

    def test_round2_conversations_hide_content_until_one_group_is_overheard(self) -> None:
        self._advance_to_round2()

        initial = self.service.round2_conversation_status()
        self.assertFalse(initial["started"])
        self.assertEqual(initial["groups"], [])

        started = self.service.round2_start_conversations()
        while not started["complete"]:
            started = self.service.round2_start_conversations()
        self.assertTrue(started["started"])
        self.assertTrue(started["groups"])
        # Round 2 只聊天不组队，_round2_teams 恒为空；组队交给 Round 3 群聊。
        self.assertEqual(started["teams"], [])
        self.assertTrue(any(
            len([
                group for group in started["groups"]
                if npc_id in group["participants"]
            ]) > 1
            for npc_id in self.service.agent_ids
        ))
        self.assertTrue(all(not group["accepted"] for group in started["groups"]))
        self.assertTrue(all("messages" not in group for group in started["groups"]))
        self.assertEqual(self.service.chat_history(kind="npc_npc"), [])

        group_id = started["groups"][0]["id"]
        overheard = self.service.round2_overhear_conversation(group_id)
        visible = [group for group in overheard["groups"] if group["overheard"]]
        hidden = [group for group in overheard["groups"] if not group["overheard"]]
        self.assertEqual([group["id"] for group in visible], [group_id])
        self.assertIn("messages", visible[0])
        self.assertTrue(all("messages" not in group for group in hidden))
        self.assertEqual(len(self.service.chat_history(kind="npc_npc")), 1)

        other = next(group["id"] for group in overheard["groups"] if group["id"] != group_id)
        second = self.service.round2_overhear_conversation(other)
        self.assertEqual(len(second["overheard_group_ids"]), 2)
        third = next(group["id"] for group in second["groups"] if group["id"] not in second["overheard_group_ids"])
        # 偷听次数已改为不限：连续偷听第三组应成功而不报错
        third_result = self.service.round2_overhear_conversation(third)
        self.assertIn(third, third_result["overheard_group_ids"])

    def test_round2_state_resets_for_each_new_day_but_overheard_history_remains_visible(self) -> None:
        self._advance_to_round2()
        status = self.service.round2_start_conversations()
        while not status["complete"]:
            status = self.service.round2_start_conversations()
        day1_group_id = status["groups"][0]["id"]
        self.service.round2_overhear_conversation(day1_group_id)
        self.assertEqual(len(self.service.chat_history(kind="npc_npc")), 1)
        self.service.advance_game()
        # Round 3 现在要求全员组队；测试中直接注入 teams。
        alive = [aid for aid in ["player", *self.service.agent_ids] if self.service.world_api.is_alive(aid)]
        # 分成 2/3 人一组。
        teams = []
        i = 0
        while i < len(alive):
            size = 3 if len(alive) - i >= 3 else 2
            if len(alive) - i == 4:
                size = 2
            teams.append(alive[i:i + size])
            i += size
        for team in teams:
            self.service._round3_teams.append({
                "team_id": f"team_{team[0]}",
                "members": list(team),
                "formed_at": 0.0,
            })
        self.service.advance_game()
        self.service.settle_daily()
        self._complete_round_one()
        self.service.advance_game()

        day2_status = self.service.round2_conversation_status()

        self.assertEqual(day2_status["groups"], [])
        self.assertEqual(day2_status["overheard_group_ids"], [])
        self.assertFalse(day2_status["started"])
        self.assertEqual(len(self.service.chat_history(kind="npc_npc")), 1)

    def test_round2_partner_selection_can_come_from_llm_and_dialogues_enter_memory(self) -> None:
        service = GameService(Round2PartnerClient())
        service.reset_game()
        service.chat_talk("npc_doctor", "prepare round2")
        service.advance_game()

        status = service.round2_start_conversations()

        group = status["groups"][0]
        self.assertEqual(len(group["participants"]), 2)
        self.assertEqual(group["negotiation_round"], 1)
        for npc_id in group["participants"]:
            memories = service.adapter.integrated.planner.memory.list_for_agent(npc_id)
            self.assertTrue(any(record.metadata.get("round2_group_id") == group["id"] for record in memories))

    def test_round2_dialogue_prompt_includes_participant_memories(self) -> None:
        client = PromptCaptureClient()
        service = GameService(client)
        service.reset_game()
        service.adapter.integrated.planner.memory.add(
            "npc_04",
            "赵岩记得白露曾暗示雾北有资源。",
            timestamp=1,
        )
        service.adapter.integrated.planner.memory.add(
            "npc_05",
            "白露记得赵岩不愿公开真实库存。",
            timestamp=2,
        )
        service.chat_talk("npc_doctor", "prepare round2")
        service.advance_game()

        service.round2_start_conversations()

        prompts = [str(call["system_prompt"]) for call in client.calls]
        dialogue_prompt = next(prompt for prompt in prompts if "【参与者近期记忆】" in prompt)
        self.assertIn("赵岩记得白露曾暗示雾北有资源。", dialogue_prompt)
        self.assertIn("生成对话前先参考这些记忆", dialogue_prompt)

    def test_round2_polls_each_npc_once_and_uses_relationship_context(self) -> None:
        client = Round2DynamicChoiceClient()
        service = GameService(client)
        service.reset_game()
        service.adapter.integrated.system.state_manager.update_relationship(
            "npc_doctor",
            "npc_mayor",
            {"trust": 0.8, "affinity": 0.7, "suspicion": -0.1},
        )
        service.chat_talk("npc_doctor", "prepare round2")
        service.advance_game()

        status = service.round2_start_conversations()
        while not status["complete"]:
            status = service.round2_start_conversations()

        initiators = [group["initiator_id"] for group in status["groups"]]
        self.assertEqual(initiators, sorted(service.agent_ids))
        self.assertEqual(len(client.actor_calls), len(service.agent_ids))
        self.assertTrue(all(2 <= len(group["participants"]) <= 3 for group in status["groups"]))
        doctor_call = next(call for call in client.actor_calls if call["actor"] == "npc_doctor")
        self.assertIn("npc_mayor", doctor_call["relationships"])

    def test_round2_rebuilds_incomplete_actor_queue_after_reconnect(self) -> None:
        client = Round2DynamicChoiceClient()
        service = GameService(client)
        service.reset_game()
        service.chat_talk("npc_doctor", "prepare round2")
        service.advance_game()

        started = service.round2_start_conversations()
        self.assertFalse(started["complete"])
        snapshot = service.export_snapshot()
        snapshot["round2_conversations"]["actor_queue"] = []
        snapshot["round2_conversations"]["complete"] = False

        restored_client = Round2DynamicChoiceClient()
        restored = GameService(restored_client)
        restored.import_snapshot(snapshot)
        continued = restored.round2_start_conversations()
        while not continued["complete"]:
            continued = restored.round2_start_conversations()

        self.assertTrue(continued["complete"])
        self.assertGreater(len(continued["groups"]), len(started["groups"]))
        self.assertTrue(restored_client.actor_calls)

    def test_round2_single_pass_has_no_forced_grouping(self) -> None:
        service = GameService(Round2RejectingClient())
        service.reset_game()
        service.chat_talk("npc_doctor", "prepare round2")
        service.advance_game()

        # Round 2 已改为「只聊天不组队」——不再进入 forced grouping 阶段。
        # 只需确认三个自由回合内的每一组 negotiation_round 都 <= MAX。
        status = service.round2_start_conversations()
        while not status["complete"]:
            self.assertTrue(all(group["negotiation_round"] <= service.ROUND2_MAX_NEGOTIATION_ROUNDS for group in status["groups"]))
            status = service.round2_start_conversations()
        self.assertTrue(status["complete"])
        self.assertFalse(any(group["forced"] for group in status["groups"]))

    def test_round2_fallback_partner_selection_uses_relationships_before_randomness(self) -> None:
        self._advance_to_round2()
        self.service.adapter.integrated.system.state_manager.update_relationship(
            "npc_doctor",
            "npc_mayor",
            {"trust": 0.45, "affinity": 0.45, "suspicion": -0.2},
        )
        self.service.adapter.integrated.system.state_manager.update_relationship(
            "npc_doctor",
            "npc_witness",
            {"trust": -0.45, "affinity": -0.4, "suspicion": 0.4},
        )

        partners = self.service._round2_rank_partners("npc_doctor", ["npc_mayor", "npc_witness"])

        self.assertEqual(partners[0], "npc_mayor")

    def test_round2_must_finish_before_player_can_advance(self) -> None:
        self._advance_to_round2()
        with self.assertRaises(RoundNotCompletedError):
            self.service.advance_game()

        status = self.service.round2_start_conversations()
        while not status["complete"]:
            with self.assertRaises(RoundNotCompletedError):
                self.service.advance_game()
            status = self.service.round2_start_conversations()

        advanced = self.service.advance_game()
        self.assertEqual(advanced["flow"]["round"], 3)
        self.assertTrue(advanced["progress"]["round_completed"][1])

    def test_round2_conversations_are_saved_and_restored(self) -> None:
        self._advance_to_round2()
        started = self.service.round2_start_conversations()
        while not started["complete"]:
            started = self.service.round2_start_conversations()
        group_id = started["groups"][0]["id"]
        self.service.round2_overhear_conversation(group_id)

        snapshot = self.service.export_snapshot()
        restored = GameService(FakeClient())
        restored.import_snapshot(snapshot)
        status = restored.round2_conversation_status()

        self.assertTrue(status["started"])
        self.assertEqual(status["overheard_group_id"], group_id)
        self.assertEqual(status["teams"], snapshot["round2_conversations"]["teams"])

    def test_status_query_preserves_active_game_state(self) -> None:
        self.service.reset_game()
        self.service.submit_player_action({
            "agent_id": "player", "action": "move", "target_id": "fog",
            "parameters": {},
        })
        self.service.world_api.set_position("npc_doctor", 0, 0, "fog")
        self.service.chat_talk("npc_doctor", "Status queries must not reset this game.")

        first = self.service.game_status()
        second = self.service.game_status()

        self.assertTrue(first["ok"])
        self.assertTrue(first["session"]["active"])
        self.assertIsInstance(first["session"]["game_instance_id"], str)
        self.assertEqual(second, first)
        self.assertTrue(self.service.public_state()["session"]["active"])
        self.assertEqual(self.service.world_api.day, 1)
        self.assertEqual(self.service.world_api.get_position("player")["location_id"], "fog")
        self.assertEqual(len(self.service.chat_history()), 1)

    def test_action_is_validated_before_execution(self) -> None:
        result = self.service.submit_action({
            "agent_id": "npc_doctor",
            "action": "wait",
            "parameters": {},
        })
        self.assertTrue(result["success"])
        self.assertEqual(result["event"]["event_type"], "wait")

    def test_player_action_updates_world_without_creating_ai_state(self) -> None:
        result = self.service.submit_action({
            "agent_id": "player",
            "action": "move",
            "target_id": "fog",
            "parameters": {},
        })
        self.assertTrue(result["success"])
        self.assertEqual(
            self.service.world_api.get_position("player")["location_id"], "fog"
        )
        self.assertNotIn(
            "player", self.service.adapter.integrated.system.list_agents()
        )

    def test_gather_requires_fog_team_and_settles_both_members(self) -> None:
        self._set_round(3)
        self._complete_round3_grouping("npc_doctor")
        self.service.world_api.set_position("player", 0, 0, "fog")
        self.service.world_api.set_position("npc_doctor", 0, 0, "fog")
        results = self.service.start_gather("npc_doctor", "cooperate")
        self.assertEqual(len(results["steps"]), 5)
        self.assertEqual(results["steps"][-1]["event"]["event_type"], "team_result")

    def test_round3_gather_can_only_happen_once_for_cooperate_and_betray(self) -> None:
        self._set_round(3)
        self._complete_round3_grouping("npc_doctor")

        first = self.service.start_gather("npc_doctor", "cooperate")

        self.assertEqual(first["summary"]["player_choice"], "cooperate")
        self.assertTrue(self.service.round3_group_chat_state()["gather_completed"])
        with self.assertRaisesRegex(ValueError, "只能选择一次"):
            self.service.start_gather("npc_doctor", "betray")

    def test_round3_gather_once_state_survives_snapshot_restore(self) -> None:
        self._set_round(3)
        self._complete_round3_grouping("npc_doctor")
        self.service.start_gather("npc_doctor", "betray")

        snapshot = self.service.export_snapshot()
        restored = GameService(FakeClient())
        restored.import_snapshot(snapshot)

        self.assertTrue(restored.round3_group_chat_state()["gather_completed"])
        with self.assertRaisesRegex(ValueError, "只能选择一次"):
            restored.start_gather("npc_doctor", "cooperate")

    def test_talk_creates_npc_response_and_all_npcs_patrol(self) -> None:
        result = self.service.submit_player_action({
            "agent_id": "player", "action": "talk", "target_id": "npc_doctor",
            "parameters": {"message": "hello"},
        })
        self.assertTrue(result["success"])
        self.assertEqual(self.service.events(1)[0]["event_type"], "talk")
        self._advance_to_round2()
        turns = self.service.run_all_npc_turns()
        self.assertEqual(set(turns), set(self.service.agent_ids))
        self.assertTrue(all(any(item["action"] == "move" for item in items) for items in turns.values()))

    def test_invited_companion_moves_with_player(self) -> None:
        self._set_round(3)
        results = self.service.invite_companion_move("npc_doctor", "fog")
        self.assertEqual(len(results), 3)
        self.assertEqual(self.service.world_api.get_position("player")["location_id"], "fog")
        self.assertEqual(self.service.world_api.get_position("npc_doctor")["location_id"], "fog")

    def test_invalid_action_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.service.submit_action({
                "agent_id": "npc_doctor",
                "action": "unknown_action",
                "parameters": {},
            })

    def test_request_id_is_idempotent(self) -> None:
        payload = {
            "request_id": "request-1",
            "agent_id": "npc_doctor",
            "action": "wait",
            "parameters": {},
        }
        first = self.service.submit_action(payload)
        step_after_first = self.service.world_api.world_state.global_step
        second = self.service.submit_action(payload)
        self.assertEqual(first, second)
        self.assertEqual(self.service.world_api.world_state.global_step, step_after_first)

    def test_reset_game_discards_all_runtime_state(self) -> None:
        self.service.reset_game()
        self.service.submit_action({
            "request_id": "old-game-request",
            "agent_id": "player",
            "action": "move",
            "target_id": "fog",
            "parameters": {},
        })
        self.service.world_api.set_position("npc_doctor", 0, 0, "fog")
        self.service.chat_talk("npc_doctor", "Can you hear me?")
        self._set_round(4)
        self.service.settle_daily()

        self.service.reset_game()

        self.assertTrue(self.service.game_status()["session"]["active"])
        self.assertEqual(self.service.world_api.day, 1)
        self.assertEqual(
            self.service.world_api.get_position("player")["location_id"],
            "residential",
        )
        self.assertTrue(self.service.world_api.is_alive("player"))
        self.assertEqual(self.service.world_api.world_state.public_events, [])
        self.assertEqual(self.service.world_api.world_state.game_events, [])
        self.assertEqual(self.service.events(), [])
        self.assertEqual(self.service.chat_history(), [])
        self.assertEqual(self.service._request_results, {})
        self.assertEqual(self.service._daily_settled_days, set())
        self.assertEqual(self.service._exile_settled_days, set())
        self.assertEqual(
            self.service.adapter.integrated.planner.memory.list_for_agent("npc_doctor"),
            [],
        )
        self.assertEqual(self.service.get_game_progress()["current_round"], 1)

    def test_daily_settlement_requires_fourth_round_without_mutation(self) -> None:
        for round_number in (1, 2, 3):
            self.service.reset_game()
            if round_number > 1:
                self._set_round(round_number)
            initial_day = self.service.world_api.day
            initial_events = list(self.service.world_api.world_state.game_events)
            with self.assertRaises(WrongRoundError):
                self.service.settle_daily()
            self.assertEqual(self.service.world_api.day, initial_day)
            self.assertEqual(self.service._daily_settled_days, set())
            self.assertEqual(self.service.world_api.world_state.game_events, initial_events)

    def test_daily_settlement_allows_fourth_round_past_round_guard(self) -> None:
        self.service.reset_game()
        self._complete_round_one()
        self._set_round(4)
        try:
            self.service.settle_daily()
        except WrongRoundError as exc:
            self.fail(f"Fourth-round settlement was rejected by round guard: {exc}")

    def test_reset_game_can_skip_or_restore_tutorial(self) -> None:
        self.service.reset_game(skip_tutorial=True)
        self.assertTrue(self.service.get_game_progress()["presets_hidden"])
        self.service.reset_game()
        self.assertFalse(self.service.get_game_progress()["presets_hidden"])

    def test_local_joint_snapshot_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.service.snapshot_path = Path(directory) / "game.json"
            first = self.service.submit_action({
                "request_id": "saved-request",
                "agent_id": "npc_doctor",
                "action": "wait",
                "parameters": {},
            })
            expected_step = self.service.world_api.world_state.global_step
            expected_memory_count = len(
                self.service.adapter.integrated.planner.memory.list_for_agent("npc_doctor")
            )
            expected_event_count = len(self.service.adapter.event_bus.history())
            self.service.save_snapshot()
            self.service.submit_action({
                "agent_id": "npc_doctor",
                "action": "wait",
                "parameters": {},
            })
            self.service.load_snapshot()
            self.assertEqual(self.service.world_api.world_state.global_step, expected_step)
            self.assertEqual(
                len(self.service.adapter.integrated.planner.memory.list_for_agent("npc_doctor")),
                expected_memory_count,
            )
            self.assertEqual(len(self.service.adapter.event_bus.history()), expected_event_count)
            self.assertEqual(self.service.submit_action({
                "request_id": "saved-request",
                "agent_id": "npc_doctor",
                "action": "wait",
                "parameters": {},
            }), first)

    def test_snapshot_round_trip_restores_game_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.service.snapshot_path = Path(directory) / "game.json"
            self.service.reset_game()
            self._complete_round_one()
            expected = self.service.update_game_progress(self._progress())
            self.service.save_snapshot()
            self.service.update_game_progress(self.service._default_game_progress())
            self.service.load_snapshot()
            self.assertEqual(self.service.get_game_progress(), expected)
            saved = json.loads(self.service.snapshot_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["game_progress"], expected)

    def test_legacy_snapshot_uses_default_progress(self) -> None:
        self.service.reset_game()
        legacy = self.service.export_snapshot()
        legacy.pop("game_progress")
        self._complete_round_one()
        self.service.update_game_progress(self._progress())
        self.service.import_snapshot(legacy)
        self.assertEqual(self.service.get_game_progress(), self.service._default_game_progress())

    def test_invalid_snapshot_progress_keeps_live_world_and_progress(self) -> None:
        self.service.reset_game()
        self._complete_round_one()
        expected_progress = self.service.update_game_progress(self._progress())
        self.service.submit_player_action({
            "agent_id": "player", "action": "move", "target_id": "fog", "parameters": {},
        })
        damaged = self.service.export_snapshot()
        damaged["game_progress"]["current_round"] = 99
        with self.assertRaises(ValueError):
            self.service.import_snapshot(damaged)
        self.assertEqual(self.service.world_api.get_position("player")["location_id"], "fog")
        self.assertEqual(self.service.get_game_progress(), expected_progress)

    def test_save_keeps_session_active_and_load_activates_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            snapshot_path = Path(directory) / "game.json"
            self.service.snapshot_path = snapshot_path
            self.service.reset_game()
            self.service.save_snapshot()
            self.assertTrue(self.service.game_status()["session"]["active"])

            restored = GameService(FakeClient())
            restored.snapshot_path = snapshot_path
            self.assertFalse(restored.game_status()["session"]["active"])
            restored.load_snapshot()
            self.assertTrue(restored.game_status()["session"]["active"])

    def test_game_instance_changes_on_reset_and_load_but_not_save_or_status(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.service.snapshot_path = Path(directory) / "game.json"
            initial = self.service.game_status()["session"]["game_instance_id"]
            self.assertEqual(self.service.game_status()["session"]["game_instance_id"], initial)
            self.service.reset_game()
            after_reset = self.service.game_status()["session"]["game_instance_id"]
            self.assertNotEqual(initial, after_reset)
            self.service.save_snapshot()
            self.assertEqual(self.service.game_status()["session"]["game_instance_id"], after_reset)
            self.service.load_snapshot()
            self.assertNotEqual(self.service.game_status()["session"]["game_instance_id"], after_reset)

    def test_event_sequence_is_restored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            self.service.snapshot_path = Path(directory) / "game.json"
            self.service.submit_action({
                "agent_id": "npc_doctor",
                "action": "wait",
                "parameters": {},
            })
            sequence = self.service.adapter.event_bus.history()[-1].sequence
            self.service.save_snapshot()
            self.service.submit_action({
                "agent_id": "npc_doctor",
                "action": "wait",
                "parameters": {},
            })
            self.service.load_snapshot()
            self.assertEqual(self.service.adapter.event_bus.history()[-1].sequence, sequence)
            self.assertEqual(self.service.adapter.event_bus.next_sequence, sequence + 1)


class RequestHandlerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = create_server("127.0.0.1", 0, client=SafeFallbackClient())
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _request(self, path: str, *, data: bytes | None = None) -> tuple[int, dict[str, object]]:
        request = Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method="POST" if data is not None else "GET",
        )
        try:
            response = urlopen(request, timeout=3)
        except HTTPError as error:
            response = error
        return response.status, json.loads(response.read().decode("utf-8"))

    def _reset_and_instance_id(self) -> str:
        status, reset = self._request("/game/reset", data=b"{}")
        self.assertEqual(status, 200)
        self.assertTrue(reset["ok"])
        return reset["state"]["session"]["game_instance_id"]

    @staticmethod
    def _chat_payload(npc_id: str, message: str, instance_id: str) -> bytes:
        return json.dumps({
            "npc_id": npc_id,
            "message": message,
            "game_instance_id": instance_id,
        }, ensure_ascii=False).encode("utf-8")

    def test_http_errors_are_stable_json_and_progress_routes_work(self) -> None:
        status, missing = self._request("/missing")
        self.assertEqual(status, 404)
        self.assertEqual(missing["ok"], False)
        self.assertEqual(missing["code"], "NOT_FOUND")

        status, invalid_json = self._request("/game/reset", data=b"not json")
        self.assertEqual(status, 400)
        self.assertEqual(invalid_json["ok"], False)
        self.assertEqual(invalid_json["code"], "BAD_REQUEST")

        status, inactive_progress = self._request("/game/progress", data=b'{"progress": {}}')
        self.assertEqual(status, 409)
        self.assertEqual(inactive_progress["ok"], False)
        self.assertEqual(inactive_progress["code"], "CONFLICT")

        self._reset_and_instance_id()
        status, session = self._request("/game/status")
        self.assertEqual(status, 200)
        self.assertTrue(session["ok"])
        status, progress = self._request("/game/progress")
        self.assertEqual(status, 200)
        self.assertTrue(progress["ok"])

        forged = json.dumps({"progress": {
            "current_round": 2,
            "round_completed": [True, False, False, False],
            "talked_npc_ids": ["npc_doctor"],
            "asked_presets": {}, "presets_hidden": False,
            "round4": {
                "day": None, "voted": False, "voted_target": "", "duty": [],
                "duty_ready": False, "duty_vote_results": {}, "duty_vote_open": False,
                "player_duty_vote": "", "group_messages": [], "volunteers": [],
                "player_volunteer": False,
            },
        }}).encode("utf-8")
        status, blocked = self._request("/game/progress", data=forged)
        self.assertEqual(status, 400)
        self.assertEqual(blocked["code"], "AUTHORITATIVE_PROGRESS_REQUIRED")

        status, daily = self._request("/settle/daily", data=b'{"round": 4}')
        self.assertEqual(status, 409)
        self.assertEqual(daily["ok"], False)
        self.assertEqual(daily["code"], "WRONG_ROUND")

    def test_offline_chat_talk_route_returns_text_and_updates_progress(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.server = create_server("127.0.0.1", 0, client=SafeFallbackClient())
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

        instance_id = self._reset_and_instance_id()
        status, chat = self._request(
            "/chat/talk",
            data=self._chat_payload("npc_doctor", "你好，请介绍一下当前情况。", instance_id),
        )
        self.assertEqual(status, 200)
        self.assertTrue(chat["ok"])
        self.assertIsInstance(chat["reply"], str)
        self.assertTrue(chat["reply"].strip())
        self.assertEqual(chat["progress"]["talked_npc_ids"], ["npc_doctor"])
        self.assertTrue(chat["progress"]["round_completed"][0])

    def test_advance_route_enforces_flow_and_instance_token(self) -> None:
        instance_id = self._reset_and_instance_id()
        status, blocked = self._request(
            "/game/advance",
            data=json.dumps({"game_instance_id": instance_id}).encode("utf-8"),
        )
        self.assertEqual(status, 409)
        self.assertEqual(blocked["code"], "ROUND_NOT_COMPLETED")

        status, chat = self._request(
            "/chat/talk",
            data=self._chat_payload("npc_doctor", "完成第一回合。", instance_id),
        )
        self.assertEqual(status, 200)
        status, advanced = self._request(
            "/game/advance",
            data=json.dumps({"game_instance_id": instance_id}).encode("utf-8"),
        )
        self.assertEqual(status, 200)
        self.assertEqual(advanced["flow"], {"day": 1, "round": 2, "phase": "round_2_entry"})
        status, repeated = self._request(
            "/game/advance",
            data=json.dumps({"game_instance_id": instance_id}).encode("utf-8"),
        )
        self.assertEqual(status, 409)
        self.assertEqual(repeated["code"], "ROUND_NOT_COMPLETED")

    def test_chat_route_reply_matches_event_history_and_memory(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        client = UniqueReplyClient()
        self.server = create_server("127.0.0.1", 0, client=client)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

        instance_id = self._reset_and_instance_id()
        status, response = self._request(
            "/chat/talk",
            data=self._chat_payload("npc_doctor", "请给我唯一回复。", instance_id),
        )
        service = self.server.RequestHandlerClass.service
        event = service.adapter.event_bus.history("game_event.handled")[-1].payload["event"]
        history = service.chat_history(kind="player_npc", npc_id="npc_doctor")
        memory = service.adapter.integrated.planner.memory.list_for_agent("npc_doctor")[-1]

        self.assertEqual(status, 200)
        self.assertEqual(response["reply"], UniqueReplyClient.REPLY)
        self.assertEqual(client.calls, [{"json_mode": False, "temperature": 0.85}])
        self.assertEqual(event["payload"]["reply"], response["reply"])
        self.assertEqual(history[-1]["npc_reply"], response["reply"])
        self.assertEqual(memory.summary, response["reply"])

    def test_chat_route_rejects_invalid_targets_without_side_effects(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        client = CountingReplyClient()
        self.server = create_server("127.0.0.1", 0, client=client)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        instance_id = self._reset_and_instance_id()
        service = self.server.RequestHandlerClass.service
        baseline = GameServiceTests._chat_side_effect_counts(service)

        status, unknown = self._request(
            "/chat/talk", data=self._chat_payload("npc_does_not_exist", "拒绝未知目标", instance_id),
        )
        self.assertEqual(status, 404)
        self.assertEqual(unknown["ok"], False)
        self.assertEqual(unknown["code"], "NPC_NOT_FOUND")
        self.assertNotIn("reply", unknown)
        self.assertEqual(client.calls, [])
        self.assertEqual(GameServiceTests._chat_side_effect_counts(service), baseline)

        service.world_api.set_position("player", 0, 0, "fog")
        baseline = GameServiceTests._chat_side_effect_counts(service)
        status, distant = self._request(
            "/chat/talk", data=self._chat_payload("npc_doctor", "拒绝远距离目标", instance_id),
        )
        self.assertEqual(status, 409)
        self.assertEqual(distant["ok"], False)
        self.assertEqual(distant["code"], "NPC_OUT_OF_RANGE")
        self.assertNotIn("reply", distant)
        self.assertEqual(client.calls, [])
        self.assertEqual(GameServiceTests._chat_side_effect_counts(service), baseline)

        service.world_api.set_position("player", 0, 0, "residential")
        service.world_api.world_state.kill_agent("npc_doctor", "test")
        baseline = GameServiceTests._chat_side_effect_counts(service)
        status, dead = self._request(
            "/chat/talk", data=self._chat_payload("npc_doctor", "拒绝死亡目标", instance_id),
        )
        self.assertEqual(status, 409)
        self.assertEqual(dead["ok"], False)
        self.assertEqual(dead["code"], "NPC_NOT_ALIVE")
        self.assertNotIn("reply", dead)
        self.assertEqual(client.calls, [])
        self.assertEqual(GameServiceTests._chat_side_effect_counts(service), baseline)

    def test_stale_game_instance_chat_is_rejected_without_side_effects(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        client = CountingReplyClient()
        self.server = create_server("127.0.0.1", 0, client=client)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        old_instance = self._reset_and_instance_id()
        service = self.server.RequestHandlerClass.service
        self._reset_and_instance_id()
        baseline = GameServiceTests._chat_side_effect_counts(service)
        status, body = self._request(
            "/chat/talk", data=self._chat_payload("npc_doctor", "旧实例请求", old_instance),
        )
        self.assertEqual(status, 409)
        self.assertEqual(body["ok"], False)
        self.assertEqual(body["code"], "STALE_GAME_SESSION")
        self.assertNotIn("reply", body)
        self.assertEqual(client.calls, [])
        self.assertEqual(GameServiceTests._chat_side_effect_counts(service), baseline)

    def test_load_snapshot_rotates_game_instance_and_rejects_old_chat(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        client = CountingReplyClient()
        self.server = create_server("127.0.0.1", 0, client=client)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        old_instance = self._reset_and_instance_id()
        self._request("/snapshot/save", data=b"{}")
        status, loaded = self._request("/snapshot/load", data=b"{}")
        self.assertEqual(status, 200)
        self.assertTrue(loaded["path"])
        status, session = self._request("/game/status")
        new_instance = session["session"]["game_instance_id"]
        self.assertNotEqual(old_instance, new_instance)
        service = self.server.RequestHandlerClass.service
        baseline = GameServiceTests._chat_side_effect_counts(service)
        status, body = self._request(
            "/chat/talk", data=self._chat_payload("npc_doctor", "读档前旧请求", old_instance),
        )
        self.assertEqual(status, 409)
        self.assertEqual(body["code"], "STALE_GAME_SESSION")
        self.assertEqual(client.calls, [])
        self.assertEqual(GameServiceTests._chat_side_effect_counts(service), baseline)


    def test_unhandled_http_error_hides_traceback(self) -> None:
        service = self.server.RequestHandlerClass.service
        original = service.game_status
        service.game_status = lambda: (_ for _ in ()).throw(RuntimeError("secret traceback detail"))
        try:
            status, body = self._request("/game/status")
        finally:
            service.game_status = original
        self.assertEqual(status, 500)
        self.assertEqual(body["ok"], False)
        self.assertNotIn("secret traceback detail", body["error"])
        self.assertNotIn("Traceback", body["error"])


if __name__ == "__main__":
    unittest.main()
