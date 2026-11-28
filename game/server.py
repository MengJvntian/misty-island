"""Small standard-library HTTP service for the unified Role4 runtime.

Run from the repository root with::

    python -m game.server

The service intentionally exposes public world state only.  Player actions are
converted to a Role2 Plan and validated before Role4 sends them to Role1's
WorldAPI.
"""

from __future__ import annotations

import json
from hashlib import sha256
from copy import deepcopy
import logging
import mimetypes
import os
import random
import re
from time import monotonic, time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from threading import Lock, RLock
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ROOT = ROOT / "frontend"
from game.agents import Plan, PlanStep
from game.agents.models import AgentConfig, AgentState, Goal, Persona
from game.agents.plan_validator import PlanValidator
from game.llm import LLMConfig, LLMManager
from game.llm.dialogue import build_chat_messages, strip_speaker_prefix, validate_dialogue_reply
from game.world.game_config import (
    BASE_FOOD_PER_DAY, BASE_WATER_PER_DAY, ESCAPE_SLOTS, MAX_EXILE_NOMINATIONS, SHIFT_COUNT,
    TOTAL_DAYS,
)
from game.world.unified_api import TalkValidationError, WorldAPI
from game.world.npc_profiles import load_npc_profiles, npc_display_name

from .adapter.agent_adapter import Role4IntegrationAdapter  # noqa: E402


class _LLMLogWrapper:
    """Wraps a ChatClient to record every call for the dev-mode inspector."""
    def __init__(self, inner, host):
        self._inner = inner
        self._host = host

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    def chat(self, messages, *, json_mode=None, temperature=None, timeout_seconds=None, grammar=None):
        chat = getattr(self._inner, "chat", None)
        if chat is None:
            history = "\n".join(f"{part['role']}：{part['content']}" for part in messages[1:-1])
            latest = messages[-1]["content"]
            user = f"【最近对话】\n{history}\n\n【玩家最新一句】\n{latest}" if history else latest
            return self.generate(messages[0]["content"], user, json_mode=json_mode, temperature=temperature)
        kwargs = {"json_mode": json_mode, "temperature": temperature}
        if isinstance(self._inner, LLMManager):
            kwargs.update(timeout_seconds=timeout_seconds, max_tokens=160)
            if grammar is not None:
                kwargs["grammar"] = grammar
        return self._logged_call(messages[0]["content"], messages[-1]["content"], json_mode,
                                 temperature, lambda: chat(messages, **kwargs), messages)

    def generate(self, system_prompt: str, user_prompt: str, *, json_mode=None, temperature=None):
        return self._logged_call(system_prompt, user_prompt, json_mode, temperature,
            lambda: self._inner.generate(system_prompt, user_prompt, json_mode=json_mode, temperature=temperature))

    def _logged_call(self, system_prompt, user_prompt, json_mode, temperature, call, messages=None):
        started = monotonic()
        entry = {
            "ts": time(),
            "source": "offline" if isinstance(self._inner, SafeFallbackClient) else "client",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "messages": messages,
            "json_mode": json_mode,
            "temperature": temperature,
            "reply": "",
            "elapsed_ms": 0,
            "error": "",
        }
        try:
            out = call()
            entry["reply"] = out or ""
            return out
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_ms"] = int((monotonic() - started) * 1000)
            self._host._record_llm_call(entry)


class SafeFallbackClient:
    """Offline client used when LLM environment variables are not configured."""

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        """Match the configured client contract without treating valid kwargs as errors."""
        del system_prompt, user_prompt, temperature
        if json_mode is False:
            return "我会谨慎地观察眼前的局势，再决定该相信谁。"
        return json.dumps({
            "agent_id": "",
            "goal_id": "",
            "steps": [],
            "planner_type": "fallback",
            "reasoning_summary": "offline fallback",
        })


class RoundNotCompletedError(RuntimeError):
    """Raised when a client tries to bypass the first-round talk requirement."""


class WrongRoundError(RuntimeError):
    """Raised when an action is attempted outside its permitted game round."""


class PhaseError(RuntimeError):
    """Stable rejection raised before a request mutates the game runtime."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class AuthoritativeProgressError(ValueError):
    """Raised when a client tries to write server-owned flow fields."""


class ChatValidationError(ValueError):
    """Stable public error for a rejected player-to-NPC chat attempt."""

    def __init__(self, code: str, message: str, status: HTTPStatus) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class StaleGameSessionError(RuntimeError):
    """Raised when an in-flight chat belongs to an older game instance."""


class GameService:
    """Application service shared by HTTP handlers and integration tests."""

    SNAPSHOT_VERSION = "role4-local-runtime.v2"
    ROUND1_REQUIRED_TALKS = 1
    NPC_BETRAYAL_THRESHOLDS = {
        "npc_doctor": 0.15, "npc_mayor": 0.43, "npc_witness": 0.07, "npc_04": 0.14,
        "npc_05": 0.34, "npc_06": 0.12, "npc_07": 0.21, "npc_08": 0.30,
    }
    ROUND2_MAX_OVERHEARS = 2
    PHASE_RESCUE = "rescue_vote"
    PHASE_ENDED = "game_ended"
    PHASE_NIGHT_SETTLE = "night_settle"
    ROUND2_MAX_NEGOTIATION_ROUNDS = 1
    PHASE_ROUND1_CHAT = "round_1_chat"
    PHASE_ROUND2_ENTRY = "round_2_entry"
    _PHASES_BY_ROUND = {
        1: PHASE_ROUND1_CHAT,
        2: PHASE_ROUND2_ENTRY,
        3: "round_3_entry",
        4: "round_4_entry",
    }
    _ROUND1_SAFE_ACTIONS = {"move", "talk", "wait", "inspect"}
    _STAGE_ACTION_ROUNDS = {
        "form_team": 3,
        "choose_cooperate": 3,
        "choose_betray": 3,
        "vote_exile": 4,
        "assign_duty": 4,
    }

    _NPC_PROFILES: dict[str, dict[str, Any]] = {}
    _NPC_PAIRS: list[tuple[str, str]] = []

    def __init__(self, client: Any | None = None) -> None:
        if client is None:
            try:
                client = LLMManager()
            except ValueError:
                client = SafeFallbackClient()
        self._chat_client = _LLMLogWrapper(client, self)
        self._llm_log: list[dict] = []
        self._llm_log_max = 200
        self._llm_log_lock = Lock()
        self._loaded_llm_log_path = None
        self._npc_data_path = ROOT / "game" / "world" / "npc_data.json"
        self._dev_overrides_path = ROOT / "runtime" / "dev_overrides.json"
        self._load_npc_profiles()
        self._load_dev_overrides()
        self.validator = PlanValidator()
        self._lock = RLock()
        self._round2_generation_lock = Lock()
        self.snapshot_path = Path(os.environ.get(
            "ROLE4_SNAPSHOT_PATH", str(ROOT / "runtime" / "game_snapshot.json")
        ))
        # A constructed world is not automatically a player-started session.
        self._session_active = False
        self._game_instance_id = uuid4().hex
        self._initialize_runtime()

    def _initialize_runtime(self) -> None:
        """Create one clean, self-contained five-day game runtime."""
        world_api = WorldAPI(str(self._npc_data_path))
        # WorldState owns live positions and survival state. It must be built
        # from the same authoritative profiles before Role2 agents are bound.
        world_api.init_game(["player", *self._NPC_PROFILES])
        self.adapter = Role4IntegrationAdapter.from_world_api(self._chat_client, world_api)
        self.agent_ids = self._register_remaining_npcs()
        self._request_results: dict[str, dict[str, Any]] = {}
        self._routed_world_event_ids: set[str] = set()
        self._daily_settled_days: set[int] = set()
        self._exile_settled_days: set[int] = set()
        self._escape_settled = False
        self._round1_skipped_day = None
        # Every game has its own player/NPC and NPC/NPC chat history.
        self._chat_log: list[dict[str, Any]] = []
        self._chat_seq = 0
        self._round2_conversation_started = False
        self._round2_conversation_groups: list[dict[str, Any]] = []
        self._round2_overheard_group_id: str | None = None
        self._round2_overheard_group_ids: list[str] = []
        self._round2_teams: list[list[str]] = []
        self._round2_available_npcs: list[str] = []
        self._round2_candidate_groups: list[list[str]] = []
        self._round2_promised_npcs: set[str] = set()
        self._round2_failed_contacts: dict[str, set[str]] = {}
        self._round2_actor_queue: list[str] = []
        self._round2_processed_actors: set[str] = set()
        self._round2_negotiation_round = 1
        self._round2_forced_queue: list[dict[str, Any]] = []
        self._round2_attempts = 0
        self._round2_complete = False
        self._round2_day: int | None = None
        self._round2_actor_appearance: dict[str, int] = {}
        self._round2_pair_count: dict[tuple[str, str], int] = {}
        self._reset_round3_state(day=1)
        self._game_progress = self._default_game_progress()
        self._flow = self._default_flow()

    def _reset_round2_state(self, day: int | None = None) -> None:
        """Start a fresh round-2 negotiation board for one game day."""
        self._round2_conversation_started = False
        self._round2_conversation_groups = []
        self._round2_overheard_group_id = None
        self._round2_overheard_group_ids = []
        self._round2_teams = []
        self._round2_available_npcs = []
        self._round2_candidate_groups = []
        self._round2_promised_npcs = set()
        self._round2_failed_contacts: dict[str, set[str]] = {}
        self._round2_actor_queue: list[str] = []
        self._round2_processed_actors: set[str] = set()
        self._round2_negotiation_round = 1
        self._round2_forced_queue: list[dict[str, Any]] = []
        self._round2_attempts = 0
        self._round2_complete = False
        self._round2_day = int(day if day is not None else self.world_api.day)
        # 出场次数 & pair 次数（用于多样化配对，避免总是同一组合）
        self._round2_actor_appearance: dict[str, int] = {}
        self._round2_pair_count: dict[tuple[str, str], int] = {}

    # ============ Round 3 group chat state ============
    def _reset_round3_state(self, day: int | None = None) -> None:
        self._round3_group_chat_messages: list[dict[str, Any]] = []
        self._round3_pending_invites: dict[str, dict[str, Any]] = {}
        self._round3_deciding: set[tuple[str, str]] = set()
        self._round3_teams: list[dict[str, Any]] = []
        self._round3_msg_seq = 0
        self._round3_day: int | None = int(day) if day is not None else None
        # 自发聊天节流
        self._round3_last_auto_ts: float = 0.0
        self._round3_bootstrap_done: bool = False
        # 强制收尾：达到阈值后不再开新邀请，尽力把落单塞进已有 2 人队
        self._round3_chat_msg_count: int = 0
        self._round3_force_finalized: bool = False
        self._round3_gather_completed: bool = False
        self._round3_gather_summary: dict[str, Any] | None = None
        # 被跳过（未能组队）的存活者：不参与搜集
        self._round3_skipped: set[str] = set()

    _ROUND3_MAX_CHAT_MSGS: int = 20

    def _default_flow(self) -> dict[str, Any]:
        return {"day": 1, "round": 1, "phase": self.PHASE_ROUND1_CHAT}

    def _flow_state(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._flow))

    def _validate_flow(self, flow: Any) -> dict[str, Any]:
        if not isinstance(flow, dict) or set(flow) != {"day", "round", "phase"}:
            raise ValueError("flow must contain day, round, and phase")
        day, round_number, phase = flow["day"], flow["round"], flow["phase"]
        if isinstance(day, bool) or not isinstance(day, int) or day < 1:
            raise ValueError("flow.day must be a positive integer")
        if isinstance(round_number, bool) or not isinstance(round_number, int) or round_number not in self._PHASES_BY_ROUND:
            raise ValueError("flow.round is not supported")
        special = (phase == self.PHASE_RESCUE and day == TOTAL_DAYS and round_number == 1
                   or phase == self.PHASE_ENDED
                   or phase == self.PHASE_NIGHT_SETTLE and round_number == 4)
        if not special and phase != self._PHASES_BY_ROUND[round_number]:
            raise ValueError("flow.phase does not match flow.round")
        return {"day": day, "round": round_number, "phase": phase}

    def _require_phase(self, operation: str, *allowed_phases: str) -> None:
        if self._flow["phase"] not in allowed_phases:
            raise PhaseError(
                "ACTION_NOT_ALLOWED_IN_PHASE",
                f"当前阶段不允许执行{operation}",
            )

    def _require_round1_chat_phase(self) -> None:
        self._require_phase("玩家-NPC 对话", self.PHASE_ROUND1_CHAT)

    def _flow_from_legacy_progress(self, progress: dict[str, Any], day: int) -> dict[str, Any]:
        """Map pre-flow snapshots to their safest known entry phase."""
        return self._validate_flow({
            "day": day,
            "round": progress["current_round"],
            "phase": self._PHASES_BY_ROUND[progress["current_round"]],
        })

    def _default_game_progress(self) -> dict[str, Any]:
        return {
            "current_round": 1,
            "round_completed": [False, False, False, False],
            "talked_npc_ids": [],
            "asked_presets": {},
            "presets_hidden": False,
            "round4": {
                "day": None,
                "voted": False,
                "voted_target": "",
                "duty": [],
                "duty_ready": False,
                "duty_vote_results": {},
                "duty_vote_open": False,
                "player_duty_vote": "",
                "group_messages": [],
                "volunteers": [],
                "player_volunteer": False,
            },
        }

    def _progress_actor_ids(self) -> set[str]:
        return {"player", *self.agent_ids}

    def _progress_npc_ids(self) -> set[str]:
        return set(self.agent_ids)

    def _normalize_game_progress(
        self,
        progress: Any,
        *,
        trusted_talked_npc_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Validate and normalize the small, game-rule-relevant UI flow state."""
        if not isinstance(progress, dict):
            raise ValueError("game_progress must be an object")
        required = {"current_round", "round_completed", "talked_npc_ids", "asked_presets", "presets_hidden", "round4"}
        if set(progress) != required:
            raise ValueError("game_progress has missing or unsupported fields")
        current_round = progress["current_round"]
        if isinstance(current_round, bool) or not isinstance(current_round, int) or not 1 <= current_round <= 4:
            raise ValueError("current_round must be an integer from 1 to 4")
        completed = progress["round_completed"]
        if not isinstance(completed, list) or len(completed) != 4 or not all(isinstance(item, bool) for item in completed):
            raise ValueError("round_completed must be a four-item boolean list")
        npc_ids = self._progress_npc_ids()
        actor_ids = self._progress_actor_ids()
        talked = progress["talked_npc_ids"]
        if not isinstance(talked, list) or not all(isinstance(item, str) and item in npc_ids for item in talked):
            raise ValueError("talked_npc_ids must contain known NPC IDs")
        asked = progress["asked_presets"]
        if not isinstance(asked, dict):
            raise ValueError("asked_presets must be an object")
        normalized_asked: dict[str, list[str]] = {}
        for npc_id, questions in asked.items():
            if not isinstance(npc_id, str) or npc_id not in npc_ids:
                raise ValueError("asked_presets contains an unknown NPC ID")
            if not isinstance(questions, list) or not all(isinstance(question, str) and 0 < len(question) <= 200 for question in questions):
                raise ValueError("asked_presets questions must be non-empty strings up to 200 characters")
            normalized_asked[npc_id] = list(dict.fromkeys(questions))
        if not isinstance(progress["presets_hidden"], bool):
            raise ValueError("presets_hidden must be a boolean")
        round4 = progress["round4"]
        if not isinstance(round4, dict):
            raise ValueError("round4 must be an object")
        round4_required = {"day", "voted", "voted_target", "duty", "duty_ready", "duty_vote_results", "duty_vote_open", "player_duty_vote", "group_messages", "volunteers", "player_volunteer"}
        if set(round4) != round4_required:
            raise ValueError("round4 has missing or unsupported fields")
        day = round4["day"]
        if day is not None and (isinstance(day, bool) or not isinstance(day, int) or not 1 <= day <= 5):
            raise ValueError("round4.day must be null or an integer from 1 to 5")
        for name in ("voted", "duty_ready", "duty_vote_open", "player_volunteer"):
            if not isinstance(round4[name], bool):
                raise ValueError(f"round4.{name} must be a boolean")
        def _valid_optional_actor(value: Any, name: str) -> str:
            if not isinstance(value, str) or (value and value not in actor_ids):
                raise ValueError(f"round4.{name} must be empty or a known character ID")
            return value
        voted_target = _valid_optional_actor(round4["voted_target"], "voted_target")
        player_duty_vote = _valid_optional_actor(round4["player_duty_vote"], "player_duty_vote")
        duty = round4["duty"]
        if not isinstance(duty, list) or len(duty) > 3 or not all(isinstance(item, str) and item in actor_ids for item in duty):
            raise ValueError("round4.duty must contain at most three known character IDs")
        volunteers = round4["volunteers"]
        if not isinstance(volunteers, list) or not all(isinstance(item, str) and item in actor_ids for item in volunteers):
            raise ValueError("round4.volunteers must contain known character IDs")
        vote_results = round4["duty_vote_results"]
        if not isinstance(vote_results, dict) or not all(isinstance(key, str) and key in actor_ids and isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 100 for key, value in vote_results.items()):
            raise ValueError("round4.duty_vote_results must map known IDs to vote counts")
        messages = round4["group_messages"]
        if not isinstance(messages, list) or len(messages) > 100:
            raise ValueError("round4.group_messages must contain at most 100 messages")
        normalized_messages: list[dict[str, str]] = []
        for message in messages:
            if not isinstance(message, dict) or set(message) != {"speaker", "content"}:
                raise ValueError("round4.group_messages entries must contain speaker and content")
            speaker, content = message["speaker"], message["content"]
            if not isinstance(speaker, str) or not 0 < len(speaker) <= 100 or not isinstance(content, str) or not 0 < len(content) <= 500:
                raise ValueError("round4.group_messages contains invalid text")
            normalized_messages.append({"speaker": speaker, "content": content})
        normalized = {
            "current_round": current_round,
            "round_completed": list(completed),
            "talked_npc_ids": list(dict.fromkeys(talked)),
            "asked_presets": normalized_asked,
            "presets_hidden": progress["presets_hidden"],
            "round4": {
                "day": day, "voted": round4["voted"], "voted_target": voted_target,
                "duty": list(dict.fromkeys(duty)), "duty_ready": round4["duty_ready"],
                "duty_vote_results": dict(vote_results), "duty_vote_open": round4["duty_vote_open"],
                "player_duty_vote": player_duty_vote, "group_messages": normalized_messages,
                "volunteers": list(dict.fromkeys(volunteers)), "player_volunteer": round4["player_volunteer"],
            },
        }
        trusted_talked = set(normalized["talked_npc_ids"] if trusted_talked_npc_ids is None else trusted_talked_npc_ids)
        if not trusted_talked.issubset(npc_ids):
            raise ValueError("game_progress contains untrusted NPC talk records")
        normalized["talked_npc_ids"] = sorted(trusted_talked)
        round1_complete = current_round >= 2 or len(trusted_talked) >= self.ROUND1_REQUIRED_TALKS
        normalized["round_completed"][0] = round1_complete
        return normalized

    def _talked_npc_ids_from_chat_log(self, chat_log: Any) -> set[str]:
        if not isinstance(chat_log, list):
            raise ValueError("chat_log must be a list")
        npc_ids = self._progress_npc_ids()
        talked: set[str] = set()
        for entry in chat_log:
            if not isinstance(entry, dict) or entry.get("kind") != "player_npc":
                continue
            npc_id = entry.get("npc_id")
            reply = entry.get("npc_reply")
            if not isinstance(npc_id, str) or npc_id not in npc_ids:
                raise ValueError("chat_log contains an unknown NPC ID")
            if not isinstance(reply, str) or not reply.strip():
                raise ValueError("chat_log contains an invalid player-NPC reply")
            talked.add(npc_id)
        return talked

    def get_game_progress(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._game_progress))

    def update_game_progress(self, progress: Any) -> dict[str, Any]:
        with self._lock:
            if not self._session_active:
                raise RuntimeError("Cannot update game progress before starting or loading a game")
            if not isinstance(progress, dict):
                raise ValueError("game_progress must be an object")
            ui_fields = {"asked_presets", "presets_hidden", "round4"}
            if set(progress) == ui_fields:
                merged = self.get_game_progress()
                merged.update(progress)
                progress = merged
            trusted_talked = set(self._game_progress["talked_npc_ids"])
            normalized = self._normalize_game_progress(
                progress,
                trusted_talked_npc_ids=trusted_talked,
            )
            authoritative_fields = ("current_round", "round_completed", "talked_npc_ids")
            if any(normalized[field] != self._game_progress[field] for field in authoritative_fields):
                raise AuthoritativeProgressError("客户端不能修改权威回合进度")
            for npc_id, answered in self._game_progress["asked_presets"].items():
                saved_ids = [item for item in answered if item.startswith("preset:")]
                if saved_ids:
                    incoming = normalized["asked_presets"].get(npc_id, [])
                    normalized["asked_presets"][npc_id] = list(dict.fromkeys([*incoming, *saved_ids]))
            if self._flow["round"] == 4:
                normalized["round4"] = self._game_progress["round4"]
            self._game_progress = normalized
            return json.loads(json.dumps(normalized))

    def force_skip_round(self, game_instance_id: str | None = None) -> dict[str, Any]:
        """强制跳过当前回合（任何回合可用）。
        R1: 结束可选的私聊阶段；
        R2: 直接标 complete；
        R3: 先把所有落单幸存者塞进 2 人队/skipped，再标 complete；
        R4: 无效（Round 4 有自己的结算 → 请用每日结算按钮）。
        推进逻辑复用 advance_game。"""
        with self._lock:
            self._validate_game_instance(game_instance_id)
            self._require_phase("跳过", *list(self._PHASES_BY_ROUND.values())[:3])
            current_round = int(self._flow["round"])
            if current_round == 2:
                self._round2_complete = True
                self._round2_conversation_started = True
            elif current_round == 3:
                return self.force_start_gather(game_instance_id)
            elif current_round == 4:
                raise ValueError("第四回合请使用每日结算按钮，无法用跳过")
        # 在锁外调用 advance_game
        return self.advance_game(game_instance_id)

    def force_start_gather(self, game_instance_id: str | None = None, *, day=None,
                           allow_player_reassign=False, expected_roster=None) -> dict[str, Any]:
        """Complete outstanding team assignments without submitting the player's choice."""
        with self._lock:
            self._require_team_context(game_instance_id, day)
            if expected_roster is not None and expected_roster != self._round3_roster():
                raise ValueError("队伍名单刚刚有变化，请刷新确认后再补队")
            self._round3_force_settle_remaining(allow_player_reassign=allow_player_reassign)
            self._round3_force_finalized = True
            self._autosave_snapshot_quietly()
            return {**self._round3_public_payload(), "flow": self._flow_state(),
                    "progress": self.get_game_progress()}

    def _round3_roster(self):
        return [list(team["members"]) for team in self._round3_teams]

    def preview_gather_roster(self, game_instance_id, day):
        with self._lock:
            self._require_team_context(game_instance_id, day)
            planned, _ = self._plan_gather_roster(allow_player_reassign=True)
            return {"current": self._round3_roster(), "planned": [team["members"] for team in planned]}

    def advance_game(self, game_instance_id: str | None = None) -> dict[str, Any]:
        """Atomically advance the local four-round day flow."""
        with self._lock:
            self._validate_game_instance(game_instance_id)
            if self._flow["phase"] in {self.PHASE_RESCUE, self.PHASE_ENDED}:
                raise PhaseError("INVALID_ROUND_TRANSITION", "当前已进入救援或结局")
            current_round = int(self._flow["round"])
            if current_round == 1:
                if self._flow["phase"] != self.PHASE_ROUND1_CHAT:
                    raise PhaseError("INVALID_ROUND_TRANSITION", "当前回合不能继续推进")
                self._run_npc_supply_trades()
                self._game_progress["round_completed"][0] = True
            elif current_round == 2:
                if self._flow["phase"] != self.PHASE_ROUND2_ENTRY:
                    raise PhaseError("INVALID_ROUND_TRANSITION", "当前回合不能继续推进")
                self._ensure_round2_state_for_current_day()
                if not self._round2_complete:
                    raise RoundNotCompletedError("NPC 对话组全部生成后，才能结束第二回合")
                self._game_progress["round_completed"][1] = True
            elif current_round == 3:
                if not self._round3_all_survivors_in_team():
                    missing = self._round3_survivors_without_team()
                    raise RoundNotCompletedError(f"还有 {len(missing)} 名幸存者未组队")
                if not self._round3_gather_completed:
                    if any("player" in team["members"] for team in self._round3_teams):
                        raise RoundNotCompletedError("请先选择合作或背叛并完成搜集")
                    self._settle_confirmed_teams()
                self._game_progress["round_completed"][2] = True
            else:
                raise PhaseError("INVALID_ROUND_TRANSITION", "当前回合不能继续推进")
            next_round = current_round + 1
            self._flow = {
                "day": self._flow["day"],
                "round": next_round,
                "phase": self._PHASES_BY_ROUND[next_round],
            }
            self._game_progress["current_round"] = next_round
            if next_round == 2:
                self._reset_round2_state(self._flow["day"])
            if next_round == 3:
                self._reset_round3_state(self._flow["day"])
            if next_round == 4:
                self._game_progress["round4"] = self._default_game_progress()["round4"]
                self._game_progress["round4"]["day"] = self._flow["day"]
                self.world_api.set_time_of_day("night")
                for actor in self.world_api.alive_agents:
                    self.world_api.set_position(actor, 0, 0, "campfire")
                self._resolve_night_watch_roster()
            self._autosave_snapshot_quietly()
            return {"ok": True, "progress": self.get_game_progress(), "flow": self._flow_state()}

    def reset_game(self) -> dict[str, Any]:
        """Discard all runtime state and start a brand-new game."""
        with self._lock:
            self._initialize_runtime()
            self._game_instance_id = uuid4().hex
            self._session_active = True
            return self.public_state()

    def game_status(self) -> dict[str, Any]:
        """Report available resume sources without changing the current game."""
        with self._lock:
            return {
                "ok": True,
                "session": {
                    "active": self._session_active,
                    "has_local_save": any(path.is_file() for path in self._snapshot_candidates()),
                    "game_instance_id": self._game_instance_id,
                },
                "flow": self._flow_state(),
            }

    @property
    def world_api(self) -> WorldAPI:
        return self.adapter.world_api

    def public_state(self) -> dict[str, Any]:
        state = self.adapter.get_frontend_state()
        state["session"] = {
            "active": self._session_active,
            "game_instance_id": self._game_instance_id,
        }
        state["flow"] = self._flow_state()
        if self._flow["round"] == 4:
            state["night"] = self.night_status()
        if self._flow["phase"] in {self.PHASE_RESCUE, self.PHASE_ENDED}:
            ws = self.world_api.world_state
            state["rescue"] = {
                "slots": ESCAPE_SLOTS,
                "player_votes": [vote["target"] for vote in ws.escape_votes if vote["voter"] == "player"],
                "escaped": list(ws.escaped_agents),
                "left_behind": sorted(set(ws.alive_agents) - set(ws.escaped_agents)) if self._flow["phase"] == self.PHASE_ENDED else [],
                "tally": {actor: sum(v["target"] == actor for v in ws.escape_votes)
                          for actor in sorted(ws.alive_agents)} if self._escape_settled else {},
            }
            if self._flow["phase"] == self.PHASE_ENDED:
                state["ending"] = self._ending_summary()
        for character in state.get("characters", []):
            agent_id = character.get("id")
            profile = self._NPC_PROFILES.get(agent_id)
            if profile:
                character["name"] = npc_display_name(profile)
                character["role"] = profile["role"]
                character["age"] = profile.get("age")
                character["gender"] = profile.get("gender", "")
            # 玩家 profile 也补 age/role/gender 给前端展示
            if agent_id == "player":
                try:
                    p = self.get_player_profile() or {}
                    character.setdefault("age", p.get("age"))
                    character.setdefault("gender", p.get("gender", ""))
                    character.setdefault("role", p.get("role", "幸存者"))
                except Exception:
                    pass
                # 玩家可以看自己的私人库存（NPC 的仍隐藏）
                try:
                    inv = self.world_api.get_private_inventory("player") or {}
                    character["inventory"] = {
                        "food": int(inv.get("food", 0)),
                        "water": int(inv.get("water", 0)),
                    }
                except Exception:
                    pass
            if agent_id in self.adapter.integrated.system.list_agents():
                agent_state = self.adapter.integrated.system.get_state(agent_id)
                character["agent_status"] = {
                    "emotions": dict(agent_state.emotions),
                    "energy": agent_state.energy,
                    "health": agent_state.health,
                    "task_state": agent_state.task_state,
                }
        return state

    def _ending_summary(self):
        ws = self.world_api.world_state
        death = next((entry for entry in reversed(ws.death_log) if entry["agent_id"] == "player"), None)
        if "player" in ws.escaped_agents:
            outcome = "escaped"
        elif death or "player" in ws.dead_agents:
            outcome = "exiled" if death and death["cause"] == "exiled" else "dead"
        elif self._escape_settled:
            outcome = "left_behind"
        else:
            outcome = "insufficient_watch"
        day = ws.day if self._escape_settled or self._flow["round"] == 4 else max(1, ws.day - 1)
        return {"outcome": outcome, "day": death["day"] if death else day,
                "cause": death["cause"] if death else None}

    @property
    def _ending_collection_path(self):
        return self.snapshot_path.with_name(self.snapshot_path.name + ".endings.json")

    def ending_collection(self):
        with self._lock:
            try:
                collection = json.loads(self._ending_collection_path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return {}
            if not isinstance(collection, dict):
                raise ValueError("结局图鉴记录格式无效")
            legacy = collection.pop("no_rescue", None)
            if legacy is not None and "insufficient_watch" not in collection:
                collection["insufficient_watch"] = {**legacy, "outcome": "insufficient_watch"}
            return collection

    def _unlock_current_ending(self):
        if self._flow["phase"] != self.PHASE_ENDED:
            return
        try:
            ending = self._ending_summary()
            collection = self.ending_collection()
            if ending["outcome"] in collection:
                return
            collection[ending["outcome"]] = ending
            path = self._ending_collection_path
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(collection, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)
        except (OSError, ValueError):
            logging.getLogger("game.snapshot").exception("could not record ending unlock")

    def events(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        private = {"talk_response", "overheard", "npc_dialogue", "trade_result", "propose_trade",
                   "reject_trade", "choose_cooperate", "choose_betray", "team_result"}
        events = (e.payload.get("event", e.payload)
                  for e in self.adapter.event_bus.history("game_event.handled"))
        return [
            dict(event, payload={}) if event.get("event_type") == "talk" else event
            for event in events if event.get("event_type") not in private
            and (event.get("payload") or {}).get("visibility") not in {"private", "overheard"}
        ][-limit:]

    def submit_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        request_id = payload.get("request_id")
        if request_id is not None and (not isinstance(request_id, str) or not request_id.strip()):
            raise ValueError("request_id must be a non-empty string")
        with self._lock:
            if request_id and request_id in self._request_results:
                return self._request_results[request_id]
            result = self._submit_action_locked(payload)
            if request_id:
                self._request_results[request_id] = result
            return result

    def submit_player_action(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Accept only human-player actions from the public HTTP endpoint."""
        if payload.get("agent_id") != "player":
            raise ValueError("The /actions endpoint only accepts actions for player")
        if payload.get("action") == "move":
            raise ValueError("自由移动已暂停，位置由游戏阶段更新")
        if payload.get("action") in {"vote_exile", "assign_duty"}:
            raise ValueError("请通过营地的夜间投票面板操作")
        if payload.get("action") in {"choose_cooperate", "choose_betray", "form_team",
                                     "accept_trade", "propose_trade", "reject_trade"}:
            raise ValueError("请通过队伍搜集或报价面板执行该操作")
        return self.submit_action(payload)

    def _submit_action_locked(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._flow["phase"] in {self.PHASE_RESCUE, self.PHASE_ENDED}:
            raise PhaseError("ACTION_NOT_ALLOWED_IN_PHASE", "救援和结局阶段不能执行日常行动")
        agent_id = _required_string(payload, "agent_id")
        action = _required_string(payload, "action")
        if action in {"propose_trade", "accept_trade", "reject_trade"}:
            self._require_round1_chat_phase()
        if action in self._STAGE_ACTION_ROUNDS:
            self._require_phase(action, self._PHASES_BY_ROUND[self._STAGE_ACTION_ROUNDS[action]])
        elif self._flow["phase"] == self.PHASE_ROUND1_CHAT and action not in self._ROUND1_SAFE_ACTIONS:
            # Unknown actions still reach the existing validator for its stable error.
            known_actions = self._ROUND1_SAFE_ACTIONS | set(self._STAGE_ACTION_ROUNDS) | {
                "propose_trade", "accept_trade", "reject_trade", "promise", "listen_in",
            }
            if action in known_actions:
                raise PhaseError("ACTION_NOT_ALLOWED_IN_PHASE", "当前阶段不允许执行该行动")
        target_id = payload.get("target_id")
        if target_id is not None and not isinstance(target_id, str):
            raise ValueError("target_id must be a string or null")
        parameters = payload.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be an object")
        if action == "vote_exile":
            if self.world_api.exile_limit(len(self.world_api.alive_agents)) == 0:
                raise PhaseError("EXILE_UNAVAILABLE", "幸存者不足四人，已跳过流放")
            if self.world_api.day in self._exile_settled_days:
                raise ValueError("今天的流放投票已结束")
            parameters = {**parameters, "round_id": "bonfire"}
        step = PlanStep(
            action=action,
            target_id=target_id,
            purpose=str(payload.get("purpose", "player action")),
            parameters=parameters,
        )
        plan = Plan(agent_id=agent_id, goal_id="player_action", steps=[step])
        validation = self.validator.validate(
            plan, self.adapter.build_world_context(agent_id)
        )
        if not validation.is_valid:
            raise ValueError("Invalid action: " + "; ".join(validation.errors))
        result = self.adapter.execute_step(agent_id, step)
        registered_agents = set(self.adapter.integrated.system.list_agents())
        if agent_id in registered_agents:
            self.adapter.handle_event(result.event, [agent_id])
        else:
            # The human player belongs to Role1's authoritative world but is
            # intentionally not an autonomous Role2/Role3 agent.  Keep the
            # action public without trying to write AI state or memory for it.
            self.adapter.event_bus.emit(
                "game_event.handled", agent_id,
                {"event": result.event.to_dict(), "targets": []},
            )
        if agent_id in registered_agents and self.adapter.integrated.system.is_agent_active(agent_id):
            self.adapter.integrated.process_feedback(
                agent_id, self.adapter.build_world_context(agent_id)
            )
        return result.to_dict()

    def run_npc_turn(self, agent_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._require_phase("NPC 回合", self.PHASE_ROUND2_ENTRY)
            if not self.world_api.is_alive(agent_id):
                raise ValueError(f"Agent is not alive: {agent_id}")
            return [result.to_dict() for result in self.adapter.execute_decision(agent_id)]

    def run_all_npc_turns(self) -> dict[str, list[dict[str, Any]]]:
        """Run one decision cycle for every live NPC controlled by the runtime."""
        with self._lock:
            self._require_phase("NPC 回合", self.PHASE_ROUND2_ENTRY)
            results: dict[str, list[dict[str, Any]]] = {}
            destinations = ("fog", "square", "campfire", "residential")
            for index, agent_id in enumerate(self.agent_ids):
                if self.world_api.is_alive(agent_id):
                    turn_results = [
                        result.to_dict()
                        for result in self.adapter.execute_decision(agent_id)
                    ]
                    # A model may safely fall back to wait.  Add a visible
                    # patrol move so every NPC turn changes the live world.
                    if not any(item.get("action") == "move" for item in turn_results):
                        current = (self.world_api.get_position(agent_id) or {}).get("location_id")
                        destination = destinations[(index + self.world_api.world_state.global_step) % len(destinations)]
                        if destination == current:
                            destination = destinations[(index + self.world_api.world_state.global_step + 1) % len(destinations)]
                        movement = self.adapter.execute_step(agent_id, PlanStep(
                            action="move", target_id=destination,
                            purpose="NPC patrol after decision", parameters={},
                        ))
                        self.adapter.handle_event(movement.event, [agent_id])
                        turn_results.append(movement.to_dict())
                    results[agent_id] = turn_results
            return results

    # ============ Round 3 group chat ============
    def _round3_ensure_day(self) -> None:
        current_day = int(self._flow["day"])
        if self._round3_day is None or self._round3_day != current_day:
            self._reset_round3_state(current_day)

    def _round3_alive_agents(self) -> list[str]:
        return [aid for aid in ["player", *self.agent_ids] if self.world_api.is_alive(aid)]

    def _round3_agent_display_name(self, agent_id: str) -> str:
        if agent_id == "player":
            try:
                p = self._NPC_PROFILES.get("player") or {}
                nm = ((p.get("first_name") or "") + (p.get("last_name") or "")).strip()
                if nm:
                    return nm
            except Exception:
                pass
            try:
                return str(self.get_player_profile().get("name") or "玩家")
            except Exception:
                return "石仁磊"
        profile = self._NPC_PROFILES.get(agent_id)
        return npc_display_name(profile) if profile else agent_id

    def _round3_agents_in_team(self) -> set[str]:
        return set(self._team_membership(self._round3_teams))

    @staticmethod
    def _team_membership(teams):
        membership = {}
        team_ids = set()
        for team in teams:
            team_id, members = team.get("team_id"), team.get("members")
            if (not isinstance(team_id, str) or not team_id or team_id in team_ids
                    or not isinstance(members, list) or len(members) not in (2, 3)):
                raise ValueError("搜集队伍编号或人数无效")
            team_ids.add(team_id)
            for actor in members:
                if not isinstance(actor, str) or actor in membership:
                    raise ValueError("同一角色当天只能加入一支正式队伍")
                membership[actor] = team_id
        return membership

    def _round3_all_survivors_in_team(self) -> bool:
        return not self._round3_survivors_without_team()

    def _round3_survivors_without_team(self) -> list[str]:
        assigned = self._round3_agents_in_team()
        return [aid for aid in self._round3_alive_agents()
                if aid not in assigned and aid not in getattr(self, "_round3_skipped", set())]

    def _round3_complete_final_slot(self):
        remaining = len(self._round3_survivors_without_team())
        if (not self._round3_force_finalized and not self._round3_gather_completed
                and (remaining in (2, 3) or (remaining == 1 and self._round3_teams))):
            self.force_start_gather(allow_player_reassign=True)

    def _round3_next_msg_id(self) -> str:
        self._round3_msg_seq += 1
        return f"r3msg_{self._round3_msg_seq}"

    def _round3_append_message(self, *, sender_id: str, kind: str, content: str,
                                extra: dict[str, Any] | None = None) -> dict[str, Any]:
        import time as _time
        entry = {
            "id": self._round3_next_msg_id(),
            "day": int(self._flow["day"]),
            "sender_id": sender_id,
            "sender_name": self._round3_agent_display_name(sender_id),
            "content": content,
            "timestamp": _time.time(),
            "kind": kind,
        }
        if extra:
            entry.update(extra)
        self._round3_group_chat_messages.append(entry)
        self._archive_round3_message(entry)
        if len(self._round3_group_chat_messages) > 500:
            self._round3_group_chat_messages = self._round3_group_chat_messages[-500:]
        # 只统计大群里的"聊天"消息（不含 team_id 的 chat），系统消息和邀请卡不计
        if kind == "chat" and not (extra and extra.get("team_id")):
            self._round3_chat_msg_count += 1
        return entry

    def _archive_round3_message(self, entry):
        if entry["kind"] not in {"chat", "invite_dialogue"}:
            return
        participants = entry.get("visible_to")
        if entry.get("team_id"):
            team = next((team for team in self._round3_teams if team["team_id"] == entry["team_id"]), None)
            if team is None:
                return
            participants = team["members"]
        self._append_chat_log(
            kind="team_chat", npc_id=entry["sender_id"], npc_name=entry["sender_name"],
            location_id="square", payload={
                "day": entry["day"], "timestamp": entry["timestamp"], "round3_message_id": entry["id"],
                "participants": list(participants) if participants is not None else self._round3_alive_agents(),
                "visibility": "private" if participants is not None else "public",
                "messages": [{"speaker": entry["sender_name"], "content": entry["content"]}],
            },
        )

    def _round3_public_payload(self) -> dict[str, Any]:
        in_team = self._round3_agents_in_team()
        all_agents = [
            {"id": aid, "name": self._round3_agent_display_name(aid), "in_team": aid in in_team}
            for aid in self._round3_alive_agents()
        ]
        pending = []
        for invite_id, inv in self._round3_pending_invites.items():
            if inv.get("status") != "pending" and "player" not in [inv["inviter"], *inv["invitees"]]:
                continue
            pending.append({
                "invite_id": invite_id,
                "inviter": inv["inviter"],
                "inviter_name": self._round3_agent_display_name(inv["inviter"]),
                "invitees": list(inv["invitees"]),
                "invitee_names": [self._round3_agent_display_name(x) for x in inv["invitees"]],
                "accepted": sorted(inv["accepted"]),
                "declined": sorted(inv["declined"]),
                "size": inv["size"],
                "status": inv["status"],
                "reason": inv.get("reason"),
                "decision_sources": dict(inv.get("decision_sources", {})),
            })
        return {
            "ok": True,
            "day": int(self._flow["day"]),
            "messages": [{k: v for k, v in msg.items() if k != "inner_thought"}
                         for msg in self._round3_group_chat_messages
                          if not msg.get("visible_to") or "player" in msg["visible_to"]
                         if not msg.get("team_id") or any(
                             team["team_id"] == msg["team_id"] and "player" in team["members"]
                             for team in self._round3_teams
                         ) or msg.get("kind") != "chat"],
            "teams": [dict(t, members=list(t["members"])) for t in self._round3_teams],
            "pending_invites": [invite for invite in pending if invite["status"] == "pending"],
            "invitation_history": [invite for invite in pending if
                                   "player" in [invite["inviter"], *invite["invitees"]]][-20:],
            "game_instance_id": self._game_instance_id,
            "message_sequence": self._round3_msg_seq,
            "all_agents": all_agents,
            "player_in_team": "player" in in_team,
            "complete": self._round3_all_survivors_in_team(),
            "chat_msg_count": int(self._round3_chat_msg_count),
            "chat_msg_limit": int(self._ROUND3_MAX_CHAT_MSGS),
            "force_finalized": bool(self._round3_force_finalized),
            "skipped": sorted(list(getattr(self, "_round3_skipped", set()))),
            "skipped_names": [self._round3_agent_display_name(a) for a in sorted(list(getattr(self, "_round3_skipped", set())))],
            "gather_completed": bool(getattr(self, "_round3_gather_completed", False)),
            "gather_summary": json.loads(json.dumps(getattr(self, "_round3_gather_summary", None))),
        }

    def round3_group_chat_state(self) -> dict[str, Any]:
        with self._lock:
            self._require_phase("Round 3 群聊", self._PHASES_BY_ROUND[3])
            self._expire_team_invites()
            return self._round3_public_payload()

    def tick_gather_negotiation(self, game_instance_id=None, day=None) -> dict[str, Any]:
        with self._lock:
            self._require_team_context(game_instance_id, day)
            self._round3_complete_final_slot()
        self._round3_auto_tick()
        with self._lock:
            self._require_team_context(game_instance_id, day)
            return self._round3_public_payload()

    # ─────── Round 3 自发群聊 ───────
    def _round3_auto_tick(self) -> None:
        """前端轮询时被调；有冷却 & 随机跳过，避免刷屏或压 LLM。"""
        import time as _time
        with self._lock:
            # 全员组队完成后就不再自发
            if self._round3_all_survivors_in_team():
                return
            # 已经进入强制收尾状态：只处理未决邀请，不再自发说话/发邀请
            if self._round3_force_finalized or self._round3_gather_completed:
                return
            allow_chat = self._round3_chat_msg_count < self._ROUND3_MAX_CHAT_MSGS
            now = _time.time()
            do_bootstrap = not self._round3_bootstrap_done
            if not do_bootstrap:
                if now - self._round3_last_auto_ts < 5.0:
                    return
            self._round3_last_auto_ts = now
            self._round3_bootstrap_done = True
            instance, day = self._game_instance_id, self.world_api.day
        # 开局前两条破冰
        if do_bootstrap:
            if allow_chat:
                self._round3_spontaneous_speak(context=(instance, day))
            return
        # 后续 tick：70% 有个 NPC 自发说一句；40% 尝试发邀请；每次都处理未决邀请
        try:
            self._round3_process_npc_invite_responses()
        except Exception:
            pass
        if allow_chat and random.random() < 0.70:
            try:
                self._round3_spontaneous_speak(context=(instance, day))
            except Exception:
                pass
        if random.random() < 0.40:
            try:
                self._round3_maybe_npc_initiate_invite(force=True, game_instance_id=instance, day=day)
            except Exception:
                pass

    def _round3_spontaneous_speak(self, count=1, *, context=None):
        for _ in range(count):
            with self._lock:
                if context:
                    self._require_team_context(*context)
                if self._round3_gather_completed or self._round3_chat_msg_count >= self._ROUND3_MAX_CHAT_MSGS:
                    return
                free = [actor for actor in self.agent_ids if self.world_api.is_alive(actor)
                        and actor not in self._round3_agents_in_team()]
                if not free:
                    return
                instance, day = self._game_instance_id, self.world_api.day
            self._round3_dialogue(random.choice(free), "主动提出一个具体的组队条件或询问。",
                                  None, instance, day, timeout=8)

    def round3_send_message(self, content: str, team_id: str | None = None, *,
                            game_instance_id=None, day=None) -> dict[str, Any]:
        content = (content or "").strip()
        if not content:
            raise ValueError("message content must be non-empty")
        if len(content) > 500:
            raise ValueError("message too long")
        with self._lock:
            self._require_team_context(game_instance_id, day)
            instance, day = self._game_instance_id, self.world_api.day
            if self._round3_gather_completed or not self.world_api.is_alive("player"):
                raise ValueError("当前无法在组队频道发言")
            # 若指定 team_id：必须是玩家所在队伍
            if team_id:
                team = next((t for t in self._round3_teams if t["team_id"] == team_id and "player" in t["members"]), None)
                if not team:
                    raise ValueError("你不在这个队伍里，无法在队内群聊发言")
                self._round3_append_message(sender_id="player", kind="chat", content=content, extra={"team_id": team_id})
            else:
                self._round3_append_message(sender_id="player", kind="chat", content=content)
        if team_id:
            # 队内小群聊：所有 NPC 队友都回复一句关于合作/背叛信任的话
            self._round3_generate_team_reply(team_id=team_id, trigger_content=content, context=(instance, day))
        else:
            # 大群聊
            self._round3_generate_npc_reply(trigger_sender="player", trigger_content=content, context=(instance, day))
        with self._lock:
            self._require_team_context(instance, day)
            self._autosave_snapshot_quietly()
            return self._round3_public_payload()

    def _round3_generate_team_reply(self, team_id, trigger_content, *, context=None):
        with self._lock:
            instance, day = context or (self._game_instance_id, self.world_api.day)
            self._require_team_context(instance, day)
            team = next((team for team in self._round3_teams if team["team_id"] == team_id), None)
            if not team:
                return
            teammates = [actor for actor in team["members"] if actor != "player"]
        deadline = monotonic() + 23
        for actor in teammates:
            remaining = deadline - monotonic()
            if remaining < 1:
                break
            self._round3_dialogue(actor, trigger_content, team_id, instance, day, timeout=remaining)

    def _round3_generate_npc_reply(self, trigger_sender, trigger_content, *, context=None):
        with self._lock:
            instance, day = context or (self._game_instance_id, self.world_api.day)
            self._require_team_context(instance, day)
            candidates = [actor for actor in self._round3_survivors_without_team() if actor != "player"]
            if not candidates:
                return
            mentioned = self._dialogue_subjects(trigger_content, {
                actor: self._round3_agent_display_name(actor) for actor in candidates})
            speaker = mentioned[0] if mentioned else random.choice(candidates)
        self._round3_dialogue(speaker, trigger_content, None, instance, day)

    def _dead_npc_aliases(self) -> set[str]:
        return {
            alias for actor in self.agent_ids if not self.world_api.is_alive(actor)
            for alias in (actor, self._round3_agent_display_name(actor))
        }

    def _npc_role_prompt(self, actor: str) -> str:
        profile = self._NPC_PROFILES[actor]
        return (
            f"【角色设定】{npc_display_name(profile)}，{profile['age']}岁，{profile['role']}。\n"
            f"性格：{profile['innate']}。技能与做事方式：{profile['learned']}。\n"
            f"过去：{profile['backstory']}\n习惯：{profile['lifestyle']}。当前目标：{profile['currently']}。\n"
            f"说话特点：{profile.get('speech_style') or profile['innate']}\n"
            "按这个人的判断和口吻开口；设定是私下参考，不朗读设定，也不主动暴露隐秘动机。"
        )

    def _round3_dialogue(self, speaker, trigger, team_id, instance, day, *, timeout=23):
        with self._lock:
            self._require_team_context(instance, day)
            if self._round3_gather_completed or not self.world_api.is_alive(speaker):
                return
            channel = "队内商量合作、路线和分工" if team_id else "在白天广场交流组队计划"
            team = next((team for team in self._round3_teams if team["team_id"] == team_id), None)
            if team_id and (not team or speaker not in team["members"]):
                return
            if not team_id:
                free = self._round3_survivors_without_team()
                if speaker not in free or len(free) < 2:
                    return
                allowed = "、".join(self._round3_agent_display_name(actor) for actor in free if actor != speaker)
                channel += f"。只可对这些未组队的人发言：{allowed}。禁止点名名单之外的人"
            roster = tuple(team["members"]) if team else None
            name = self._round3_agent_display_name(speaker)
            dead_aliases = self._dead_npc_aliases()
            recent = self._round3_recent_dialogue(team_id)
            # The player message is supplied as the latest turn, not twice.
            if recent and recent[-1]["sender_id"] == "player" and recent[-1]["content"] == trigger:
                recent.pop()
            history = "\n".join(f'{line["sender_name"]}：{line["content"][:120]}' for line in recent[-6:])
            prior_replies = [line["content"] for line in recent if line["sender_id"] != "player"]
            memory = self._memory_prompt_block([speaker], query=trigger, excluded_mentions=dead_aliases)
            living = "、".join(self._round3_agent_display_name(actor) for actor in sorted(self.world_api.alive_agents))
            system = (f"{self._npc_role_prompt(speaker)}\n第{day}天，你正在{channel}。"
                      f"当前存活名单：{living}。不要提及名单外的人。"
                      "根据最近发言和你知道的事实，用一句中文直接回应。不要公开私人库存，不写内心或姓名标签。"
                      "用你自己的一个具体条件、顾虑或行动回应。不要照搬任何人的话，也不要用空泛的信任口号。"
                      "口头商量不会更改正式队伍。\n" + memory + "\n近期发言：\n" + history)
        try:
            spoken, _, _ = self._generate_dialogue(
                system, [], trigger, name, request_id=uuid4().hex, actor_id=speaker,
                phase="team_chat", deadline=monotonic() + timeout, other_replies=prior_replies,
            )
        except ChatValidationError:
            return
        with self._lock:
            self._require_team_context(instance, day)
            if self._round3_gather_completed or not self.world_api.is_alive(speaker):
                return
            if any(alias in spoken for alias in self._dead_npc_aliases()):
                return
            latest_replies = [line["content"] for line in self._round3_recent_dialogue(team_id)
                              if line["sender_id"] != "player"]
            if not validate_dialogue_reply(trigger, spoken, latest_replies)[0]:
                return
            if team_id and not any(team["team_id"] == team_id and tuple(team["members"]) == roster
                                   for team in self._round3_teams):
                return
            if not team_id:
                free = self._round3_survivors_without_team()
                if speaker not in free or len(free) < 2:
                    return
                blocked = {"player", *self.agent_ids} - set(free)
                if any(self._round3_agent_display_name(actor) in spoken or actor in spoken for actor in blocked):
                    return
            extra = {"team_id": team_id} if team_id else None
            self._round3_append_message(sender_id=speaker, kind="chat", content=spoken, extra=extra)
            self._autosave_snapshot_quietly()

    def _round3_recent_dialogue(self, team_id):
        dead_aliases = self._dead_npc_aliases()
        return [line for line in self._round3_group_chat_messages
                if line.get("team_id") == team_id and line["kind"] == "chat"
                and self.world_api.is_alive(line["sender_id"])
                and not any(alias in line["content"] for alias in dead_aliases)][-12:]

    def round3_invite(self, invitees: list[str], size: int | None = None,
                       inviter: str = "player", *, game_instance_id=None, day=None,
                       request_id=None, counter_to=None) -> dict[str, Any]:
        if not isinstance(invitees, list) or not invitees:
            raise ValueError("invitees must be a non-empty list")
        if not all(isinstance(x, str) for x in invitees):
            raise ValueError("invitees must be strings")
        unique_invitees = list(dict.fromkeys(invitees))
        if len(unique_invitees) != len(invitees):
            raise ValueError("不能重复选择同一名队友")
        if inviter in unique_invitees:
            raise ValueError("inviter cannot be in invitees list")
        team_size = len(unique_invitees) + 1
        if size is not None and int(size) != team_size:
            raise ValueError(f"size {size} does not match invitees+1 ({team_size})")
        if team_size not in (2, 3):
            raise ValueError("team size must be 2 or 3")
        with self._lock:
            self._require_team_context(game_instance_id, day)
            self._expire_team_invites()
            for prior in self._round3_pending_invites.values():
                if request_id and prior.get("request_id") == request_id and prior["inviter"] == inviter:
                    if set(prior["invitees"]) != set(unique_invitees):
                        raise ValueError("邀请编号已用于其他名单")
                    return self._round3_public_payload()
                if (prior["status"] == "pending" and prior["inviter"] == inviter
                        and set(prior["invitees"]) == set(unique_invitees)):
                    return self._round3_public_payload()
            if self._round3_force_finalized or self._round3_gather_completed:
                raise ValueError("队伍已经锁定，无法再发邀请")
            in_team = self._round3_agents_in_team()
            for aid in [inviter, *unique_invitees]:
                if aid not in {"player", *self.agent_ids}:
                    raise ValueError(f"unknown agent: {aid}")
                if not self.world_api.is_alive(aid):
                    raise ValueError(f"agent not alive: {aid}")
                if aid in in_team:
                    raise ValueError(f"agent already in team: {aid}")
            invite_id = f"inv_{uuid4().hex[:8]}"
            self._round3_pending_invites[invite_id] = {
                "invite_id": invite_id,
                "inviter": inviter,
                "invitees": unique_invitees,
                "accepted": set(),
                "declined": set(),
                "size": team_size,
                "status": "pending",
                "request_id": request_id,
                "expires_at": time() + 120,
                "counter_to": counter_to,
            }
            names = "、".join(self._round3_agent_display_name(x) for x in unique_invitees)
            content = f"{self._round3_agent_display_name(inviter)} 邀请 {names} 组队（{team_size}人）"
            self._round3_append_message(
                sender_id=inviter, kind="invite", content=content,
                extra={"invite_id": invite_id, "invitees": list(unique_invitees), "size": team_size},
            )
            self._autosave_snapshot_quietly()
        if counter_to is None:
            self._round3_process_npc_invite_responses(game_instance_id=game_instance_id, day=day)
        with self._lock:
            self._require_team_context(game_instance_id, day)
            return self._round3_public_payload()

    def _require_team_context(self, game_instance_id=None, day=None):
        self._validate_game_instance(game_instance_id)
        self._require_phase("组队协商", self._PHASES_BY_ROUND[3])
        if day is not None and (type(day) is not int or day != self.world_api.day):
            raise StaleGameSessionError("这条组队操作属于旧回合")
        self._round3_ensure_day()

    def _expire_team_invites(self):
        now = time()
        for invite in self._round3_pending_invites.values():
            deadline = invite.get("expires_at")
            if invite["status"] == "pending" and deadline is not None and deadline <= now:
                invite.update(status="cancelled", reason="邀请已过期")
                self._round3_append_message(sender_id="system", kind="system", content="一份组队邀请已过期。",
                    extra={"invite_id": invite["invite_id"], "visible_to": [invite["inviter"], *invite["invitees"]]})

    def round3_invite_respond(self, invite_id: str, agent_id: str, accept: bool, *,
                              game_instance_id=None, day=None) -> dict[str, Any]:
        with self._lock:
            self._require_team_context(game_instance_id, day)
            self._expire_team_invites()
            inv = self._round3_pending_invites.get(invite_id)
            if inv and agent_id in inv["accepted" if accept else "declined"]:
                return self._round3_public_payload()
            if inv is None or inv.get("status") != "pending":
                raise ValueError("invite not found or already resolved")
            if agent_id not in inv["invitees"]:
                raise ValueError("agent is not on invite list")
            if agent_id in inv["accepted"] or agent_id in inv["declined"]:
                raise ValueError("already responded")
            self._round3_apply_invite_response(invite_id, agent_id, accept)
            self._autosave_snapshot_quietly()
            return self._round3_public_payload()

    def round3_cancel_invite(self, invite_id, game_instance_id, day):
        with self._lock:
            self._require_team_context(game_instance_id, day)
            invite = self._round3_pending_invites.get(invite_id)
            if not invite or invite["inviter"] != "player":
                raise ValueError("只能取消自己发出的邀请")
            if invite["status"] == "pending":
                invite.update(status="cancelled", reason="发起者已撤回")
                self._round3_append_message(sender_id="system", kind="system",
                    content="玩家撤回了组队邀请。", extra={"invite_id": invite_id})
                self._autosave_snapshot_quietly()
            return self._round3_public_payload()

    def _round3_apply_invite_response(self, invite_id: str, agent_id: str, accept: bool) -> None:
        """Caller holds the lock."""
        inv = self._round3_pending_invites.get(invite_id)
        if inv is None or inv.get("status") != "pending":
            return
        name = self._round3_agent_display_name(agent_id)
        if not accept:
            inv["declined"].add(agent_id)
            inv["status"] = "cancelled"
            inv["reason"] = f"{name}拒绝了邀请"
            self._round3_append_message(
                sender_id=agent_id, kind="invite_reject",
                content=f"{name} 拒绝了这次组队邀请",
                extra={"invite_id": invite_id},
            )
            self._round3_append_message(
                sender_id="system", kind="system",
                content=f"{self._round3_agent_display_name(inv['inviter'])} 的邀请被否决",
                extra={"invite_id": invite_id},
            )
            return
        members = [inv["inviter"], *inv["invitees"]]
        if set(members) & self._round3_agents_in_team() or not all(map(self.world_api.is_alive, members)):
            inv.update(status="cancelled", reason="成员已入队或无法行动")
            return
        inv["accepted"].add(agent_id)
        if inv["accepted"] == set(inv["invitees"]):
            if not self._round3_finalize_team(invite_id):
                inv["accepted"].discard(agent_id)
                return
        self._round3_append_message(
            sender_id=agent_id, kind="invite_accept",
            content=f"{name} 接受了组队邀请",
            extra={"invite_id": invite_id},
        )
    def _round3_finalize_team(self, invite_id: str) -> bool:
        inv = self._round3_pending_invites.get(invite_id)
        if not inv or inv["status"] != "pending" or inv["accepted"] != set(inv["invitees"]):
            return False
        team_id = f"team_{uuid4().hex[:8]}"
        members = [inv["inviter"], *inv["invitees"]]
        team = {"team_id": team_id, "members": members, "formed_at": time()}
        checkpoint = deepcopy(self.world_api.export_snapshot())
        try:
            self._team_membership([*self._round3_teams, team])
            self._sync_gather_team(team)
        except Exception as exc:
            self.world_api.import_snapshot(checkpoint)
            inv.update(status="cancelled", reason="成队未获确认，请重新邀请")
            logging.getLogger("game.round3").warning("do_form_team failed: %s", exc)
            return False
        self._round3_teams.append(team)
        memory = self.adapter.integrated.planner.memory
        for actor in members:
            if actor == "player":
                continue
            allies = "、".join(self._round3_agent_display_name(other) for other in members if other != actor)
            memory.add(actor, f"第 {self.world_api.day} 天，我已接受与 {allies} 一起搜集的约定。",
                       tags=("promise", "team"), participants=members, importance=6,
                       metadata={"team_id": team_id, "day": self.world_api.day})
        inv["status"] = "formed"
        names = "、".join(self._round3_agent_display_name(x) for x in members)
        self._round3_append_message(
            sender_id="system", kind="system",
            content=f"{team_id} 已成立：{names}",
            extra={"invite_id": invite_id, "team_id": team_id, "members": list(members)},
        )
        # 把这些成员从其他 pending 邀请里删除
        for other_id, other in list(self._round3_pending_invites.items()):
            if other_id == invite_id or other.get("status") != "pending":
                continue
            if set(members).intersection([other["inviter"], *other["invitees"]]):
                other.update(status="cancelled", reason="有成员已加入其他队伍")
                self._round3_append_message(
                    sender_id="system", kind="system",
                    content=f"{self._round3_agent_display_name(other['inviter'])} 的邀请已自动作废（有人已入队）",
                    extra={"invite_id": other_id},
                )
        try:
            self._round3_complete_final_slot()
        except ValueError:
            logging.getLogger("game.team").warning("Automatic final team assignment failed", exc_info=True)
        return True

    def _oral_team_intent(self, actor_id, partner_id):
        if partner_id == "player":
            for entry in reversed(self._chat_log):
                if (entry["day"] == self.world_api.day and entry["kind"] == "player_npc"
                        and entry["npc_id"] == actor_id and type(entry.get("team_intent")) is bool):
                    return entry["team_intent"]
            return None
        for group in reversed(self._round2_conversation_groups):
            if group.get("day") != self.world_api.day:
                continue
            if (group.get("dialogue_source") == "model"
                    and {actor_id, partner_id}.issubset(group.get("participants", []))):
                name = group.get("participant_names", {}).get(actor_id)
                if any(line["speaker"] == name for line in self._round2_scoped_messages(group)):
                    return group.get("team_intent", {}).get(name)
        return None

    def _round3_process_npc_invite_responses(self, *, game_instance_id=None, day=None):
        with self._lock:
            self._require_team_context(game_instance_id, day)
            self._expire_team_invites()
            instance, day = self._game_instance_id, self.world_api.day
            if self._round3_force_finalized or self._round3_gather_completed:
                return
            tasks = [(iid, actor) for iid, invite in self._round3_pending_invites.items()
                     if invite["status"] == "pending" for actor in invite["invitees"]
                     if actor != "player" and actor not in invite["accepted"]
                     and (iid, actor) not in self._round3_deciding][:2]
            self._round3_deciding.update(tasks)
        deadline = monotonic() + 23
        try:
            for iid, actor in tasks:
                with self._lock:
                    self._require_team_context(instance, day)
                    self._expire_team_invites()
                    invite = self._round3_pending_invites[iid]
                    if invite["status"] != "pending":
                        continue
                    members = [invite["inviter"], *invite["invitees"]]
                    name = self._round3_agent_display_name(actor)
                    contacts = []
                    scores = []
                    relationships = self.adapter.integrated.system.get_state(actor).relationships
                    for other in members:
                        if other == actor:
                            continue
                        relation = relationships.get(other)
                        cooperation, betrayals = self._team_experience(actor, other)
                        intent = self._oral_team_intent(actor, other)
                        trust = relation.trust if relation else 0.5
                        affinity = relation.affinity if relation else 0.5
                        suspicion = relation.suspicion if relation else 0.0
                        score = trust + 0.25 * (affinity - 0.5) - 0.25 * suspicion
                        if intent is not None:
                            score += 0.2 if intent else -0.2
                        score += 0.10 * min(cooperation, 3) - 0.35 * min(betrayals, 3)
                        scores.append(score)
                        contacts.append({"id": other, "name": self._round3_agent_display_name(other), "trust": trust,
                                         "affinity": affinity, "suspicion": suspicion, "oral_intent": intent,
                                         "cooperations": cooperation, "betrayals_against_me": betrayals})
                    memory = self._memory_prompt_block([actor], query=" ".join(members) + " 合作 组队 自愿值班",
                                                       excluded_mentions=self._dead_npc_aliases())
                    persona = self._npc_role_prompt(actor)
                    allow_counter = invite.get("counter_to") is None and len(contacts) > 1
                accept = min(scores) + random.uniform(-0.15, 0.15) > 0.35
                source, spoken = "rules", ""
                counter = None
                repeat_betrayer = any(self._avoids_betrayer(actor, contact["id"]) for contact in contacts)
                if repeat_betrayer:
                    accept = False
                    source, spoken = "memory", "我被这份名单里的人背叛过不止一次，这次我不组队。"
                elif isinstance(self._chat_client._inner, LLMManager) and deadline - monotonic() > 1:
                    try:
                        counter_prompt = (
                            '也可返回 {"decision":"counter","partner":"原名单中另一人的ID","content":"提出双人组队的话"}。'
                            if allow_counter else ""
                        )
                        raw = self._chat_client.chat(build_chat_messages(
                            f"{persona}\n只谈当前邀请名单上的人。结合记忆决定是否参加白天搜集。"
                            "用自己的口吻说明一个具体理由或条件。"
                            '返回 JSON：{"decision":"accept 或 decline 或 hesitate","content":"一句实际说出口的话"}。\n'
                            + counter_prompt + memory, [], json.dumps(contacts, ensure_ascii=False)),
                            json_mode=True, temperature=0.5, timeout_seconds=deadline - monotonic())
                        data = self._parse_llm_json_object(raw)
                        decision = data.get("decision")
                        candidate = data.get("content")
                        if decision not in ("accept", "decline", "hesitate", "counter") or not isinstance(candidate, str):
                            raise ValueError("invalid invite decision")
                        candidate = strip_speaker_prefix(candidate, name)
                        valid, reason = validate_dialogue_reply("", candidate, [],
                            speaker_names=tuple(npc_display_name(profile) for profile in self._NPC_PROFILES.values()))
                        if not valid:
                            raise ValueError(reason)
                        if decision == "accept" and re.search(r"不愿|不想|拒绝|不加入", candidate):
                            raise ValueError("decision contradicted by reply")
                        if decision == "counter":
                            proposed = data.get("partner")
                            if not allow_counter or proposed not in [contact["id"] for contact in contacts]:
                                raise ValueError("invalid counter invitation")
                            counter = proposed
                        accept = {"accept": True, "decline": False, "hesitate": None, "counter": False}[decision]
                        source, spoken = "model", candidate
                    except Exception as exc:
                        logging.getLogger("game.team").info("invite decision fallback actor=%s error=%s", actor, type(exc).__name__)
                with self._lock:
                    self._require_team_context(instance, day)
                    invite = self._round3_pending_invites[iid]
                    if invite["status"] != "pending" or actor in invite["accepted"]:
                        continue
                    if accept is None:
                        invite.update(status="cancelled", reason=f"{name}暂未同意这份邀请")
                        self._round3_append_message(sender_id="system", kind="system", content=invite["reason"],
                            extra={"invite_id": iid, "visible_to": members})
                    else:
                        self._round3_apply_invite_response(iid, actor, accept)
                    if spoken and not any(alias in spoken for alias in self._dead_npc_aliases()):
                        self._round3_append_message(sender_id=actor, kind="invite_dialogue", content=spoken,
                            extra={"invite_id": iid, "decision_source": source,
                                   "visible_to": members})
                    invite.setdefault("decision_sources", {})[actor] = source
                    self._autosave_snapshot_quietly()
                if counter is not None:
                    try:
                        self.round3_invite([counter], inviter=actor, game_instance_id=instance, day=day, counter_to=iid)
                    except ValueError as exc:
                        logging.getLogger("game.team").info("counter invitation skipped: %s", exc)
        finally:
            with self._lock:
                if instance == self._game_instance_id and day == self.world_api.day:
                    self._round3_deciding.difference_update(tasks)

    def _round3_maybe_npc_initiate_invite(self, force: bool = False, *, game_instance_id=None, day=None) -> None:
        if not force and random.random() >= 0.10:
            return
        with self._lock:
            self._require_team_context(game_instance_id, day)
            instance, day = self._game_instance_id, self.world_api.day
            if self._round3_force_finalized or self._round3_gather_completed:
                return
            in_team = self._round3_agents_in_team()
            free_npcs = [a for a in self.agent_ids
                         if self.world_api.is_alive(a) and a not in in_team
                         and a not in self._round3_skipped]
            # 玩家是否可被邀请（存活、未组队、未跳过）
            player_free = (
                self.world_api.is_alive("player")
                and "player" not in in_team
                and "player" not in self._round3_skipped
            )
            if len(free_npcs) < 1:
                return
            if len(free_npcs) < 2 and not player_free:
                return
            inviter = random.choice(free_npcs)
            player_free = player_free and not self._avoids_betrayer(inviter, "player")
            others = [a for a in free_npcs if a != inviter]
            if player_free:
                others.append("player")
            others = [actor for actor in others if not self._avoids_betrayer(inviter, actor)]
            ranked = self._round2_rank_partners(inviter, [o for o in others if o != "player"]) or []
            intent_order = {True: 0, None: 1, False: 2}
            ranked.sort(key=lambda partner: intent_order[self._oral_team_intent(inviter, partner)])
            # 让玩家有 40% 概率被列入 invitee 首位（不完全交给 rank）
            if player_free and random.random() < 0.40:
                ranked = ["player"] + [x for x in ranked if x != "player"]
            elif player_free:
                # 剩余 60% 情况按随机顺序加入尾部
                if "player" not in ranked:
                    ranked.append("player")
            if not ranked:
                ranked = others
            size = 3 if len(ranked) >= 2 and random.random() < 0.4 else 2
            invitees = ranked[: size - 1]
            if not invitees:
                return
            candidate_info = []
            relationships = self.adapter.integrated.system.get_state(inviter).relationships
            for actor in ranked:
                relation = relationships.get(actor)
                cooperation, betrayals = self._team_experience(inviter, actor)
                candidate_info.append({"id": actor, "name": self._round3_agent_display_name(actor),
                    "trust": relation.trust if relation else None, "affinity": relation.affinity if relation else None,
                    "suspicion": relation.suspicion if relation else None,
                    "cooperations": cooperation, "betrayals_against_me": betrayals,
                    "their_oral_intent": self._oral_team_intent(actor, inviter) if actor != "player" else None,
                    "my_oral_intent": self._oral_team_intent(inviter, actor)})
            persona = self._npc_role_prompt(inviter)
            memory = self._memory_prompt_block([inviter], query="组队 合作 搜集")
        if isinstance(self._chat_client._inner, LLMManager):
            try:
                system = (f"{persona}\n在白天正式邀请一到两名候选者一起搜集。根据关系、口头约定和记忆选择。"
                          '只输出 JSON 对象 {"partners":["候选人ID"]}。暂不邀请则返回空数组。\n' + memory)
                raw = self._chat_client.chat(build_chat_messages(system, [], json.dumps(candidate_info, ensure_ascii=False)),
                                             json_mode=True, temperature=0.55, timeout_seconds=10)
                partners = self._parse_llm_json_object(raw).get("partners")
                if (not isinstance(partners, list) or len(partners) > 2
                        or any(not isinstance(actor, str) or actor not in ranked for actor in partners)
                        or len(set(partners)) != len(partners)):
                    raise ValueError("invalid NPC partner choice")
                if not partners:
                    return
                invitees, size = partners, len(partners) + 1
            except Exception as exc:
                logging.getLogger("game.team").info("partner selection fallback actor=%s error=%s", inviter, type(exc).__name__)
        try:
            if player_free and "player" not in invitees and len(free_npcs) <= len(invitees) + 1:
                invitees, size = ["player"], 2
            self.round3_invite(invitees, size=size, inviter=inviter, game_instance_id=instance, day=day)
        except Exception as exc:
            logging.getLogger("game.round3").debug("npc initiate invite failed: %s", exc)

    def _round3_force_settle_remaining(self, *, allow_player_reassign=False) -> None:
        with self._lock:
            if self._round3_gather_completed or self._round3_force_finalized:
                return
            original = self._round3_teams
            planned, leftover = self._plan_gather_roster(allow_player_reassign=allow_player_reassign)
            updated = [team for team in planned if team not in original]
            checkpoint = deepcopy(self.world_api.export_snapshot())
            try:
                for team in updated:
                    self._sync_gather_team(team)
            except Exception:
                self.world_api.import_snapshot(checkpoint)
                raise
            self._round3_teams = planned
            self._round3_skipped = set(leftover)
            for team in updated:
                names = "、".join(self._round3_agent_display_name(actor) for actor in team["members"])
                self._round3_append_message(sender_id="system", kind="system", content=f"补队名单：{names}")
            for invite in self._round3_pending_invites.values():
                if invite["status"] == "pending":
                    invite.update(status="cancelled", reason="协商已结束，系统补齐队伍")

    def _plan_gather_roster(self, *, allow_player_reassign):
        planned = deepcopy(self._round3_teams)
        occupied = self._team_membership(planned)
        leftover = [actor for actor in self._round3_alive_agents() if actor not in occupied]
        if len(leftover) == 1 and planned:
            adjustable = sorted(
                (team for team in planned if "player" not in team["members"] or allow_player_reassign),
                key=lambda team: ("player" in team["members"], len(team["members"])),
            )
            if not adjustable:
                raise ValueError("补队需要调整你的队伍，请确认后再执行")
            team = adjustable[0]
            if len(team["members"]) == 2:
                team["members"].append(leftover.pop())
                team["team_id"] = f"team_{uuid4().hex[:8]}"
            else:
                planned.remove(team)
                leftover.extend(team["members"])
        while len(leftover) >= 2:
            size = 3 if len(leftover) in {3, 5} else 2
            anchor = leftover[0]
            def conflict(partners):
                members = (anchor, *partners)
                return sum(self._avoids_betrayer(observer, other)
                           for observer in members if observer != "player"
                           for other in members if other != observer)
            partners = min(combinations(leftover[1:], size - 1), key=conflict)
            members = [anchor, *partners]
            planned.append({"team_id": f"team_{uuid4().hex[:8]}", "members": members, "formed_at": 0})
            leftover = [actor for actor in leftover if actor not in members]
        self._team_membership(planned)
        return planned, leftover

    def _sync_gather_team(self, team):
        leader, *partners = team["members"]
        result = self.world_api.do_form_team(leader, partners[0], team["team_id"],
                                             team_size=len(team["members"]), members=partners)
        if not result.success:
            raise ValueError(result.reason)


    def start_gather(self, target_id: str, player_choice: str, betray_target: str | None = None,
                     game_instance_id: str | None = None, *, day=None, request_id=None) -> dict[str, Any]:
        if player_choice not in {"cooperate", "betray"}:
            raise ValueError("请选择合作或背叛")
        with self._lock:
            self._require_team_context(game_instance_id, day)
            key = f"gather:{self.world_api.day}:{request_id}" if request_id else None
            command = [target_id, player_choice, betray_target]
            if key and key in self._request_results:
                saved = self._request_results[key]
                if saved["command"] != command:
                    raise ValueError("请求编号已用于另一项搜集选择")
                return saved["result"]
            if self._round3_gather_completed:
                raise ValueError("本回合已经完成过搜集，合作和背叛合计只能选择一次")
            if self._round3_survivors_without_team():
                raise ValueError("全员组队后才能开始搜集")
            team = next((t for t in self._round3_teams if "player" in t["members"]), None)
            allowed_targets = {team["team_id"]} if team else set()
            if team and day is None:
                allowed_targets.update(set(team["members"]) - {"player"})
            if target_id not in allowed_targets:
                raise ValueError("请选择玩家所在的队伍")
            if betray_target is not None and betray_target not in set(team["members"]) - {"player"}:
                raise ValueError("背叛目标必须是你的队友")
            summary, results = self._settle_confirmed_teams(player_choice, betray_target)
            result = {"summary": summary, "steps": results}
            if key:
                self._request_results[key] = {"command": command, "result": result}
            self._autosave_snapshot_quietly()
            return result

    def _settle_confirmed_teams(self, player_choice=None, betray_target=None):
        self._team_membership(self._round3_teams)
        world = deepcopy(self.world_api.export_snapshot())
        memory = self.adapter.integrated.planner.memory
        history = memory.export_snapshot()
        try:
            result = self._apply_team_gather(player_choice, betray_target)
        except Exception:
            self.world_api.import_snapshot(world)
            memory.restore_snapshot(history)
            raise
        self._round3_gather_completed = True
        self._round3_gather_summary = result[0]
        self._route_new_world_events()
        if player_choice is None:
            self._autosave_snapshot_quietly()
        return result

    def _apply_team_gather(self, player_choice, betray_target):
        summary = None
        visible_results = []
        if self.world_api.is_night():
            raise ValueError("夜间禁止搜集")
        seen = set()
        for team in self._round3_teams:
            members = team["members"]
            if (len(members) not in {2, 3} or len(set(members)) != len(members)
                    or seen.intersection(members)
                    or not all(self.world_api.is_alive(actor) for actor in members)):
                raise ValueError("搜集队必须包含两到三名存活者")
            seen.update(members)
        for team in self._round3_teams:
            members = team["members"]
            choices, targets = [], {}
            for actor in members:
                partners = [member for member in members if member != actor]
                if actor == "player":
                    choice = player_choice or "cooperate"
                    target = betray_target or partners[0]
                else:
                    ranked = self._round2_rank_partners(actor, partners)
                    target = max(reversed(ranked), key=lambda partner: self._team_experience(actor, partner)[1])
                    choice = self._npc_gather_choice(actor, target)
                choices.append((actor, choice))
                if choice == "betray":
                    targets[actor] = target
            for actor in members:
                self.world_api.set_position(actor, 0, 0, "fog")
            before = dict(self.world_api.get_private_inventory("player")) if "player" in members else None
            results = self.world_api.do_gather_settle_direct(choices, len(members), betray_targets=targets)
            if len(results) != len(members) or any(not result.success for result in results):
                raise ValueError("一支队伍搜集失败，请重试")
            memory = self.adapter.integrated.planner.memory
            decisions = dict(choices)
            for result in results:
                if result.agent_id == "player":
                    continue
                partners = [actor for actor in members if actor != result.agent_id]
                partner_names = "、".join(self._round3_agent_display_name(actor) for actor in partners)
                outcomes = {"victim_of_alliance": "遭到合谋背叛", "cheated": "遭到队友独吞", "cooperate": "完成合作"}
                outcome = outcomes.get(result.details["status"], "完成搜集")
                betrayers = [actor for actor in partners if targets.get(actor) == result.agent_id]
                cooperators = [actor for actor in partners
                               if decisions[actor] == decisions[result.agent_id] == "cooperate"]
                if betrayers:
                    offenders = "、".join(self._round3_agent_display_name(actor) for actor in betrayers)
                    outcome += f"。{offenders}选择背叛我"
                if cooperators:
                    allies = "、".join(self._round3_agent_display_name(actor) for actor in cooperators)
                    outcome += f"。{allies}和我都选择了合作"
                memory.add(
                    result.agent_id, f"第 {self.world_api.day} 天与 {partner_names} 搜集，{outcome}。",
                    tags=("team_result",), importance=7, participants=members,
                    metadata={"betrayers": betrayers, "cooperators": cooperators,
                              "team_id": team["team_id"], "day": self.world_api.day},
                )
            if before is not None:
                after = self.world_api.get_private_inventory("player")
                summary = {
                    "team_id": team["team_id"],
                    "player_choice": player_choice or "cooperate",
                    "members": [{"id": actor, "name": self._round3_agent_display_name(actor), "choice": choice}
                                for actor, choice in choices],
                    "player": {"id": "player", "before": before, "after": after,
                               "delta": {key: after[key] - before[key] for key in ("food", "water")}},
                }
                visible_results = [r.to_dict() for r in results if r.agent_id == "player"]
        return summary, visible_results


    # ─────── Round 4 记录：把 Round 3 的合作/背叛结果留下，供 Round 4 群聊爆料 ───────
    def _record_gather_history(self, summary: dict) -> None:
        with self._lock:
            if not hasattr(self, "_gather_history") or self._gather_history is None:
                self._gather_history = []
            self._gather_history.append(summary)
            if len(self._gather_history) > 40:
                self._gather_history = self._gather_history[-40:]

    def round4_npc_speak(self, recent_messages: list[dict] | None = None,
                         game_instance_id: str | None = None) -> dict:
        """让一个存活 NPC 在 Round 4 篝火群聊里自发说一句（有目的，有爆料）。
        recent_messages is accepted for compatibility. The server owns the transcript.
        返回 {ok, speaker_id, speaker_name, content}."""
        with self._lock:
            self._validate_game_instance(game_instance_id)
            self._require_phase("篝火讨论", self._PHASES_BY_ROUND[4])
            instance, day = self._game_instance_id, self.world_api.day
            recent = self._game_progress["round4"]["group_messages"][-8:]
            duty_only = self.night_status()["exile"] is not None
        alive = [aid for aid in self.agent_ids if self.world_api.is_alive(aid)]
        if not alive:
            return {"ok": False, "error": "no NPC alive"}
        speaker = random.choice(alive)
        name = self._round3_agent_display_name(speaker)
        history_txt = "\n".join(f"{m.get('speaker','?')}: {m.get('content','')}" for m in recent[-6:]) or "（篝火刚点起，还没人开口）"
        alive_names = "、".join(self._round3_agent_display_name(a) for a in ["player"] + alive if a != speaker)
        system = (
            f"{self._npc_role_prompt(speaker)}\n"
            f"现在是第 {day} 天晚上，白天搜集早已结束，迷雾区已关闭。"
            + ("现在只讨论今晚谁值班、为何适合或是否愿意值班。" if duty_only
               else "现在只讨论是否流放、要不要支持某人、或今晚谁适合值班。")
            + "白天经历只作为评价某人的依据，不提出下一次搜集、路线或组队安排。"
            "还活着的其他人：" + alive_names + "。\n"
            "只能引用自己的经历或公开听到的说法。\n"
            + self._memory_prompt_block([speaker], query="流放 值班 亲历背叛", night_only=True) + "\n"
            "优先回应最近的提名、质疑或值班表态。输出一句与当前夜间议题有关的中文（15-50 字），自然口语化，别自我介绍，别说自己是 AI，"
            "别用 markdown/JSON。"
        )
        user = f"最近群聊（最新在下面）：\n{history_txt}\n\n请以 {name} 的身份说一句，目的明确。"
        try:
            spoken, _, _ = self._generate_dialogue(system, [], user, name,
                request_id=uuid4().hex, actor_id=speaker, phase="campfire",
                deadline=monotonic() + 12, other_replies=[str(line.get("content", "")) for line in recent[-6:]],
                duty_only=duty_only)
        except ChatValidationError:
            return {"ok": False}
        if not self._is_night_discussion(spoken, duty_only=duty_only):
            return {"ok": False}
        with self._lock:
            self._validate_game_instance(instance)
            self._require_phase("篝火讨论", self._PHASES_BY_ROUND[4])
            if (day != self.world_api.day or not self.world_api.is_alive(speaker)
                    or duty_only != (self.night_status()["exile"] is not None)
                    or recent != self._game_progress["round4"]["group_messages"][-8:]):
                return {"ok": False}
            self._append_campfire_line(name, spoken)
            self._append_chat_log(kind="campfire", npc_id=speaker, npc_name=name, location_id="campfire",
                                  payload={"npc_reply": spoken, "participants": sorted(self.world_api.alive_agents)})
            self._autosave_snapshot_quietly()
            return {"ok": True, "speaker_id": speaker, "speaker_name": name, "content": spoken,
                    "history": list(self._game_progress["round4"]["group_messages"])}

    def _append_campfire_line(self, speaker, content):
        progress = self._game_progress["round4"]
        progress["day"] = self.world_api.day
        progress["group_messages"] = [*progress["group_messages"], {"speaker": speaker, "content": content}][-100:]

    @staticmethod
    def _mentions_gather_plan(spoken):
        plan = r"组队|结伴|找队友|搜集|收集|采集|进雾|进迷雾|探险|找物资|找食物|找水"
        intent = r"明早|明天|今晚|打算|计划|准备|可以|需要|建议|想要|再去|要去|去找|招募|谁愿意|要不要|得去"
        return bool(re.search(
            rf"(?:{intent})[^。！？；]{{0,18}}(?:{plan})"
            rf"|(?:跟我|和我|咱们|我们)(?:一起)?(?:去)?(?:{plan})"
            rf"|(?:{plan})[^。！？；]{{0,12}}(?:怎么分工|去哪|安排谁|去哪里)",
            spoken,
        ))

    @classmethod
    def _is_night_discussion(cls, spoken, *, duty_only=False):
        topic = r"值班|守夜|站岗|轮班|放哨"
        if not duty_only:
            topic += r"|流放|放逐|投票|弃权|提名|赶走"
        return bool(re.search(topic, spoken)) and not cls._mentions_gather_plan(spoken)

    @staticmethod
    def _player_is_exile_subject(message):
        exile = r"(?:流放|放逐|赶出营地|逐出营地)"
        return bool(re.search(r"(?:把我|将我).{0,8}" + exile + "|" + exile + r"我(?:[吧了啊嘛。！!？?，,]|$)", message))

    def campfire_reply(self, message, game_instance_id):
        with self._lock:
            self._validate_game_instance(game_instance_id)
            self._require_phase("篝火讨论", self._PHASES_BY_ROUND[4])
            if not self.world_api.is_alive("player") or not message.strip() or len(message) > 500:
                raise ValueError("当前无法发言，或发言超过 500 字")
            day = self.world_api.day
            alive = [actor for actor in self.agent_ids if self.world_api.is_alive(actor)]
            if not alive:
                raise ValueError("没有可回应的幸存者")
            recent = self._game_progress["round4"]["group_messages"][-6:]
            duty_only = self.night_status()["exile"] is not None
            exile_question = not duty_only and bool(re.search(r"流放|放逐|赶出营地|逐出营地", message))
            people = {actor: self._round3_agent_display_name(actor) for actor in alive}
            subjects = self._dialogue_subjects(message, people)
            quiet = sorted(alive, key=lambda actor: sum(line["speaker"] == people[actor] for line in recent))
            speakers = list(dict.fromkeys([*subjects, *quiet]))[:3]
            instance = self._game_instance_id
            self._append_campfire_line("玩家", message)
            self._autosave_snapshot_quietly()
        lines = [{"speaker": "玩家", "content": message}]
        deadline = monotonic() + 24
        for index, speaker in enumerate(speakers):
            remaining = deadline - monotonic()
            if remaining < 1:
                break
            spoken, volunteer = self._generate_campfire_reply(
                speaker, people, message, day, duty_only, exile_question,
                [*recent, *lines[1:]], min(deadline, monotonic() + remaining / (len(speakers) - index)),
            )
            if spoken:
                lines.append({"speaker": people[speaker], "content": spoken,
                              "actor": speaker, "volunteer": volunteer})
        with self._lock:
            self._validate_game_instance(instance)
            self._require_phase("篝火讨论", self._PHASES_BY_ROUND[4])
            if day != self.world_api.day:
                raise StaleGameSessionError("篝火讨论已更新，请重试")
            if duty_only != (self.night_status()["exile"] is not None):
                raise StaleGameSessionError("流放投票已结束，请在值班讨论中重新发言")
            progress = self._game_progress["round4"]
            replies = [line for line in lines[1:] if self.world_api.is_alive(line["actor"])]
            for index, line in enumerate(replies):
                actor, name, spoken, volunteer = line["actor"], line["speaker"], line["content"], line["volunteer"]
                self._append_campfire_line(name, spoken)
                if volunteer is not None and self.night_status()["duty"] is None:
                    volunteers = [candidate for candidate in progress["volunteers"] if candidate != actor]
                    if volunteer:
                        volunteers.append(actor)
                    progress["volunteers"] = volunteers
                self._append_chat_log(kind="campfire", npc_id=actor, npc_name=name, location_id="campfire",
                    payload={"npc_reply": spoken, "player_message": message if index == 0 else "",
                             "visibility": "public", "participants": ["player", *alive]})
            if not replies:
                self._append_chat_log(kind="campfire", npc_id=None, npc_name="", location_id="campfire",
                    payload={"npc_reply": "", "player_message": message, "visibility": "public",
                             "participants": ["player", *alive]})
            public_lines = [lines[0], *({"speaker": line["speaker"], "content": line["content"]} for line in replies)]
            event = self.adapter.event_from_player_action("campfire_dialogue", actor_id="player", location_id="campfire",
                payload={"day": day, "messages": public_lines, "visibility": "public",
                         "participants": ["player", *alive], "memory_recipient_ids": alive,
                         "description": f"第{day}天篝火。" + "。".join(
                             f'{line["speaker"]}：{line["content"]}' for line in public_lines)})
            self.adapter.handle_event(event, alive)
            self._autosave_snapshot_quietly()
            return {"messages": public_lines, "history": list(progress["group_messages"]),
                    "volunteers": list(progress["volunteers"]), "reply_unavailable": not replies}

    def _generate_campfire_reply(self, speaker, people, message, day, duty_only, exile_question, recent, deadline):
        name = people[speaker]
        persona = self._npc_role_prompt(speaker)
        memory = self._memory_prompt_block([speaker], query="流放 值班 亲历背叛", night_only=True)
        history = "\n".join(f'{line["speaker"]}：{line["content"][:120]}' for line in recent)
        player_is_target = exile_question and self._player_is_exile_subject(message)
        accusation = bool(re.search(r"背叛|独吞|抢走|骗走|出卖|偷了|偷走", message))
        subjects = self._dialogue_subjects(message, people)
        subject_names = [people[actor] for actor in subjects]
        personally_addressed = speaker in subjects
        system = (
            f"{persona}\n第{day}天晚间篝火公开讨论。"
            + ("流放已经结束，只讨论夜间值班。" if duty_only else
               "玩家在说流放，你必须直接回应流放，说明赞成、反对或为什么还要听证据。" if exile_question else
               "公开发言只讨论流放和夜间值班。")
            + "搜集已经结束。白天的事只能作为已经发生的证词。不要邀请组队、定路线或安排未来搜集。"
            "只引用自己的亲历或听到的公开说法，不编造其他小队的经历。"
            "直接回应玩家最新发言，给出你自己的判断和理由。"
            "如果已有其他人发言，可以赞成、反驳或补充，要给出你自己的理由，别重复他们。"
            "用第一人称说一句中文，不公开你的私人库存和内心，不用自己的名字称呼自己。"
        )
        if player_is_target:
            system += ("这句话里被提议流放的是玩家。你现在面对玩家说话，用「你」指玩家，"
                       "用「我」表达你的立场。不要把玩家的挑衅当作你自己的提议。")
        if accusation:
            system += ("玩家正在报告一件事。先回应这项指控，可以追问经过、要求证据、辩解或说出亲历。"
                       "把指控当作玩家的说法，不能当成已证实的事实。"
                       "即使流放已经结束，也先回应指控，再讨论它与值班的关系。")
            if subject_names:
                system += f"这条指控涉及{'、'.join(subject_names)}。"
        if personally_addressed:
            system += (f"玩家说到的「{name}」就是你。涉及你的行为或是否由你值班时，"
                       "请用「我」回答，站在自己的立场说话。")
            if accusation:
                system += "你可以解释、反驳、追问或在有亲历依据时承认。玩家的指控本身不能证明你做过这件事。"
        if exile_question:
            system += '只输出一个 JSON 对象，格式为 {"content":"你的发言"}。'
        else:
            system += ("只输出 JSON，content 是台词；仅在明确报名或撤回值班时，"
                       "分别用 volunteer: true 或 false 表态。")
        system += f"\n你的记忆仅供自己参考：\n{memory}\n最近公开讨论：\n{history}"
        spoken, volunteer = "", None
        for attempt in range(2):
            remaining = deadline - monotonic()
            if remaining < 1:
                break
            prompt = system
            if attempt:
                prompt += "\n上一条没有通过校验。直接回答玩家最新一句，只输出指定格式的 JSON。"
                if personally_addressed:
                    prompt += f"用「我」回答涉及你本人的事。不要把「{name}」写成第三人。"
            try:
                raw = self._chat_client.chat(build_chat_messages(prompt, [], message), json_mode=True,
                                             temperature=0.5, timeout_seconds=remaining)
                data = self._parse_llm_json_object(raw)
                reply = strip_speaker_prefix(str(data.get("content") or ""), name)
                valid, reason = validate_dialogue_reply(message, reply,
                    [line["content"] for line in recent if line["speaker"] != "玩家"],
                    speaker_names=tuple(people.values()))
                if not valid:
                    raise ValueError(reason)
                if personally_addressed and (name in reply or (accusation and "我" not in reply)):
                    raise ValueError("wrong_speaker_perspective")
                if player_is_target and re.search(
                    r"(?:流放|放逐|赶走|逐出营地)(?:了)?\s*(?:自己|我(?:自己|[吧了啊嘛。！!？?，,]|$))"
                    r"|我(?:自己)?(?:不|也不)?(?:会|愿意|要|该|能|想|应当)?被(?:流放|放逐|赶走|逐出营地)",
                    reply,
                ):
                    raise ValueError("wrong_exile_subject")
                addresses_accusation = accusation and bool(re.search(
                    r"背叛|独吞|抢走|骗走|出卖|偷|证据|谁看见|亲眼|经过|指控|冤枉|怎么回事|说清楚"
                    r"|听听.{0,10}怎么说|气话|提名你|流放你", reply))
                if accusation and not addresses_accusation:
                    raise ValueError("missed_player_accusation")
                if (self._mentions_gather_plan(reply)
                    or (duty_only and re.search(r"(?:提议|支持|应该|同意).{0,6}(?:流放|放逐)", reply))
                    or (not addresses_accusation and not self._is_night_discussion(reply, duty_only=duty_only))) or (
                    exile_question and not re.search(r"流放|放逐|赶走|逐出|提名", reply)
                ):
                    raise ValueError("off_topic_night_dialogue")
                stance = None if exile_question else data.get("volunteer")
                if stance is not None and type(stance) is not bool:
                    raise ValueError("invalid_volunteer_response")
                if re.search(r"(?:不愿|不想|不能|不会|拒绝|无法|不去).{0,10}(?:值班|守夜)", reply):
                    stance = False
                spoken, volunteer = reply, None if exile_question else stance
                break
            except ValueError as exc:
                logging.getLogger("game.chat").info("campfire rejected actor=%s reason=%s", speaker, exc)
            except Exception as exc:
                logging.getLogger("game.chat").warning("campfire actor=%s error=%s", speaker, exc)
                break
        return spoken, volunteer

    def campfire_duty_ballot(self, player_vote, game_instance_id, day):
        with self._lock:
            key = self._night_request_key("duty", day, game_instance_id)
            if key in self._request_results:
                return deepcopy(self._request_results[key])
            self._require_phase("值班投票", self._PHASES_BY_ROUND[4])
            if self.night_status()["exile"] is None:
                raise ValueError("请先完成流放投票或提交弃权")
            alive = sorted(self.world_api.alive_agents)
            if len(alive) < SHIFT_COUNT or "player" not in alive:
                raise ValueError("当前无法进行值班投票")
            if player_vote not in alive:
                raise ValueError("请选择一名存活的值班候选人")
            progress = self._game_progress["round4"]
            ballots = [{"voter": "player", "target": player_vote}]
            for voter in alive:
                if voter == "player":
                    continue
                target = self._npc_duty_vote(voter, alive, progress["volunteers"])
                ballots.append({"voter": voter, "target": target})
            volunteers = [ballot["voter"] for ballot in ballots if ballot["voter"] == ballot["target"]]
            candidates = [actor for actor in alive if actor not in volunteers]
            votes = {actor: sum(ballot["target"] == actor for ballot in ballots) for actor in alive}
            if len(volunteers) > SHIFT_COUNT:
                duty = random.sample(volunteers, SHIFT_COUNT)
            else:
                random.shuffle(candidates)
                candidates.sort(key=votes.__getitem__, reverse=True)
                duty = [*volunteers, *candidates[:SHIFT_COUNT - len(volunteers)]]
            progress.update(duty=duty, duty_ready=True, duty_vote_results=votes,
                            duty_vote_open=False, player_duty_vote=player_vote,
                            volunteers=volunteers, player_volunteer=player_vote == "player")
            result = {"duty": duty, "votes": votes, "ballots": ballots, "volunteers": volunteers}
            self._remember_ballots("duty", ballots)
            self._request_results[key] = result
            self._autosave_snapshot_quietly()
            return deepcopy(result)

    def _npc_duty_vote(self, voter, alive, stated_volunteers):
        if voter in stated_volunteers:
            return voter
        stock = self.world_api.get_private_inventory(voter)
        if stock["food"] >= 2 and stock["water"] >= 2 and random.random() < 0.25:
            return voter
        return self._choose_night_vote_target(voter, [actor for actor in alive if actor != voter], duty=True)

    def invite_companion_move(self, target_id: str, destination: str) -> list[dict[str, Any]]:
        """Invite one NPC to travel with the player to a legal island zone."""
        with self._lock:
            self._require_phase("邀请同行", self._PHASES_BY_ROUND[3])
            if target_id not in self.agent_ids:
                raise ValueError("Choose an AI-controlled NPC as companion")
            if not self.world_api.is_alive("player") or not self.world_api.is_alive(target_id):
                raise ValueError("Both participants must be alive")
            # 位置门槛已移除：无论各自在何处，均可发起同行邀请
            player_move = self.adapter.execute_step("player", PlanStep(
                action="move", target_id=destination, purpose="travel with invited companion", parameters={},
            ))
            if not player_move.success:
                raise ValueError(player_move.reason)
            self._record_action_event(player_move, "player")
            npc_move = self.adapter.execute_step(target_id, PlanStep(
                action="move", target_id=destination, purpose="accept player travel invitation", parameters={},
            ))
            self._record_action_event(npc_move, target_id)
            reply = self.adapter.event_from_player_action(
                "travel_response", actor_id=target_id, target_id="player", location_id=destination,
                payload={"success": True, "reply": "接受了你的同行邀请，与你一起前往目的地。"},
            )
            self.adapter.handle_event(reply, [target_id])
            return [player_move.to_dict(), npc_move.to_dict(), reply.to_dict()]

    def _npc_gather_choice(self, agent_id: str, target_id: str = "player") -> str:
        state = self.adapter.integrated.system.get_state(agent_id)
        relationship = state.relationships.get(target_id)
        trust = relationship.trust if relationship else 0.5
        suspicion = relationship.suspicion if relationship else 0.0
        fear = state.emotions.get("fear", 0.0)
        cooperation, betrayals = self._team_experience(agent_id, target_id)
        threshold = self.NPC_BETRAYAL_THRESHOLDS.get(agent_id, 0.18)
        threshold += (0.5 - trust) * 0.25 + suspicion * 0.2 + fear * 0.10
        threshold += 0.12 * min(betrayals, 3) - 0.05 * min(cooperation, 3)
        return "cooperate" if self.world_api.roll_gather_decision() > max(0.03, min(0.85, threshold)) else "betray"

    def _team_experience(self, actor: str, candidate: str) -> tuple[int, int]:
        """Count only outcomes known to the NPC, including older save records."""
        cooperation = betrayals = 0
        for record in self.adapter.integrated.planner.memory.list_for_agent(actor):
            if "team_result" not in record.tags or not {actor, candidate}.issubset(record.participants):
                continue
            if candidate in record.metadata.get("betrayers", ()):
                betrayals += 1
            elif candidate in record.metadata.get("cooperators", ()):
                cooperation += 1
            elif "cooperators" not in record.metadata and "完成合作" in record.summary:
                # A legacy success can include someone who attempted a failed betrayal.
                # Count it only when the world record confirms everyone cooperated.
                day = record.metadata.get("day")
                groups = self.world_api.world_state.gather_log.get(day, ())
                if any(group.get("mode") == "all_cooperate"
                       and set(group["team"]) == set(record.participants) for group in groups):
                    cooperation += 1
        recorded_harm = sum(candidate in self._gather_offenders(group, actor)
                            for groups in self.world_api.world_state.gather_log.values() for group in groups
                            if actor in group["team"])
        return cooperation, max(betrayals, recorded_harm)

    def _avoids_betrayer(self, actor, candidate):
        cooperation, betrayals = self._team_experience(actor, candidate)
        return betrayals >= 2 and betrayals >= cooperation

    def _record_action_event(self, result: Any, agent_id: str) -> None:
        if agent_id in self.adapter.integrated.system.list_agents():
            self.adapter.handle_event(result.event, [agent_id])
        else:
            self.adapter.event_bus.emit(
                "game_event.handled", agent_id,
                {"event": result.event.to_dict(), "targets": []},
            )

    def _register_remaining_npcs(self) -> list[str]:
        """Build every runtime Agent from the authoritative NPC profiles."""
        registered: list[str] = []
        for agent_id, profile in self._NPC_PROFILES.items():
            if self.adapter.integrated.system.has_agent(agent_id):
                continue
            name = npc_display_name(profile)
            role = profile["role"]
            location_id = profile["living_area"]
            config = AgentConfig(
                persona=Persona(
                    agent_id=agent_id, name=name, role=role,
                    background=profile["backstory"],
                    personality={"openness": 0.5, "conscientiousness": 0.5, "extraversion": 0.5, "agreeableness": 0.5, "neuroticism": 0.5},
                    abilities=["talk", "move", "inspect", "wait"],
                    values=["生存", "合作"],
                ),
                initial_state=AgentState(
                    agent_id=agent_id, location_id=location_id, task_state="surviving",
                    emotions={"joy": 0.2, "sadness": 0.1, "anger": 0.1, "fear": 0.3},
                    relationships={"player": {"trust": 0.5, "suspicion": 0.1, "affinity": 0.5}},
                ),
                goals=[Goal(goal_id="survive_day", description="活到下一天", base_priority=0.9)],
            )
            self.adapter.integrated.system.register_agent(config)
            self.adapter.world.ensure_agent(agent_id, location_id)
            registered.append(agent_id)
        return registered

    def _load_npc_profiles(self) -> None:
        """Load NPC persona data for chat prompts."""
        self._NPC_PROFILES = load_npc_profiles(self._npc_data_path)
        # Build NPC pairs for dialogue phase
        ids = sorted(self._NPC_PROFILES.keys())
        self._NPC_PAIRS = [(ids[i], ids[(i + 1) % len(ids)]) for i in range(len(ids))]

    # ─────────────────────── 开发者模式：可编辑配置 ───────────────────────
    _DEFAULT_DEV_OVERRIDES = {
        "preset_world_common": [],
        "preset_world_by_npc": {},
        "preset_people_style": {},
        "init_food_min": None,
        "init_food_max": None,
        "init_water_min": None,
        "init_water_max": None,
        "chat_prompt_template": "",
        "round2_prompt_template": "",
        "round3_team_prompt_template": "",
    }

    def _load_dev_overrides(self) -> None:
        import json as _json
        self._dev_overrides = dict(self._DEFAULT_DEV_OVERRIDES)
        try:
            if self._dev_overrides_path.exists():
                raw = _json.loads(self._dev_overrides_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k in self._DEFAULT_DEV_OVERRIDES:
                        if k in raw:
                            self._dev_overrides[k] = raw[k]
        except Exception:
            pass

    def _save_dev_overrides(self) -> None:
        import json as _json
        self._dev_overrides_path.parent.mkdir(parents=True, exist_ok=True)
        self._dev_overrides_path.write_text(
            _json.dumps(self._dev_overrides, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_dev_config(self) -> dict:
        """所有可编辑的开发者配置，前端一次拉全。"""
        import json as _json
        with self._lock:
            profiles_raw = _json.loads(self._npc_data_path.read_text(encoding="utf-8"))
            env_info = self.get_env_config()
            return {
                "ok": True,
                "npc_data": profiles_raw,
                "overrides": dict(self._dev_overrides),
                "defaults": {
                    "chat_prompt_template": self._DEFAULT_CHAT_PROMPT_TEMPLATE,
                    "round2_prompt_template": self._DEFAULT_ROUND2_PROMPT_TEMPLATE,
                    "round3_team_prompt_template": self._DEFAULT_ROUND3_TEAM_PROMPT_TEMPLATE,
                },
                "env": env_info.get("config", {}),
                "env_has_key": env_info.get("has_key", False),
                "model_status": env_info.get("model_status", {}),
                "local_model_status": env_info.get("local_model_status", {}),
            }

    def save_dev_config(self, payload: dict) -> dict:
        """接受 npc_data + overrides，写盘并热更新。返回 {ok, error?, warnings?}."""
        import json as _json
        if not isinstance(payload, dict):
            return {"ok": False, "error": "payload must be object"}
        warnings: list[str] = []
        with self._lock:
            # 更新 npc_data.json
            npc_data = payload.get("npc_data")
            if isinstance(npc_data, dict) and "npc_list" in npc_data:
                # 备份现文件以便回滚
                try:
                    _backup = self._npc_data_path.read_text(encoding="utf-8") if self._npc_data_path.exists() else None
                except Exception:
                    _backup = None
                try:
                    self._npc_data_path.write_text(
                        _json.dumps(npc_data, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    self._load_npc_profiles()
                except Exception as exc:
                    # 回滚
                    if _backup is not None:
                        try:
                            self._npc_data_path.write_text(_backup, encoding="utf-8")
                            self._load_npc_profiles()
                        except Exception:
                            pass
                    return {"ok": False, "error": f"NPC 配置无效：{exc}"}
            # 更新 overrides
            overrides = payload.get("overrides")
            if isinstance(overrides, dict):
                for k in self._DEFAULT_DEV_OVERRIDES:
                    if k in overrides:
                        self._dev_overrides[k] = overrides[k]
                try:
                    self._save_dev_overrides()
                except Exception as exc:
                    return {"ok": False, "error": f"写入 overrides 失败：{exc}"}
            # 更新 env（api key/base/model）
            env_cfg = payload.get("env")
            if isinstance(env_cfg, dict):
                try:
                    res = self.save_env_config(env_cfg)
                    if not res.get("ok"):
                        warnings.append(res.get("error") or "env 保存失败")
                except Exception as exc:
                    warnings.append(f"env 保存异常：{exc}")
            out = {"ok": True}
            if warnings:
                out["warnings"] = warnings
            elif isinstance(env_cfg, dict):
                out["model_config"] = self.get_env_config()
            return out

    # 默认 prompt 模板（供前端展示"重置"用）；实际调用位置若 override 非空则使用之
    _DEFAULT_CHAT_PROMPT_TEMPLATE = """【世界观】迷雾孤岛。白天可以组队进入迷雾搜集，夜晚禁止进入。第 5 天清晨有一艘救援船，只有两个名额。

【你的身份】你是{name}，{age}岁。
- 天生性格：{innate}
- 后天经历：{learned}
- 当前心态：{currently}
- 生活习惯：{lifestyle}
- 背景故事：{backstory}

【当前状态】今天是第{day}天/共5天，你在{location_id}，岛上还剩{alive}人活着。你的私人库存：食物{food}份、水{water}份（这是秘密，不要主动告诉别人真实数字，可以撒谎或含糊其辞）。

【回复要求】1) 严格保持{name}的性格和说话方式；2) 回复1-3句，口语化，可以带动作神情描写(用括号)；3) 你有自己的算盘——考虑对方能否帮你活下来、会不会威胁你；4) 只输出对话，不要说\"作为NPC\"或\"作为AI\"之类的话；5) 不要用markdown，不要用JSON，直接说话。"""

    _DEFAULT_ROUND2_PROMPT_TEMPLATE = """你在为《迷雾孤岛》生成一段 NPC 私下对话。参与者：{participants}
每人独立发言 2-3 句围绕"白天是否 2-3 人一起进雾"讨论。语言口语化中文，可有试探/承诺/拒绝。
严格返回 JSON：{{"dialogue":[{{"name":"...","content":"..."}},...]}}"""

    _DEFAULT_ROUND3_TEAM_PROMPT_TEMPLATE = """你是《迷雾孤岛》里的 NPC {name}，你和 {player_profile} 等人刚组成队伍 {team_id}。
你们必须一起去雾区搜集资源，但每人会独立选择『合作』或『背叛』——
两人都合作各得 2 份资源，都背叛各扣 1 份，一方背叛另一方则背叛者独吞 3 份。
现在队友刚说了一句话，你要在队内小群里回应，可以承诺合作、表达疑虑、试探队友是否会背叛，或提出条件。
用一句中文（12-40 字），不要暴露你是 AI。"""

    # 所有 NPC prompt 共用的"生存目的"前缀 —— 让每句话都为自己利益服务
    _SURVIVAL_GOAL_PREFIX = (
        "【你是玩家，不是助手】你是《迷雾孤岛》的一名幸存者玩家，和其他 8 个人（含真人玩家）"
        "以及岛外的 LLM 无关。你玩这局的方式跟真人玩狼人杀一样：每一句话都是博弈手段，"
        "而不是聊天陪伴。\n"
        "【完整规则你必须记住】\n"
        "  · 一共 5 天。第 5 天清晨救援船到，只有 2 个逃生名额。活到第 5 天且拿到名额才算赢。\n"
        "  · 每天每人必须消耗 1 食物 + 1 水；不够就当天饿死。值班者当晚额外 +1 食物 +1 水。\n"
        "  · 岛上 4 个地点：residential（安全）、square（广场公开集会）、fog（毒雾区搜集资源，白天迷雾无毒）、"
        "campfire（篝火，每晚投票流放 1 人）。\n"
        "  · 白天 2-3 人组队进雾区搜集，独立选择『合作/背叛』：\n"
        "      双方合作 → 各得 2 点资源；\n"
        "      双方背叛 → 各扣 1 点；\n"
        "      一方合作另一方背叛 → 背叛者独吞 3 点，合作者被抢 1 点（净 +0 甚至 -1）。\n"
        "  · 夜晚篝火全员投票流放 1 人，被流放者立即出局；随后 3 个志愿者/被指派者当晚值班（额外消耗）。\n"
        "  · 私人库存是秘密，别人只能猜；你可以谎报数字。\n"
        "  · 关系/信任度会影响别人是否愿意跟你组队、把票投给你。\n"
        "【核心目的】你的每一句话都不是闲聊，必须服务下列生存目标之一：\n"
        "  1) 争夺第 5 天救援船仅有的 2 个名额（你必须让别人愿意带你走，或让自己不被淘汰）；\n"
        "  2) 保住/增加你的食物和水（可以撒谎虚报库存、哭穷、暗示别人分你）；\n"
        "  3) 结成对你有利的联盟，同时提防被背叛；\n"
        "  4) 摸清对方真实动机、库存、盟友关系；\n"
        "  5) 塑造对你有利的群体舆论，让对手成为下一个被投票淘汰的人。\n"
        "【行为准则】允许并鼓励：试探、恭维、施压、撒谎、暗示利益交换、装弱、装强、"
        "挑拨、拉拢、承诺后毁诺、假意合作、举报（真假皆可）某人背叛你。\n"
        "禁止：透明地说出真实库存或真实计划、'我们大家友好合作'式的空话、"
        "任何暴露你是 AI/游戏角色的话、任何 markdown/JSON/表情包。\n"
    )

    # ─────── prompt override 助手（供各调用点热读） ───────
    class _SafeFormatDict(dict):
        def __missing__(self, key):  # 缺失占位符不抛错，保持 {key}
            return "{" + key + "}"

    _INNER_PROMPT_SUFFIX = (
        "\n\n【输出格式硬约束】你必须严格用一行返回："
        "（内心：这里写你真正的想法/算计/怀疑/打算，其他 NPC 看不到，只有你自己知道）"
        "然后紧跟你实际对其他人说出来的一句话。"
        "示例：（内心：这家伙昨天分明抢了我 1 份食物，我先假装信任他，晚上投他）你说得对，我信你。"
        "注意：括号必须是中文全角『（』『）』；括号里 6-25 字；括号外是你真正说出口的话 8-40 字；"
        "不要输出任何其他标签、JSON、Markdown、多行。"
    )

    @staticmethod
    def _split_inner_thought(text: str) -> tuple[str, str]:
        """把模型输出拆成 (inner_thought, spoken)。找不到内心括号则 inner_thought='' 全归到 spoken。"""
        import re as _re
        if not text:
            return "", ""
        s = text.strip()
        # 匹配开头/中间的中文括号：（内心：…）  或  （…）
        m = _re.match(r"^[（(]\s*(?:内心[:：]?)?\s*([^）)]+?)\s*[）)]\s*(.*)$", s, _re.S)
        if m:
            inner = m.group(1).strip()
            spoken = (m.group(2) or "").strip() or s  # 万一括号后没内容
            # 清理 spoken 前后残留标点
            spoken = spoken.lstrip("，。：: ").strip()
            return inner, spoken
        return "", s

    def _render_prompt(self, key: str, default: str, ctx: dict) -> str:
        """返回渲染后的 system prompt；override 非空则用 override，否则用 default。"""
        try:
            tpl = (self._dev_overrides.get(key) or "").strip() or default
        except Exception:
            tpl = default
        try:
            return tpl.format_map(self._SafeFormatDict(ctx))
        except Exception:
            return tpl
    def _player_display_style(self) -> str:
        """把 dev 里编辑的『我(玩家)』 profile 也拼进 NPC prompt，让 NPC 知道我是谁。"""
        try:
            p = self.get_player_profile() or {}
        except Exception:
            p = {}
        name = ((p.get("first_name") or "") + (p.get("last_name") or "")).strip() or "石仁磊"
        bits = [f"你面对的玩家叫 {name}"]
        if p.get("age"): bits.append(f"{p['age']}岁")
        if p.get("innate"): bits.append(f"性格：{p['innate']}")
        if p.get("backstory"): bits.append(f"背景：{p['backstory']}")
        return "，".join(bits) + "。"

    # ─────── 玩家自身设定（展示/编辑用） ───────
    def get_player_profile(self) -> dict:
        import json as _j
        raw = _j.loads(self._npc_data_path.read_text(encoding="utf-8"))
        return raw.get("player", {})

    def save_player_profile(self, profile: dict) -> None:
        import json as _j
        raw = _j.loads(self._npc_data_path.read_text(encoding="utf-8"))
        raw["player"] = profile
        self._npc_data_path.write_text(_j.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    # ─────── LLM 调用日志 ───────
    def _load_llm_log_locked(self):
        path = self.snapshot_path.with_name(self.snapshot_path.name + ".llm-log.json")
        if path != self._loaded_llm_log_path:
            try:
                data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
                self._llm_log = [entry for entry in data if isinstance(entry, dict)][-self._llm_log_max:]
            except (OSError, ValueError, TypeError):
                self._llm_log = []
                logging.getLogger("game.llm").warning("Unable to restore local LLM call log", exc_info=True)
            self._loaded_llm_log_path = path
        return path

    def _write_llm_log_locked(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._llm_log, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def _record_llm_call(self, entry):
        with self._llm_log_lock:
            path = self._load_llm_log_locked()
            self._llm_log.append(entry)
            del self._llm_log[:-self._llm_log_max]
            try:
                self._write_llm_log_locked(path)
            except (OSError, TypeError, ValueError):
                logging.getLogger("game.llm").warning("Unable to save local LLM call log", exc_info=True)

    def get_llm_log(self, limit: int = 50) -> dict:
        with self._llm_log_lock:
            self._load_llm_log_locked()
            return {"ok": True, "entries": self._llm_log[-max(1, min(limit, self._llm_log_max)):]}

    def clear_llm_log(self) -> dict:
        with self._llm_log_lock:
            path = self._load_llm_log_locked()
            self._llm_log.clear()
            self._write_llm_log_locked(path)
        return {"ok": True}

    # ─────── .env 读写 ───────
    def get_env_config(self) -> dict:
        env_path = ROOT / ".env"
        cfg = {
            "LLM_PROVIDER": "local",
            "OPENAI_API_BASE": "https://api.openai.com/v1",
            "OPENAI_CHAT_MODEL": "",
            "OPENAI_API_KEY": "",
            "LLM_MODEL_CONFIG": "config/model.json",
            "LLM_MODEL_PATH": "",
            "LLM_MODEL_SEARCH_DIRS": "",
            "LLM_RUNTIME_DIR": "runtime/llama.cpp",
            "LLM_EXECUTABLE_PATH": "",
            "LLM_RUNTIME_URL": "",
            "LLM_SERVER_HOST": "127.0.0.1",
            "LLM_SERVER_PORT": "18080",
            "LLM_SERVER_LOAD_TIMEOUT_SECONDS": "180",
            "LLM_CHAT_TEMPLATE": "chatml",
            "LLM_REPO_ID": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "LLM_FILENAME": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "LLM_MODEL_DIR": "models",
            "LLM_N_CTX": "4096",
            "LLM_N_THREADS": "",
            "LLM_N_GPU_LAYERS": "0",
            "LLM_MAX_TOKENS": "512",
            "LLM_CHAT_FORMAT": "",
            "LLM_JSON_MODE": "true",
            "LLM_MAX_CONCURRENCY": "1",
            "LLM_TIMEOUT_SECONDS": "30",
        }
        try:
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip(); v = v.strip().strip('"').strip("'")
                    if k in cfg:
                        cfg[k] = v
        except Exception:
            pass
        llm_status: dict[str, Any] = {}
        try:
            if hasattr(self._chat_client, "model_status"):
                llm_status = self._chat_client.model_status()
        except Exception as exc:
            llm_status = {"error": f"{type(exc).__name__}: {exc}"}
        for key in cfg:
            cfg[key] = os.environ.get(key, cfg[key])
        has_key = bool(cfg.pop("OPENAI_API_KEY"))
        local_status = llm_status
        if cfg["LLM_PROVIDER"] == "api":
            try:
                local_status = LLMManager(LLMConfig.from_env()).model_status()
            except Exception as exc:
                local_status = {"error": str(exc)}
        return {"ok": True, "config": cfg, "has_key": has_key, "model_status": llm_status,
                "local_model_status": local_status}

    def save_env_config(self, cfg: dict) -> dict:
        env_path = ROOT / ".env"
        allowed = [
            "LLM_PROVIDER",
            "OPENAI_API_KEY",
            "OPENAI_API_BASE",
            "OPENAI_CHAT_MODEL",
            "LLM_MODEL_CONFIG",
            "LLM_MODEL_PATH",
            "LLM_MODEL_SEARCH_DIRS",
            "LLM_RUNTIME_DIR",
            "LLM_EXECUTABLE_PATH",
            "LLM_RUNTIME_URL",
            "LLM_SERVER_HOST",
            "LLM_SERVER_PORT",
            "LLM_SERVER_LOAD_TIMEOUT_SECONDS",
            "LLM_CHAT_TEMPLATE",
            "LLM_REPO_ID",
            "LLM_FILENAME",
            "LLM_MODEL_DIR",
            "LLM_N_CTX",
            "LLM_N_THREADS",
            "LLM_N_GPU_LAYERS",
            "LLM_MAX_TOKENS",
            "LLM_CHAT_FORMAT",
            "LLM_JSON_MODE",
            "LLM_MAX_CONCURRENCY",
            "LLM_TIMEOUT_SECONDS",
        ]
        legacy_llm_keys = {
            "OPENAI_TIMEOUT_SECONDS",
            "OPENAI_MAX_RETRIES",
            "OPENAI_RETRY_BACKOFF_SECONDS",
            "OPENAI_JSON_MODE",
            "LOCAL_LLM_API_KEY",
            "LOCAL_LLM_API_BASE",
            "LOCAL_LLM_MODEL",
            "LOCAL_LLM_TIMEOUT_SECONDS",
            "LOCAL_LLM_MAX_RETRIES",
            "LOCAL_LLM_RETRY_BACKOFF_SECONDS",
            "LOCAL_LLM_JSON_MODE",
            "LOCAL_LLM_MAX_CONCURRENCY",
        }
        # 保留原始 .env 中未列出的键
        preserved = {}
        try:
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#") or "=" not in stripped:
                        continue
                    k, v = stripped.split("=", 1)
                    key = k.strip()
                    if key not in legacy_llm_keys:
                        preserved[key] = v.strip()
        except Exception:
            pass
        merged = dict(preserved)
        for k in allowed:
            if k in cfg and isinstance(cfg[k], str):
                v = cfg[k].strip()
                if not v and k == "OPENAI_API_KEY":
                    continue
                if "\n" in v or "\r" in v:
                    return {"ok": False, "error": f"{k} 必须为单行"}
                merged[k] = v
        lines = [f"{k}={v}" for k, v in merged.items() if v]
        previous = {key: os.environ.get(key) for key in allowed}
        try:
            for key in allowed:
                if key in merged:
                    os.environ[key] = merged[key].strip('"').strip("'")
            new_client = LLMManager()
            temporary = env_path.with_suffix(".env.tmp")
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            temporary.replace(env_path)
        except Exception as exc:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            return {"ok": False, "error": f"新配置初始化 LLM 客户端失败：{exc}"}
        self._chat_client._inner = new_client
        return {"ok": True}

    def chat_talk(
        self,
        npc_id: str,
        message: str,
        game_instance_id: str | None = None,
        *,
        preset_id: str | None = None,
        message_id: str | None = None,
    ) -> dict[str, Any]:
        """Player talks to NPC; NPC responds via LLM with persona awareness."""
        return self._chat_talk_locked(npc_id, message, game_instance_id, preset_id, message_id)

    def _validate_game_instance(self, game_instance_id: str | None) -> None:
        if game_instance_id is not None and game_instance_id != self._game_instance_id:
            raise StaleGameSessionError("The chat request belongs to an older game instance")

    def _chat_talk_locked(
        self, npc_id: str, message: str, game_instance_id: str | None,
        preset_id: str | None = None, message_id: str | None = None,
    ) -> dict[str, Any]:
        if not message.strip() or len(message) > 600:
            raise ValueError("请输入 1 至 600 字的对话")
        if message_id is not None and (not isinstance(message_id, str) or not 1 <= len(message_id) <= 100):
            raise ValueError("无效的对话消息编号")
        with self._lock:
            self._validate_game_instance(game_instance_id)
            instance, day = self._game_instance_id, self.world_api.day
            cached = self._committed_chat(message_id, npc_id, message, preset_id)
            if cached:
                return cached
            self._require_round1_chat_phase()
            self._validate_player_chat_target("player", npc_id)
            if preset_id is not None and (day != 1 or preset_id not in ("arrival", "perspective", "other_survivor")):
                raise ValueError("无效的教程问题")
            recent = self.chat_history(kind="player_npc", npc_id=npc_id, limit=4)
            last_id = recent[-1]["id"] if recent else None
            profile = self._NPC_PROFILES[npc_id]
            name = npc_display_name(profile)
            location_id = (self.world_api.get_position(npc_id) or {}).get("location_id", "residential")
            people = {actor: npc_display_name(data) for actor, data in self._NPC_PROFILES.items() if actor != npc_id}
            subjects = self._dialogue_subjects(message, people)
            previous_topic = ""
            if not subjects and self._is_short_dialogue_followup(message):
                for turn in reversed(recent):
                    if not self._is_short_dialogue_followup(turn["player_message"]):
                        previous_topic = turn["player_message"]
                        subjects = self._dialogue_subjects(previous_topic, people)
                        break
            named = tuple(people[actor] for actor in subjects)
            memory = self._memory_prompt_block([npc_id], query=" ".join([message, *subjects]))
            inventory = self.world_api.get_private_inventory(npc_id)
            ctx = dict(profile, name=name, day=day, location_id=location_id,
                       alive=len(self.world_api.alive_agents), food=inventory.get("food", 0),
                       water=inventory.get("water", 0), player_profile=self._player_display_style(),
                       memory_block=memory)
            override = self._dev_overrides.get("chat_prompt_template")
            system = (
                self._render_prompt("chat_prompt_template", self._DEFAULT_CHAT_PROMPT_TEMPLATE, ctx)
                if override else
                f"今天第{day}天，第5天清晨救援，只有两个名额。{ctx['player_profile']}"
            )
            if not override or "{memory_block}" not in override:
                system += f"\n【你的近期记忆】\n{memory}\n参考这些记录，不要表现得像第一次见面。"
            facts = self._dialogue_facts(npc_id, message, subjects, people)
            system += (
                f"\n【当前可知事实】\n{facts}\n"
                "直接回答最后一句。简短确认就接着上一轮，重新点名就换人。问人的行为就谈人，不要答成地点环境。"
                "旧台词只是当时的说法，不是事实。没见过就说不知道，不要编造目击。允许隐瞒和主观判断。"
                "组队只是意向，谈交易不代表成交。只写自己说出口的短句，不写姓名标签或内心。"
            )
            if named:
                system += f"\n这次要谈{'、'.join(named)}，回复中写出所问人物姓名。"
            if previous_topic:
                system += f"\n玩家正在追问「{previous_topic[:160]}」，补充一个相关细节，别只说「是的」。"
            topic = previous_topic or message
            arrival_question = bool(re.search(r"(怎么|如何|为什么|经过).{0,10}(来|到|上|登).{0,5}(岛|这里)|怎么被困", topic))
            arrival_fact = ""
            if arrival_question:
                backstory = profile.get("backstory", "")
                clauses = re.split(r"。", backstory)
                arrival_fact = next((clause for clause in clauses if re.search(
                    r"上岛|来到|逃到|漂流|撤离|采风|团建|海边|流落", clause)), "")
                if arrival_fact:
                    system = (
                        f"关于上岛，已知的经过只有「{arrival_fact}」。"
                        "用第一人称和中文口语复述这段实际经过，保留关键起因和方式。"
                        "只说一两句，不补写意外、交通工具或同行者，不写角色标签。"
                    )
                    if previous_topic:
                        system += "\n玩家在追问上岛经过，补充上述经历里的一个具体细节。"
            evidence_gap = ""
            if "缺乏区分依据" in facts:
                evidence_gap = "目前没有唯一体力最差的人，不能点名。"
            elif named and re.search(r"靠谱|共事|干活", message) and "没有与" in facts:
                evidence_gap = f"你还没和{'、'.join(named)}一起干过活，无法评价实际配合。"
            elif named and re.search(r"打得过|打不过|能不能打", message):
                evidence_gap = f"你没见过{'、'.join(named)}交手，不知道谁能赢。"
            elif re.search(r"反常|行为.{0,8}不对劲", message) and not self.world_api.world_state.gather_log:
                evidence_gap = f"目前没有观察到{'、'.join(named) if named else '任何人'}的具体异常举动。"
            if evidence_gap:
                system += f"\n要表达的情况是「{evidence_gap}」。先用自己的口吻说清依据，再给一个谨慎看法。"
            asks_team = bool(re.search(r"组队|同行|搭伙|一起.{0,6}(?:搜集|收集|进雾|找物资)|结盟", topic))
            if asks_team:
                system += (
                    '\n只返回 JSON 对象，格式 {"content":"对玩家说的话","team_intent":true}。'
                    "明确答应与玩家组队填 true，拒绝或撤回填 false，未承诺填 null。"
                )
            system = self._npc_role_prompt(npc_id) + "\n" + system

        spoken, source, team_intent = self._generate_dialogue(
            system, recent, message, name, named, request_id=message_id or uuid4().hex,
            actor_id=npc_id, phase="private", followup=bool(previous_topic),
            evidence_gap=evidence_gap, arrival_fact=arrival_fact, asks_team=asks_team,
        )
        with self._lock:
            self._validate_game_instance(instance)
            cached = self._committed_chat(message_id, npc_id, message, preset_id)
            if cached:
                return cached
            self._require_round1_chat_phase()
            self._validate_player_chat_target("player", npc_id)
            latest = self.chat_history(kind="player_npc", npc_id=npc_id, limit=1)
            if day != self.world_api.day or last_id != (latest[-1]["id"] if latest else None):
                raise StaleGameSessionError("对话上下文已更新，请重试")
            self._record_player_npc_chat_event(npc_id=npc_id, player_id="player",
                location_id=location_id, player_message=message, reply=spoken, team_intent=team_intent)
            self._append_chat_log(kind="player_npc", npc_id=npc_id, npc_name=name,
                location_id=location_id, payload={"player_message": message, "npc_reply": spoken,
                    "message_id": message_id, "preset_id": preset_id, "source": source,
                    "team_intent": team_intent})
            talked = set(self._game_progress["talked_npc_ids"]) | {npc_id}
            self._game_progress["talked_npc_ids"] = sorted(talked)
            self._game_progress["round_completed"][0] = len(talked) >= self.ROUND1_REQUIRED_TALKS
            if preset_id is not None:
                answers = self._game_progress["asked_presets"].setdefault(npc_id, [])
                key = "preset:" + preset_id
                if key not in answers:
                    answers.append(key)
            if message_id is not None or preset_id is not None:
                self._autosave_snapshot_quietly()
            return self._chat_result(self._chat_log[-1])

    def _chat_result(self, entry):
        return {"ok": True, "npc_id": entry["npc_id"], "npc_name": entry["npc_name"],
                "message": entry["player_message"], "reply": entry["npc_reply"],
                "source": entry.get("source", "history"),
                "team_intent": entry.get("team_intent"),
                "progress": json.loads(json.dumps(self._game_progress))}

    def _committed_chat(self, message_id, npc_id, message, preset_id):
        if message_id is None:
            return None
        for entry in reversed(self._chat_log):
            if entry.get("kind") == "player_npc" and entry.get("message_id") == message_id:
                if (entry["npc_id"], entry["player_message"], entry.get("preset_id")) != (npc_id, message, preset_id):
                    raise ValueError("消息编号已用于另一条对话")
                return self._chat_result(entry)
        return None

    @staticmethod
    def _is_short_dialogue_followup(text):
        return bool(re.fullmatch(r"\s*(?:当然|是啊|对|嗯|然后呢|他呢|她呢)[。？！!?\s]*", text))

    @staticmethod
    def _dialogue_subjects(message, people):
        return [actor for actor, name in people.items()
                if name in message or re.search(rf"(?<!\w){re.escape(actor)}(?!\w)", message, re.ASCII)]

    def _dialogue_facts(self, npc_id, message, subjects, people):
        facts = [f"{people[actor]}的公开身份：{self._NPC_PROFILES[actor]['role']}" for actor in subjects]
        if re.search(r"体力|掉队|走不动|撑不住", message):
            facts.append(self._stamina_observation(npc_id))
        for actor in subjects:
            shared_days = [day for day, groups in self.world_api.world_state.gather_log.items()
                           if any({npc_id, actor}.issubset(group["team"]) for group in groups)]
            if shared_days:
                days = "、".join(map(str, shared_days))
                facts.append(f"你和{people[actor]}一起搜集过，日期是第{days}天。")
            else:
                facts.append(f"你没有与{people[actor]}共同搜集的记录。不能用职业推断实际表现。")
            relation = self.adapter.integrated.system.get_state(npc_id).relationships.get(actor)
            if relation:
                facts.append(f"你对{people[actor]}的态度：信任{relation.trust:.2f}、好感{relation.affinity:.2f}、戒心{relation.suspicion:.2f}。")
        return "\n".join(facts) or "有明确记忆才引用具体事件，缺乏目击时只表达看法。"

    def _generate_dialogue(self, system, recent, message, speaker, named=(), *,
                           request_id, actor_id, phase, deadline=None, followup=False,
                           evidence_gap="", arrival_fact="", asks_team=False, other_replies=(), duty_only=False):
        logger = logging.getLogger("game.chat")
        started = monotonic()
        deadline = deadline if deadline is not None else started + 28
        recent_replies = [turn["npc_reply"] for turn in recent] + list(other_replies)
        names = tuple(npc_display_name(profile) for profile in self._NPC_PROFILES.values())
        reason = "deadline"
        corrections = {
            "repeated_reply": "不要复述任何人刚才的台词。按你自己的角色设定，从另一个具体角度回应。",
            "missed_named_subject": "写出最新问题所问的姓名，回答对应人物。",
            "echo": "直接作答，不要重复对方的问题。",
            "empty_followup": "补充前一话题中的具体细节，别只确认。",
            "unsupported_certainty": "先说明你无法确定，然后说明缺乏什么依据。",
            "unsupported_arrival": "按设定说出起因和经过，省略没有依据的细节。",
            "off_topic_night_dialogue": "只聊当前流放或值班议题，去掉安排组队或搜集的内容。",
        }
        for attempt in range(2):
            remaining = deadline - monotonic()
            if remaining < 1:
                break
            correction = corrections.get(reason, "只写自己说出口的一两句话。") if attempt else ""
            retry_question = message
            if attempt and evidence_gap:
                retry_question = f"把「{evidence_gap}」用你的第一人称口语说给我听，只说一句。"
            if attempt and arrival_fact:
                retry_question = f"把这段上岛经历改成你自己的口语，不补写细节：{arrival_fact}。"
            messages = build_chat_messages(system + "\n" + correction,
                recent if not attempt else (recent[-1:] if followup and not arrival_fact else []),
                retry_question)
            try:
                raw = self._chat_client.chat(messages, json_mode=asks_team,
                                              temperature=(0.65 if not attempt else 0.75) if phase == "team_chat"
                                              else (0.55 if not attempt else 0.3),
                                              timeout_seconds=remaining)
            except Exception as exc:
                logger.warning("dialogue request=%s actor=%s phase=%s source=inference_failed elapsed=%.2fs error=%s",
                               request_id, actor_id, phase, monotonic() - started, type(exc).__name__)
                break
            team_intent = None
            if asks_team:
                try:
                    data = self._parse_llm_json_object(raw)
                    raw = data.get("content")
                    team_intent = self._team_intent_value(data.get("team_intent"), str(raw or ""))
                except ValueError:
                    raw = ""
            spoken = strip_speaker_prefix(raw if isinstance(raw, str) else "", speaker)
            if monotonic() >= deadline:
                break
            valid, reason = validate_dialogue_reply(message, spoken, recent_replies,
                mentioned_names=named, speaker_names=names)
            if valid and phase == "campfire" and not self._is_night_discussion(spoken, duty_only=duty_only):
                valid, reason = False, "off_topic_night_dialogue"
            if valid and followup and len(re.findall(r"\w", spoken)) < 8:
                valid, reason = False, "empty_followup"
            if valid and evidence_gap and not re.search(
                r"不清楚|不知道|拿不准|说不准|说不好|说不清|不确定|无法|不能|没见|没注意|没发现|没观察|没看|看不出|还没有|目前看|不敢|没一起|不熟|不太了解|难说|难判断|不好说|未必|没法|很难|没和|没把握|没有|没遇",
                spoken,
            ):
                valid, reason = False, "unsupported_certainty"
            if valid and arrival_fact:
                for invented in ("飞机", "坠机", "战斗", "船难", "导师没来", "商业旅行",
                                 "唯一幸存者", "河流", "沿着海岸", "海岸线", "避风", "迷失方向",
                                 "跳进水", "漂流", "漂泊", "毒雾感染", "被前军医"):
                    if invented in spoken and invented not in arrival_fact:
                        valid, reason = False, "unsupported_arrival"
                        break
            if valid:
                source = "offline" if isinstance(self._chat_client._inner, SafeFallbackClient) else "model"
                logger.info("dialogue request=%s actor=%s phase=%s source=%s elapsed=%.2fs",
                            request_id, actor_id, phase, source, monotonic() - started)
                return spoken, source, team_intent
            logger.info("dialogue request=%s actor=%s phase=%s source=validation_rejected reason=%s elapsed=%.2fs",
                        request_id, actor_id, phase, reason, monotonic() - started)
        raise ChatValidationError("DIALOGUE_UNAVAILABLE", "这次没有生成有效回复，请重试。", HTTPStatus.SERVICE_UNAVAILABLE)

    @staticmethod
    def _team_intent_value(value, spoken):
        if re.search(r"(?:不愿|不想|拒绝|不打算).{0,10}(?:组队|合作|一起|同行)", spoken):
            return False
        if isinstance(value, str):
            value = {"true": True, "false": False}.get(value.strip().lower())
        if value is None and re.search(r"^(?:我)?愿意.{0,12}(?:组队|合作|同行|进雾)", spoken):
            return True
        return value if type(value) is bool else None

    def _validate_player_chat_target(self, player_id: str, npc_id: str) -> None:
        """Reject invalid chat targets before any LLM or game-state side effect."""
        if npc_id not in self._progress_npc_ids() or npc_id not in self._NPC_PROFILES:
            code = "INVALID_TALK_TARGET" if npc_id in self.world_api.agent_positions else "NPC_NOT_FOUND"
            message = "目标不是可聊天的幸存者" if code == "INVALID_TALK_TARGET" else "找不到该幸存者"
            status = HTTPStatus.BAD_REQUEST if code == "INVALID_TALK_TARGET" else HTTPStatus.NOT_FOUND
            raise ChatValidationError(code, message, status)
        try:
            self.world_api.validate_talk(player_id, npc_id)
        except TalkValidationError as exc:
            mapping = {
                "ACTOR_NOT_FOUND": ("PLAYER_NOT_FOUND", "当前玩家不存在", HTTPStatus.NOT_FOUND),
                "ACTOR_NOT_ALIVE": ("PLAYER_NOT_ALIVE", "当前玩家已无法交谈", HTTPStatus.CONFLICT),
                "TARGET_NOT_FOUND": ("NPC_NOT_FOUND", "找不到该幸存者", HTTPStatus.NOT_FOUND),
                "TARGET_NOT_ALIVE": ("NPC_NOT_ALIVE", "该幸存者已无法交谈", HTTPStatus.CONFLICT),
                "OUT_OF_RANGE": ("NPC_OUT_OF_RANGE", "该幸存者不在可交谈范围内", HTTPStatus.CONFLICT),
                "TALK_NOT_ALLOWED": ("TALK_NOT_ALLOWED", "当前无法进行交谈", HTTPStatus.CONFLICT),
            }
            code, message, status = mapping[exc.code]
            raise ChatValidationError(code, message, status) from exc

    def npc_dialogue(self, npc_a: str, npc_b: str, turns: int = 4) -> dict[str, Any]:
        """Generate a dialogue between two NPCs via LLM."""
        with self._lock:
            self._require_phase("NPC 对话", self.PHASE_ROUND2_ENTRY)
        profile_a = self._NPC_PROFILES.get(npc_a, {})
        profile_b = self._NPC_PROFILES.get(npc_b, {})
        if npc_a not in self._NPC_PROFILES or npc_b not in self._NPC_PROFILES:
            raise ValueError("NPC dialogue requires authoritative NPC IDs")
        name_a = npc_display_name(profile_a)
        name_b = npc_display_name(profile_b)
        loc = (self.world_api.get_position(npc_a) or {}).get("location_id", "square")
        day = self.world_api.day
        alive = len(self.world_api.alive_agents)
        ctx = {
            "participants": f"{name_a}, {name_b}", "name_a": name_a, "name_b": name_b,
            "turns": turns, "day": day, "alive": alive, "location_id": loc,
            "profile_a_age": profile_a.get("age", "?"),
            "profile_a_innate": profile_a.get("innate", ""),
            "profile_a_learned": profile_a.get("learned", ""),
            "profile_a_currently": profile_a.get("currently", ""),
            "profile_b_age": profile_b.get("age", "?"),
            "profile_b_innate": profile_b.get("innate", ""),
            "profile_b_learned": profile_b.get("learned", ""),
            "profile_b_currently": profile_b.get("currently", ""),
        }
        _r2_default_full = (
            f"你是对话生成器。请生成两名迷雾孤岛幸存者之间自然的{turns}轮口语对话。\n\n"
            f"【世界观】孤岛被毒雾笼罩，第5天早上救援船到，只有2个名额。"
            f"资源(食物/水)每天消耗，篝火晚会大家会投票淘汰一人。今天是第{day}天，还剩{alive}人。\n\n"
            f"【幸存者A】{name_a}（{profile_a.get('age', '?')}岁）\n"
            f"- 性格：{profile_a.get('innate', '')}\n"
            f"- 经历：{profile_a.get('learned', '')}\n"
            f"- 心态：{profile_a.get('currently', '')}\n\n"
            f"【幸存者B】{name_b}（{profile_b.get('age', '?')}岁）\n"
            f"- 性格：{profile_b.get('innate', '')}\n"
            f"- 经历：{profile_b.get('learned', '')}\n"
            f"- 心态：{profile_b.get('currently', '')}\n\n"
            f"两人在{loc}私下试探今天搜集的合作意向，讨论分工、分配或对队友的顾虑。口头意向留待正式组队时确认。\n"
            f"要求：符合各自性格；有冲突、试探、算计；每句1-2句短话；口语化。\n\n"
            f'【输出格式】严格返回JSON：{{{{"dialogue":[{{{{"speaker":"{name_a}","content":"..."}}}},'
            f'{{{{"speaker":"{name_b}","content":"..."}}}},...]}}}}，共{turns * 2}条(每人{turns}轮)。'
        )
        # override 非空则用它渲染（占位符替换），否则直接用已经拼好的默认串
        _r2_override = (self._dev_overrides.get("round2_prompt_template") or "").strip()
        if _r2_override:
            system = self._render_prompt("round2_prompt_template", _r2_default_full, ctx)
        else:
            system = _r2_default_full
        system = "\n".join((self._npc_role_prompt(npc_a), self._npc_role_prompt(npc_b), self._SURVIVAL_GOAL_PREFIX, system)) + (
            "\n【生成额外要求】两人对话不能是客套或流水账，必须体现算计："
            "至少 1 次试探对方库存或盟友；至少 1 次隐性承诺+隐性防备；"
            "允许撒谎、拉拢、暗示排挤第三人。语气自然，别把'我在算计你'说破。"
        )
        user = f"生成{name_a}和{name_b}的{turns}轮对话。"
        try:
            raw = self._chat_client.chat(build_chat_messages(system, [], user),
                                         json_mode=True, temperature=0.6, timeout_seconds=14)
            import json as _json
            data = _json.loads(raw)
            messages = data.get("dialogue", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
            parsed: list[dict[str, str]] = []
            for msg in messages:
                if isinstance(msg, dict) and "speaker" in msg and "content" in msg:
                    parsed.append({"speaker": str(msg["speaker"]).strip(), "content": str(msg["content"]).strip()})
                elif isinstance(msg, str) and ": " in msg:
                    speaker, content = msg.split(": ", 1)
                    parsed.append({"speaker": speaker.strip(), "content": content.strip()})
            if not parsed:
                raise ValueError("no dialogue parsed")
            # Dialogue messages are keyed by their two canonical participant IDs;
            # a model-supplied display name never becomes a second identity source.
            prior_lines = []
            unique_messages = []
            names = (name_a, name_b)
            for index, message in enumerate(parsed):
                message["speaker"] = name_a if index % 2 == 0 else name_b
                spoken = strip_speaker_prefix(message["content"], message["speaker"])
                if not validate_dialogue_reply("", spoken, prior_lines, speaker_names=names)[0]:
                    continue
                message["content"] = spoken
                prior_lines.append(spoken)
                unique_messages.append(message)
            parsed = unique_messages
            if not parsed:
                raise ValueError("no valid dialogue parsed")
            result = {"npc_a": npc_a, "npc_b": npc_b, "messages": parsed}
            self._record_npc_dialogue_event(npc_a, npc_b, loc, parsed)
            self._append_chat_log(
                kind="npc_npc",
                npc_id=None,
                npc_name=f"{name_a} × {name_b}",
                location_id=loc,
                payload={"npc_a": npc_a, "npc_b": npc_b,
                         "name_a": name_a, "name_b": name_b,
                         "messages": parsed},
            )
            return result
        except Exception as exc:
            import logging as _lg
            _lg.getLogger("game.chat").warning("npc_dialogue LLM failed a=%s b=%s err=%s", npc_a, npc_b, exc)
            fallback_msgs = [
                {"speaker": name_a, "content": f"({name_a}面色凝重地看着{name_b}，压低声音)你也觉得今晚不太对劲吧？"},
                {"speaker": name_b, "content": f"({name_b}警惕地环顾四周)少说话，谁都不能信。"},
            ]
            self._record_npc_dialogue_event(npc_a, npc_b, loc, fallback_msgs)
            self._append_chat_log(
                kind="npc_npc",
                npc_id=None,
                npc_name=f"{name_a} × {name_b}",
                location_id=loc,
                payload={"npc_a": npc_a, "npc_b": npc_b,
                         "name_a": name_a, "name_b": name_b,
                         "messages": fallback_msgs,
                         "fallback": True},
            )
            return {"npc_a": npc_a, "npc_b": npc_b, "messages": fallback_msgs}

    def round2_conversation_status(self) -> dict[str, Any]:
        """Return public round-2 NPC negotiation metadata."""
        with self._lock:
            self._require_phase("NPC conversations", self.PHASE_ROUND2_ENTRY)
            self._ensure_round2_state_for_current_day()
            return self._round2_conversation_payload(include_messages=False)

    def round2_force_skip(self) -> dict[str, Any]:
        """强制标记第二回合为完成，防止 LLM 卡死或生成过多。前端出现 skipped 标记。"""
        with self._lock:
            self._require_phase("NPC conversations", self.PHASE_ROUND2_ENTRY)
            self._ensure_round2_state_for_current_day()
            self._round2_complete = True
            self._round2_conversation_started = True
            payload = self._round2_conversation_payload(include_messages=False)
            payload["force_skipped"] = True
            return payload

    def round2_start_conversations(self) -> dict[str, Any]:
        """Generate the next round-2 NPC negotiation group."""
        if not self._round2_generation_lock.acquire(blocking=False):
            return self.round2_conversation_status()
        try:
            return self._round2_generate_next_group()
        finally:
            self._round2_generation_lock.release()

    def _round2_generate_next_group(self) -> dict[str, Any]:
        with self._lock:
            self._require_phase("NPC conversations", self.PHASE_ROUND2_ENTRY)
            self._ensure_round2_state_for_current_day()
            if self._round2_complete:
                return self._round2_conversation_payload(include_messages=False)
            if not self._round2_conversation_started:
                self._round2_conversation_started = True
                self._round2_available_npcs = [
                    npc_id for npc_id in sorted(self.agent_ids)
                    if self.world_api.is_alive(npc_id)
                ]
                self._round2_actor_queue = self._round2_order_round_actors(self._round2_available_npcs)
                self._round2_candidate_groups = []
            available = list(self._round2_available_npcs)
            attempt = self._round2_attempts
            instance, day = self._game_instance_id, self.world_api.day

        if len(available) < 2:
            with self._lock:
                self._round2_complete = True
                return self._round2_conversation_payload(include_messages=False)

        with self._lock:
            self._validate_game_instance(instance)
            if self._round2_complete:
                return self._round2_conversation_payload(include_messages=False)
            if not self._round2_actor_queue:
                self._round2_complete = True
                self._autosave_snapshot_quietly()
                return self._round2_conversation_payload(include_messages=False)
            actor = self._round2_actor_queue[0]

        candidate = (self._round2_choose_actor_candidate(actor, available, negotiation_round=1)
                     if actor in available and self.world_api.is_alive(actor) else None)
        with self._lock:
            self._validate_game_instance(instance)
            self._require_phase("NPC conversations", self.PHASE_ROUND2_ENTRY)
            if self._round2_complete:
                return self._round2_conversation_payload(include_messages=False)
            if not candidate or candidate.get("skip"):
                self._finish_round2_actor(actor)
                return self._round2_conversation_payload(include_messages=False)
            participants = list(candidate.get("participants", candidate) if isinstance(candidate, dict) else candidate)
            forced = bool(candidate.get("forced", False)) if isinstance(candidate, dict) else False
            negotiation_round = int(candidate.get("negotiation_round", self._round2_negotiation_round))
            initiator_id = candidate.get("initiator_id")
            source = str(candidate.get("source", "")) if isinstance(candidate, dict) else ""

        if len(participants) in (2, 3):
            result = self._round2_generate_group_dialogue(
                participants,
                forced=forced,
                attempt_index=attempt,
                negotiation_round=negotiation_round,
                initiator_id=initiator_id if isinstance(initiator_id, str) else None,
                source=source,
            )
            with self._lock:
                if instance != self._game_instance_id or day != self.world_api.day:
                    raise StaleGameSessionError("NPC 对话属于旧对局")
                if result is not None:
                    self._round2_conversation_groups.append(result)
                    if all(result["team_intent"].values()):
                        self._round2_promised_npcs.update(participants)
                self._round2_attempts += 1
                self._finish_round2_actor(actor)
                return self._round2_conversation_payload(include_messages=False)

        with self._lock:
            self._validate_game_instance(instance)
            self._finish_round2_actor(actor)
            return self._round2_conversation_payload(include_messages=False)

    def _finish_round2_actor(self, actor):
        self._round2_processed_actors.add(actor)
        if actor in self._round2_actor_queue:
            self._round2_actor_queue.remove(actor)
        if not self._round2_actor_queue or len(self._round2_conversation_groups) >= self.round2_group_limit():
            self._round2_complete = True
        self._autosave_snapshot_quietly()

    def _round2_order_round_actors(self, available: list[str]) -> list[str]:
        # Deterministic initiator loop. Partner selection is still dynamic and
        # delegated to the LLM using trust / affinity / suspicion context.
        return [npc_id for npc_id in sorted(available) if self.world_api.is_alive(npc_id)]

    def _round2_choose_actor_candidate(
        self,
        actor_id: str,
        available: list[str],
        *,
        negotiation_round: int,
    ) -> dict[str, Any] | None:
        committed = actor_id in self._round2_promised_npcs
        llm_choice = self._round2_llm_actor_choice(actor_id, available, committed, negotiation_round)
        if llm_choice is not None:
            return llm_choice
        return self._round2_fallback_actor_choice(actor_id, available, committed, negotiation_round)

    def _round2_llm_actor_choice(
        self,
        actor_id: str,
        available: list[str],
        committed: bool,
        negotiation_round: int,
    ) -> dict[str, Any] | None:
        names = {
            npc_id: npc_display_name(self._NPC_PROFILES[npc_id])
            for npc_id in available
        }
        unpromised = [npc_id for npc_id in available if npc_id not in self._round2_promised_npcs and npc_id != actor_id]
        failed_contacts = sorted(self._round2_failed_contacts.get(actor_id, set()))
        system = (
            "You decide one NPC's round-2 private teaming action in Mist Island. "
            "Every NPC is a self-interested player fighting to survive; they must vary partners across the day "
            "to gather intel from many angles, not repeat the same 2-3 person conversation. "
            "Return strict JSON only. Schema: "
            "{\"action\":\"talk|maintain\",\"partners\":[\"npc_id\"]}. "
            "Use action=maintain only if this NPC already has an oral team and chooses not to betray or seek another promise. "
            "If action=talk, partners must contain 1 or 2 ids, making a 2-3 person conversation including the actor. "
            "Avoid picking a partner whose recent_pair_counts with the actor is already >=1 unless no other option remains."
        )
        user = json.dumps({
            "day": int(self.world_api.day),
            "negotiation_round": negotiation_round,
            "actor": {"id": actor_id, "name": names[actor_id], "already_has_oral_team": committed},
            "available_npcs": [{"id": npc_id, "name": names[npc_id]} for npc_id in available if npc_id != actor_id],
            "preferred_unteamed_partners": unpromised,
            "failed_contacts_to_avoid": failed_contacts,
            "recent_pair_counts": {
                f"{npc_id}": int(getattr(self, "_round2_pair_count", {}).get(tuple(sorted((actor_id, npc_id))), 0))
                for npc_id in available if npc_id != actor_id
            },
            "appearance_counts": {npc_id: int(getattr(self, "_round2_actor_appearance", {}).get(npc_id, 0))
                                   for npc_id in available},
            "relationships": self._round2_relationship_context(available).get(actor_id, {}),
            "recent_memories": self._round2_recent_memory_context([actor_id]).get(actor_id, []),
            "instruction": (
                "Choose the partner(s) that give this actor the strategic edge for tomorrow's fog gathering. "
                "Diversify: if a partner already appears in recent_pair_counts >= 1 with you, strongly prefer a partner with lower count. "
                "Never re-pair with the same partner twice unless nobody else is viable. "
                "If the actor has no oral team, choose action=talk and prefer unteamed partners not in failed_contacts_to_avoid. "
                "If the actor already has an oral team, either maintain it with no dialogue, or betray by choosing action=talk with new partners. "
                "Do not force teams here; this is only an oral negotiation attempt."
            ),
        }, ensure_ascii=False)
        try:
            if isinstance(self._chat_client._inner, LLMManager):
                candidates = self._round2_rank_partners(actor_id, [actor for actor in available if actor != actor_id])
                contacts = self._round2_relationship_context(available).get(actor_id, {})
                options = [
                    [index, names[actor], contacts.get(actor, {}),
                     self._round2_pair_count.get(tuple(sorted((actor_id, actor))), 0),
                     *self._team_experience(actor_id, actor)]
                    for index, actor in enumerate(candidates, 1)
                ]
                system = (
                    f"{self._npc_role_prompt(actor_id)}\n准备为今天的搜集私下找一两个人谈。"
                    "每项依次是序号、姓名、关系、接触次数、共同合作次数、背叛你的次数。优先考虑可信且没谈过的人。"
                    '只返回简短 JSON，例如 {"partners":[2,4]}。'
                    + ('已有合意队友，维持原意向可用 {"partners":[]}。' if committed else "至少选一位。")
                    + "\n"
                    + self._memory_prompt_block([actor_id], query="组队 搜集 合作 自愿值班",
                                                excluded_mentions=self._dead_npc_aliases())
                )
                user = json.dumps({"候选人": options}, ensure_ascii=False)
                slots = " | ".join(json.dumps(str(index)) for index in range(1, len(candidates) + 1))
                roster = '(slot ("," slot)?)?' if committed else 'slot ("," slot)?'
                grammar = r'root ::= "{\"partners\":[" ' + roster + ' "]}"\nslot ::= ' + slots
                raw = self._chat_client.chat(build_chat_messages(system, [], user),
                                             json_mode=True, temperature=0.55, timeout_seconds=8, grammar=grammar)
                data = self._parse_llm_json_object(raw)
                partners = data.get("partners")
                if partners == []:
                    return {"skip": True}
                if not isinstance(partners, list) or not 1 <= len(partners) <= 2:
                    return None
                data["partners"] = [candidates[int(item) - 1] if
                    str(item).isdecimal() and 1 <= int(item) <= len(candidates) else item
                    for item in partners]
                return self._normalize_round2_actor_choice(data, actor_id, available, negotiation_round)
            raw = self._chat_client.generate(self._npc_role_prompt(actor_id) + "\n" + system,
                                             user, json_mode=True, temperature=0.85)
            data = self._parse_llm_json_object(raw)
            return self._normalize_round2_actor_choice(data, actor_id, available, negotiation_round)
        except Exception as exc:
            logging.getLogger("game.chat").warning(
                "round2 actor choice LLM failed actor=%s round=%s err=%s",
                actor_id,
                negotiation_round,
                exc,
            )
            return None

    def _normalize_round2_actor_choice(
        self,
        data: Any,
        actor_id: str,
        available: list[str],
        negotiation_round: int,
    ) -> dict[str, Any] | None:
        if not isinstance(data, dict):
            return None
        action = str(data.get("action", "talk")).strip().lower()
        if action in {"maintain", "keep", "skip", "none", "wait"}:
            return {"skip": True} if (actor_id in self._round2_promised_npcs or action in {"skip", "none", "wait"}) else None
        raw_partners = data.get("partners") or data.get("partner_ids") or []
        if not isinstance(raw_partners, list):
            return None
        known = set(available)
        partners = [
            item for item in raw_partners
            if isinstance(item, str) and item in known and item != actor_id
        ]
        partners = list(dict.fromkeys(partners))[:2]
        failed = self._round2_failed_contacts.get(actor_id, set())
        if any(partner in failed for partner in partners):
            partners = [partner for partner in partners if partner not in failed]
            if not partners:
                return None
        if not partners:
            return None
        participants = [actor_id, *partners]
        if self._round2_group_seen(participants):
            return None
        if len(participants) not in (2, 3):
            return None
        return {
            "participants": participants,
            "forced": False,
            "source": "llm_actor_choice",
            "initiator_id": actor_id,
            "negotiation_round": negotiation_round,
        }

    def _round2_fallback_actor_choice(
        self,
        actor_id: str,
        available: list[str],
        committed: bool,
        negotiation_round: int,
    ) -> dict[str, Any] | None:
        if committed and random.random() >= 0.25:
            return None
        failed = self._round2_failed_contacts.get(actor_id, set())
        unpromised = [
            npc_id for npc_id in available
            if npc_id != actor_id and npc_id not in self._round2_promised_npcs and npc_id not in failed
        ]
        candidates = unpromised or [
            npc_id for npc_id in available
            if npc_id != actor_id and npc_id not in failed
        ] or [npc_id for npc_id in available if npc_id != actor_id]
        partners = self._round2_rank_partners(actor_id, candidates)
        if not partners:
            return None
        preferred_count = 2 if len(partners) >= 2 and random.random() < 0.35 else 1
        participants = next(
            ([actor_id, *subset] for count in (preferred_count, 3 - preferred_count)
             for subset in combinations(partners, count) if not self._round2_group_seen([actor_id, *subset])),
            None,
        )
        if participants is None:
            return None
        return {
            "participants": participants,
            "forced": False,
            "source": "fallback_actor_choice",
            "initiator_id": actor_id,
            "negotiation_round": negotiation_round,
        }

    def _round2_group_seen(self, participants):
        return any(set(group["participants"]) == set(participants) for group in self._round2_conversation_groups)

    def _round2_record_failed_contacts(self, participants: list[str]) -> None:
        for actor_id in participants:
            contacts = self._round2_failed_contacts.setdefault(actor_id, set())
            contacts.update(other for other in participants if other != actor_id)

    def _round2_build_forced_groups(self, available: list[str]) -> list[dict[str, Any]]:
        unpromised = [npc_id for npc_id in available if npc_id not in self._round2_promised_npcs]
        promised = [npc_id for npc_id in available if npc_id in self._round2_promised_npcs]
        groups: list[dict[str, Any]] = []
        while len(unpromised) >= 2:
            size = 3 if len(unpromised) >= 3 else 2
            participants = unpromised[:size]
            unpromised = unpromised[size:]
            groups.append({
                "participants": participants,
                "forced": True,
                "source": "forced_unteamed",
                "negotiation_round": self.ROUND2_MAX_NEGOTIATION_ROUNDS + 1,
            })
        if len(unpromised) == 1:
            actor_id = unpromised[0]
            partners = self._round2_rank_partners(actor_id, promised)
            if partners:
                groups.append({
                    "participants": [actor_id, partners[0]],
                    "forced": True,
                    "source": "forced_with_existing_team_member",
                    "negotiation_round": self.ROUND2_MAX_NEGOTIATION_ROUNDS + 1,
                })
        return groups

    def _round2_build_candidate_groups(self, npc_ids: list[str]) -> list[dict[str, Any]]:
        if len(npc_ids) < 2:
            return []
        llm_groups = self._round2_llm_candidate_groups(npc_ids)
        if llm_groups:
            return llm_groups
        return self._round2_fallback_candidate_groups(npc_ids)

    def _round2_llm_candidate_groups(self, npc_ids: list[str]) -> list[dict[str, Any]]:
        names = {
            npc_id: npc_display_name(self._NPC_PROFILES[npc_id])
            for npc_id in npc_ids
        }
        relationship_context = self._round2_relationship_context(npc_ids)
        memory_context = self._round2_recent_memory_context(npc_ids)
        system = (
            "You are selecting private NPC negotiation groups for round 2 of a local survival game. "
            "NPCs are only making oral promises for later resource gathering. "
            "A gathering team must have 2 or 3 people. NPCs may talk to multiple different people and may backstab later. "
            "Return strict JSON only: {\"groups\":[[\"npc_id\",\"npc_id\"],[\"npc_id\",\"npc_id\",\"npc_id\"]]}. "
            "Use only provided NPC ids. Each group must contain 2 or 3 unique ids."
        )
        user = json.dumps({
            "day": int(self.world_api.day),
            "round": 2,
            "npcs": [{"id": npc_id, "name": names[npc_id]} for npc_id in npc_ids],
            "relationships": relationship_context,
            "recent_memories": memory_context,
            "instruction": (
                "Prefer high-trust or useful partners when relationships exist. "
                "If relationships are neutral, choose varied plausible contacts. "
                "Create enough groups so most NPCs get a chance to talk, but repeated NPCs are allowed."
            ),
        }, ensure_ascii=False)
        try:
            raw = self._chat_client.generate(system, user, json_mode=True, temperature=0.9)
            data = self._parse_llm_json_object(raw)
            return self._normalize_round2_candidate_groups(data.get("groups"), npc_ids)
        except Exception as exc:
            logging.getLogger("game.chat").warning(
                "round2 partner selection LLM failed err=%s",
                exc,
            )
            return []

    def _normalize_round2_candidate_groups(self, raw_groups: Any, npc_ids: list[str]) -> list[dict[str, Any]]:
        if not isinstance(raw_groups, list):
            return []
        known = set(npc_ids)
        seen: set[tuple[str, ...]] = set()
        groups: list[dict[str, Any]] = []
        for raw_group in raw_groups:
            if not isinstance(raw_group, list):
                continue
            participants = [item for item in raw_group if isinstance(item, str) and item in known]
            participants = list(dict.fromkeys(participants))
            if len(participants) not in (2, 3):
                continue
            key = tuple(sorted(participants))
            if key in seen:
                continue
            seen.add(key)
            groups.append({"participants": participants, "forced": False, "source": "llm"})
        return groups

    def _round2_fallback_candidate_groups(self, npc_ids: list[str]) -> list[dict[str, Any]]:
        shuffled = list(npc_ids)
        random.shuffle(shuffled)
        groups: list[dict[str, Any]] = []
        seen: set[tuple[str, ...]] = set()
        for npc_id in shuffled:
            partners = self._round2_rank_partners(npc_id, [item for item in npc_ids if item != npc_id])
            if not partners:
                continue
            size = 3 if len(partners) >= 2 and random.random() < 0.35 else 2
            participants = [npc_id, *partners[: size - 1]]
            key = tuple(sorted(participants))
            if key in seen:
                continue
            seen.add(key)
            groups.append({"participants": participants, "forced": False, "source": "trust_random"})
        if not groups and len(shuffled) >= 2:
            groups.append({"participants": shuffled[:2], "forced": False, "source": "random"})
        return groups

    def _round2_rank_partners(self, npc_id: str, candidates: list[str]) -> list[str]:
        scored: list[tuple[float, str]] = []
        try:
            state = self.adapter.integrated.system.get_state(npc_id)
            relationships = state.relationships
        except Exception:
            relationships = {}
        has_relationship_signal = any(candidate in relationships for candidate in candidates)
        # 出场次数越多越冷门 → 显著抬升未使用/少使用组合的分数
        pair_counts = getattr(self, "_round2_pair_count", {}) or {}
        appear = getattr(self, "_round2_actor_appearance", {}) or {}
        for candidate in candidates:
            relationship = relationships.get(candidate)
            if relationship is None:
                score = random.random() if not has_relationship_signal else 0.5 + random.uniform(-0.2, 0.2)
            else:
                score = (
                    relationship.trust * 0.55
                    + relationship.affinity * 0.30
                    - relationship.suspicion * 0.35
                    + random.uniform(-0.12, 0.12)
                )
            key = tuple(sorted((npc_id, candidate)))
            # 每对已聊过 1 次 → 分数 -0.35；已聊过 2 次 → -0.7；避免复读
            score -= 0.35 * float(pair_counts.get(key, 0))
            # 已出场次数：稍微惩罚常客，让冷门 NPC 更容易上桌
            score -= 0.10 * float(appear.get(candidate, 0))
            cooperation, betrayals = self._team_experience(npc_id, candidate)
            score += 0.18 * min(cooperation, 3) - 0.45 * min(betrayals, 3)
            scored.append((score, candidate))
        scored.sort(reverse=True)
        return [candidate for _, candidate in scored]

    def _round2_relationship_context(self, npc_ids: list[str]) -> dict[str, dict[str, dict[str, float]]]:
        context: dict[str, dict[str, dict[str, float]]] = {}
        for npc_id in npc_ids:
            try:
                relationships = self.adapter.integrated.system.get_state(npc_id).relationships
            except Exception:
                relationships = {}
            visible: dict[str, dict[str, float]] = {}
            for target_id in npc_ids:
                if target_id == npc_id or target_id not in relationships:
                    continue
                relation = relationships[target_id]
                visible[target_id] = {
                    "trust": round(float(relation.trust), 3),
                    "suspicion": round(float(relation.suspicion), 3),
                    "affinity": round(float(relation.affinity), 3),
                }
            context[npc_id] = visible
        return context

    def _round2_recent_memory_context(self, npc_ids: list[str]) -> dict[str, list[str]]:
        dead_aliases = self._dead_npc_aliases()
        return {
            npc_id: [summary for summary in self._recent_memory_summaries(npc_id, limit=6)
                     if not any(alias in summary for alias in dead_aliases)]
                    + self._recent_npc_transcript(npc_id, dead_aliases)
            for npc_id in npc_ids
        }

    def _recent_memory_summaries(self, npc_id: str, *, limit: int = 6) -> list[str]:
        try:
            records = self.adapter.integrated.planner.memory.list_for_agent(npc_id)[-limit:]
        except Exception:
            records = []
        summaries: list[str] = []
        for record in records:
            summary = str(getattr(record, "summary", "") or "").strip()
            if summary:
                summaries.append(summary)
        return summaries

    def _memory_prompt_block(self, npc_ids: list[str], *, query: str = "",
                             excluded_mentions: set[str] = frozenset(), night_only=False) -> str:
        lines: list[str] = []
        store = self.adapter.integrated.planner.memory
        for npc_id in npc_ids:
            profile = self._NPC_PROFILES.get(npc_id)
            name = npc_display_name(profile) if profile else npc_id
            records = store.list_for_agent(npc_id)[-5:]
            if query:
                records = [*store.retrieve(npc_id, query, top_k=4), *reversed(records)]
            if records:
                lines.append(f"{name} 的近期记忆：")
                seen = set()
                for record in records:
                    if record.summary in seen or any(alias in record.summary for alias in excluded_mentions):
                        continue
                    if "team_result" in record.tags and npc_id not in record.participants:
                        continue
                    if night_only and self._mentions_gather_plan(record.summary):
                        continue
                    seen.add(record.summary)
                    is_conversation = set(record.tags).intersection({"talk_response", "npc_dialogue", "campfire_dialogue"})
                    note = "【当时的说法】" if is_conversation else "【记忆记录】"
                    lines.append(f"- {note}{record.summary[:180]}")
                    if len(seen) == 5:
                        break
            else:
                lines.append(f"{name} 的近期记忆：暂无。")
            recent = self._recent_npc_transcript(npc_id, excluded_mentions, night_only=night_only)
            if recent:
                lines.append(f"{name} 最近亲耳听到的聊天（发言不等于事实）：")
                lines.extend(f"- {line}" for line in recent)
        return "\n".join(lines)

    def _recent_npc_transcript(self, actor, excluded_mentions, *, night_only=False):
        recent = []
        with self._lock:
            for entry in reversed(self._chat_log):
                kind = entry.get("kind")
                if kind == "campfire" and actor in entry.get("participants", []):
                    lines = [("玩家", entry.get("player_message")), (entry.get("npc_name"), entry.get("npc_reply"))]
                elif night_only:
                    continue
                elif kind == "player_npc" and entry.get("npc_id") == actor:
                    lines = [("玩家", entry.get("player_message")), (entry.get("npc_name"), entry.get("npc_reply"))]
                elif kind == "npc_npc" and actor in entry.get("participants", []):
                    lines = [(line["speaker"], line["content"]) for line in self._round2_scoped_messages(entry)]
                elif kind == "team_chat" and actor in entry.get("participants", []):
                    lines = [(line["speaker"], line["content"]) for line in entry.get("messages", [])]
                else:
                    continue
                for speaker, content in reversed(lines):
                    if not content or (night_only and self._mentions_gather_plan(content)):
                        continue
                    line = f"{speaker}：{content[:110]}"
                    if not any(alias in line for alias in excluded_mentions):
                        recent.append(line)
                    if len(recent) == 4:
                        return list(reversed(recent))
        return list(reversed(recent))

    def _round2_forced_group_for_unpromised(self, npc_id: str, npc_ids: list[str]) -> list[str]:
        others = [item for item in npc_ids if item != npc_id]
        group = [npc_id, *others[:2]]
        return group[:3] if len(group) >= 3 else group[:2]

    def round2_overhear_conversation(self, group_id: str) -> dict[str, Any]:
        """Reveal exactly one round-2 dialogue group to the player."""
        with self._lock:
            self._require_phase("NPC conversations", self.PHASE_ROUND2_ENTRY)
            self._ensure_round2_state_for_current_day()
            if not self._round2_conversation_started:
                return self._round2_conversation_payload(include_messages=False)
            group = next(
                (item for item in self._round2_conversation_groups if item.get("id") == group_id),
                None,
            )
            if group is None:
                raise ValueError("Unknown dialogue group")
            if group_id not in self._round2_overheard_group_ids:
                if len(self._round2_overheard_group_ids) >= self.ROUND2_MAX_OVERHEARS:
                    raise ValueError("今天的偷听次数已用完")
                self._round2_overheard_group_ids.append(group_id)
                self._mark_round2_group_overheard(group_id)
                self._round2_overheard_group_id = group_id
                self._autosave_snapshot_quietly()
            self._round2_overheard_group_id = group_id
            return self._round2_conversation_payload(include_messages=True)

    def _ensure_round2_state_for_current_day(self) -> None:
        current_day = int(self._flow["day"])
        if self._round2_day is None:
            self._round2_day = current_day
        stale_groups = any(group.get("day") != current_day for group in self._round2_conversation_groups)
        if self._round2_day != current_day or stale_groups:
            self._reset_round2_state(current_day)
        if len(self._round2_conversation_groups) >= self.round2_group_limit():
            self._round2_complete = True
            return
        if self._round2_conversation_started and not self._round2_complete:
            available = [
                npc_id for npc_id in (self._round2_available_npcs or sorted(self.agent_ids))
                if self.world_api.is_alive(npc_id)
            ]
            self._round2_available_npcs = available
            initiated = self._round2_processed_actors | {
                group.get("initiator_id")
                for group in self._round2_conversation_groups
                if isinstance(group.get("initiator_id"), str)
            }
            if not self._round2_actor_queue:
                remaining = [npc_id for npc_id in self._round2_order_round_actors(available) if npc_id not in initiated]
                if remaining:
                    self._round2_actor_queue = remaining
                else:
                    self._round2_complete = True

    def round2_group_limit(self) -> int:
        alive_npcs = sum(self.world_api.is_alive(actor) for actor in self.agent_ids)
        return max(0, alive_npcs - 1)

    def _mark_round2_group_overheard(self, group_id: str) -> None:
        for entry in self._chat_log:
            if entry.get("kind") == "npc_npc" and entry.get("round2_group_id") == group_id:
                entry["overheard"] = True
                entry["visibility"] = "overheard"
                break

    def _round2_outside_aliases(self, participants) -> set[str]:
        return {
            alias for actor in ("player", *self.agent_ids) if actor not in participants
            for alias in (actor, self._round3_agent_display_name(actor))
        }

    def _round2_scoped_messages(self, group):
        participants = group.get("participants", [])
        participant_names = group.get("participant_names", {})
        names = {participant_names.get(actor) or self._round3_agent_display_name(actor)
                 for actor in participants}
        outsiders = self._round2_outside_aliases(participants)
        return [
            dict(line) for line in group.get("messages", [])
            if isinstance(line, dict) and line.get("speaker") in names
            and isinstance(line.get("content"), str)
            and not any(alias in line["content"] for alias in outsiders)
        ]

    def _round2_conversation_payload(self, *, include_messages: bool) -> dict[str, Any]:
        groups = []
        for group in self._round2_conversation_groups:
            is_overheard = group.get("id") in self._round2_overheard_group_ids
            public = {
                "id": group["id"],
                "day": int(group.get("day", self._flow["day"])),
                "negotiation_round": int(group.get("negotiation_round", 1)),
                "initiator_id": group.get("initiator_id"),
                "source": group.get("source", ""),
                "dialogue_source": group.get("dialogue_source", ""),
                "participants": list(group["participants"]),
                "participant_names": dict(group["participant_names"]),
                "overheard": is_overheard,
                "hidden": not is_overheard,
            }
            if is_overheard:
                public["accepted"] = bool(group["accepted"])
                public["forced"] = bool(group["forced"])
                public["team_members"] = list(group.get("team_members", []))
                public["messages"] = self._round2_scoped_messages(group)
                speakers = {line["speaker"] for line in public["messages"]}
                public["team_intent"] = {name: value for name, value in group.get("team_intent", {}).items()
                                         if name in speakers}
            groups.append(public)
        return {
            "ok": True,
            "day": int(self._flow["day"]),
            "started": bool(self._round2_conversation_started),
            "complete": bool(self._round2_complete),
            "groups": groups,
            "max_groups": self.round2_group_limit(),
            "overheard_group_id": self._round2_overheard_group_id,
            "overheard_group_ids": list(self._round2_overheard_group_ids),
            "max_overhears": self.ROUND2_MAX_OVERHEARS,
            "remaining_overhears": max(0, self.ROUND2_MAX_OVERHEARS - len(self._round2_overheard_group_ids)),
            "negotiation_round": int(self._round2_negotiation_round),
            "max_negotiation_rounds": self.ROUND2_MAX_NEGOTIATION_ROUNDS,
            "teams": [list(team) for team in self._round2_teams],
        }

    def _round2_generate_group_dialogue(
        self,
        participants: list[str],
        *,
        forced: bool,
        attempt_index: int,
        negotiation_round: int | None = None,
        initiator_id: str | None = None,
        source: str = "",
    ) -> dict[str, Any] | None:
        names = {
            npc_id: npc_display_name(self._NPC_PROFILES[npc_id])
            for npc_id in participants
        }
        location_id = (self.world_api.get_position(participants[0]) or {}).get("location_id", "square")
        instance, day = self._game_instance_id, self.world_api.day
        if any(not self.world_api.is_alive(actor) for actor in participants):
            return None
        outsiders = self._round2_outside_aliases(participants)
        roster = "、".join(names.values())
        messages: list[dict[str, str]] = []
        intent: dict[str, bool | None] = {}
        deadline = monotonic() + 28
        for actor in participants:
            name = names[actor]
            partners = "、".join(value for key, value in names.items() if key != actor)
            system = (
                f"你扮演幸存者{name}。\n{self._npc_role_prompt(actor)}\n"
                f"第{day}天，正在和{partners}私下谈今天的搜集。"
                f"在场成员只有：{roster}。只与在场的人讨论这支队伍。"
                "只给自己或在场成员提议分工，别点名、邀请或替任何不在场的人安排任务。"
                "搜集目标是食物和淡水。只代表自己说话，可同意、犹豫或拒绝。"
                "组队只是口头意向，可反悔，正式队伍稍后确认。"
                "根据性格给出一个具体顾虑、条件或分工，用自己的口吻，别重复其他发言。"
                '返回 JSON：{"content":"你的口语发言", "team_intent":true}。'
                "明确愿意填 true，拒绝填 false，犹豫填 null。每次只说一句。\n"
                + self._memory_prompt_block([actor], query=" ".join(participants) + " 组队 搜集 承诺 自愿值班",
                                            excluded_mentions=outsiders)
            )
            heard = "\n".join(f"{line['speaker']}：{line['content']}" for line in messages)
            question = "根据听到的内容谈你的意向。" if heard else "先开口试探对方是否愿意一起搜集。"
            for try_index in range(2):
                remaining = deadline - monotonic()
                if remaining < 1:
                    break
                prompt = system
                if try_index:
                    prompt += f"\n重写一句，只讨论{roster}能做什么。用「我」说明自己的条件或能负责的事。"
                try:
                    raw = self._chat_client.chat(
                        build_chat_messages(prompt, [], f"{heard}\n{question}"),
                        json_mode=True, temperature=0.55, timeout_seconds=remaining,
                    )
                    data = self._parse_llm_json_object(raw)
                    content = data.get("content")
                    spoken = strip_speaker_prefix(content if isinstance(content, str) else "", name)
                    valid, reason = validate_dialogue_reply(question, spoken,
                        [line["content"] for line in messages], speaker_names=tuple(names.values()))
                    if not valid:
                        raise ValueError(reason)
                    if any(alias in spoken for alias in outsiders):
                        raise ValueError("dialogue mentions someone outside the group")
                except ValueError as exc:
                    logging.getLogger("game.chat").info("round2 rejected actor=%s reason=%s", actor, exc)
                    continue
                except Exception as exc:
                    logging.getLogger("game.chat").warning("round2 inference failed actor=%s error=%s", actor, type(exc).__name__)
                    break
                messages.append({"speaker": name, "content": spoken})
                intent[name] = self._team_intent_value(data.get("team_intent"), spoken)
                break
            if name not in intent:
                break

        dialogue_source = "model"
        if len(messages) != len(participants):
            if isinstance(self._chat_client._inner, LLMManager):
                return None
            messages, intent = self._fallback_round2_group_dialogue(
                participants, names, forced=forced, attempt_index=attempt_index)
            dialogue_source = "offline"
        accepted = False
        team_members: list[str] = []
        with self._lock:
            self._validate_game_instance(instance)
            if day != self.world_api.day or self._round2_complete:
                return None
            if any(not self.world_api.is_alive(actor) for actor in participants):
                return None
            if len(self._round2_scoped_messages({"participant_names": names,
                                                "participants": participants, "messages": messages})) != len(messages):
                return None
            self._require_phase("NPC conversations", self.PHASE_ROUND2_ENTRY)
            group_id = f"day{int(self.world_api.day)}_round2_dialogue_{len(self._round2_conversation_groups) + 1}"
            # 记录 pair / 出场次数（用于后续组的多样化选择）
            try:
                for pid in participants:
                    self._round2_actor_appearance[pid] = self._round2_actor_appearance.get(pid, 0) + 1
                for i in range(len(participants)):
                    for j in range(i + 1, len(participants)):
                        key = tuple(sorted((participants[i], participants[j])))
                        self._round2_pair_count[key] = self._round2_pair_count.get(key, 0) + 1
            except Exception:
                pass
            self._record_npc_group_dialogue_event(
                participants,
                location_id,
                messages,
                intent,
                accepted,
                forced,
                group_id,
                negotiation_round,
                initiator_id,
                source,
            )
            self._append_chat_log(
                kind="npc_npc",
                npc_id=None,
                npc_name=" × ".join(names.values()),
                location_id=location_id,
                payload={
                    "round2_group_id": group_id,
                    "negotiation_round": int(negotiation_round or self._round2_negotiation_round),
                    "initiator_id": initiator_id,
                    "source": source,
                    "dialogue_source": dialogue_source,
                    "participants": list(participants),
                    "participant_names": dict(names),
                    "messages": messages,
                    "team_intent": intent,
                    "accepted": accepted,
                    "forced": forced,
                    "team_members": team_members,
                    "visibility": "private",
                    "overheard": False,
                },
            )
            return {
                "id": group_id,
                "day": int(self.world_api.day),
                "negotiation_round": int(negotiation_round or self._round2_negotiation_round),
                "initiator_id": initiator_id,
                "source": source,
                "dialogue_source": dialogue_source,
                "participants": list(participants),
                "participant_names": dict(names),
                "messages": messages,
                "team_intent": intent,
                "accepted": accepted,
                "forced": forced,
                "team_members": team_members,
            }

    def _parse_round2_messages(self, data: Any, names: dict[str, str]) -> list[dict[str, str]]:
        # 兼容多种字段名 / 顶层数组 / 每条为字符串
        raw_messages: list = []
        if isinstance(data, dict):
            for key in ("dialogue", "messages", "conversation", "lines", "utterances"):
                v = data.get(key)
                if v:
                    raw_messages = v
                    break
        elif isinstance(data, list):
            raw_messages = data
        messages: list[dict[str, str]] = []
        allowed = set(names.values())
        fallback_names = list(names.values())
        for index, item in enumerate(raw_messages):
            speaker = ""
            content = ""
            if isinstance(item, dict):
                # 常见键名兜底
                for sk in ("speaker", "name", "role", "who"):
                    val = item.get(sk)
                    if val:
                        speaker = str(val).strip()
                        break
                for ck in ("content", "text", "utterance", "line", "message"):
                    val = item.get(ck)
                    if val:
                        content = str(val).strip()
                        break
            elif isinstance(item, str):
                text = item.strip()
                # 尝试解析 "名字：内容" 或 "名字: 内容"
                for sep in ("：", ":"):
                    if sep in text:
                        left, right = text.split(sep, 1)
                        if left.strip() in allowed:
                            speaker = left.strip()
                            content = right.strip()
                            break
                if not content:
                    content = text
            if not content:
                continue
            if speaker not in allowed:
                speaker = fallback_names[index % len(fallback_names)]
            messages.append({"speaker": speaker, "content": content})
        if not messages:
            raise ValueError("no round2 dialogue parsed")
        return messages

    def _parse_round2_intent(self, data: Any, names: dict[str, str]) -> dict[str, bool]:
        # Round 2 只聊天不组队：无论 LLM 返回什么，intent 强制为全 False
        del data
        return {name: False for name in names.values()}

    def _parse_llm_json_object(self, raw: str) -> dict[str, Any]:
        text = (raw or "").strip()
        if not text:
            raise ValueError("empty LLM response")
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                raise
            data = json.loads(text[start:end + 1])
        if not isinstance(data, dict):
            raise ValueError("LLM response JSON must be an object")
        return data

    def _fallback_round2_group_dialogue(
        self,
        participants: list[str],
        names: dict[str, str],
        *,
        forced: bool,
        attempt_index: int,
    ) -> tuple[list[dict[str, str]], dict[str, bool]]:
        """离线回退：只交换意向、不做组队承诺。"""
        display_names = [names[npc_id] for npc_id in participants]
        team_size = len(display_names)
        openers = [
            "你明天打算跟谁一起走？我还在挑人。",
            "先聊聊看——你想去哪块雾区？",
            "我不急着定队友，先想知道你怎么打算的。",
            "有些人我信不过，你觉得谁靠谱？",
            "值班的事回头再说，先说说你的路线。",
        ]
        replies = [
            "我也没定，看谁愿意分账清楚。",
            "我倾向靠边缘转一圈，深处太险。",
            "我先观望，问过几个人再决定。",
            "还没想好，你别催——我怕押错人。",
            "我今天状态一般，明天再看谁能配合。",
        ]
        refusals = [
            "我现在什么也不承诺，改天再说。",
            "问归问，别指望我今天点头。",
            "先各自想想，晚点再碰头。",
        ]
        # 用 attempt_index 打散选择，避免每次都相同
        base = attempt_index * 7
        messages: list[dict[str, str]] = []
        # 第一句：发起人
        messages.append({
            "speaker": display_names[0],
            "content": openers[(base + team_size) % len(openers)],
        })
        # 中间人的回应
        for idx in range(1, team_size):
            name = display_names[idx]
            if forced:
                messages.append({
                    "speaker": name,
                    "content": replies[(base + idx) % len(replies)],
                })
            else:
                # 让第二个人回应, 第三个人有 1/2 机会拒绝
                if idx == 2 and (base + attempt_index) % 2 == 0:
                    messages.append({
                        "speaker": name,
                        "content": refusals[(base + idx) % len(refusals)],
                    })
                else:
                    messages.append({
                        "speaker": name,
                        "content": replies[(base + idx * 3) % len(replies)],
                    })
        # 发起人收尾
        messages.append({
            "speaker": display_names[0],
            "content": "先聊到这，回头我再想想跟谁走。",
        })
        # 意图：Round 2 只聊天不组队，全部为 False
        intent: dict[str, bool] = {name: False for name in display_names}
        return messages, intent

    def _record_npc_group_dialogue_event(
        self,
        participants: list[str],
        location_id: str,
        messages: list[dict[str, str]],
        intent: dict[str, bool | None],
        accepted: bool,
        forced: bool,
        group_id: str,
        negotiation_round: int | None = None,
        initiator_id: str | None = None,
        source: str = "",
    ) -> None:
        description = "\n".join(
            f"{message['speaker']}：{message['content']}" for message in messages
        )
        event = self.adapter.event_from_player_action(
            "npc_dialogue",
            actor_id=participants[0],
            target_id=participants[1],
            location_id=location_id,
            payload={
                "participants": list(participants),
                "day": int(self.world_api.day),
                "round": 2,
                "round2_group_id": group_id,
                "negotiation_round": int(negotiation_round or self._round2_negotiation_round),
                "initiator_id": initiator_id,
                "source": source,
                "messages": messages,
                "team_intent": dict(intent),
                "accepted": accepted,
                "forced": forced,
                "description": description,
                "visibility": "private",
                "memory_recipient_ids": list(participants),
            },
        )
        recipients = [
            npc_id for npc_id in participants
            if npc_id in self.adapter.integrated.system.list_agents()
        ]
        if recipients:
            self.adapter.handle_event(event, recipients)
        else:
            self.adapter.event_bus.emit("game_event.handled", participants[0], {"event": event.to_dict(), "targets": []})

    def _append_chat_log(
        self,
        *,
        kind: str,
        npc_id: str | None,
        npc_name: str,
        location_id: str,
        payload: dict[str, Any],
    ) -> None:
        """Append one chat entry so the player can review it later."""
        import time as _time
        with self._lock:
            self._chat_seq += 1
            entry = {
                "id": self._chat_seq,
                "day": int(self.world_api.day),
                "kind": kind,  # "player_npc" or "npc_npc"
                "npc_id": npc_id,
                "npc_name": npc_name,
                "location_id": location_id,
                "timestamp": _time.time(),
                **payload,
            }
            self._chat_log.append(entry)

    def chat_history(
        self,
        *,
        kind: str | None = None,
        npc_id: str | None = None,
        day: int | None = None,
        limit: int = 100,
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return chat history filtered by kind / npc / day, newest last."""
        limit = max(1, min(int(limit), 500))
        with self._lock:
            items = list(self._chat_log)
        if kind:
            items = [e for e in items if e.get("kind") == kind]
        if before_id is not None:
            items = [e for e in items if e["id"] < before_id]
        items = [entry for entry in items
                 if (entry.get("kind") != "npc_npc" or entry.get("overheard"))
                 and (entry.get("kind") != "team_chat" or entry.get("visibility") != "private"
                      or "player" in entry.get("participants", []))]
        if day is not None:
            items = [e for e in items if e.get("day") == int(day)]
        if npc_id:
            def _matches(entry: dict[str, Any]) -> bool:
                if entry.get("npc_id") == npc_id:
                    return True
                participants = entry.get("participants")
                if isinstance(participants, list):
                    return npc_id in participants
                return entry.get("npc_a") == npc_id or entry.get("npc_b") == npc_id
            items = [e for e in items if _matches(e)]
        visible = []
        for item in items[-limit:]:
            entry = {key: value for key, value in item.items() if key != "inner_thought"}
            if entry.get("round2_group_id"):
                entry["messages"] = self._round2_scoped_messages(entry)
                speakers = {line["speaker"] for line in entry["messages"]}
                entry["team_intent"] = {name: value for name, value in entry.get("team_intent", {}).items()
                                        if name in speakers}
            visible.append(entry)
        return visible

    def _stamina_observation(self, npc_id: str) -> str:
        system = self.adapter.integrated.system
        observed = []
        for actor in self.agent_ids:
            if not self.world_api.is_alive(actor):
                continue
            state = system.get_state(actor)
            observed.append((actor, min(state.energy, state.health)))
        if len(observed) < 2:
            return "现在能比较的人太少，谁会掉队还说不准。"
        weakest = min(condition for _, condition in observed)
        candidates = [actor for actor, condition in observed if condition == weakest]
        if len(candidates) != 1:
            return "目前没有唯一状态最低的人，缺乏区分依据。"
        candidate = candidates[0]
        who = "你自己" if candidate == npc_id else npc_display_name(self._NPC_PROFILES[candidate])
        return f"{who}目前可观察状态偏弱，是否会掉队尚不确定。"

    def _record_player_npc_chat_event(
        self,
        *,
        npc_id: str,
        player_id: str,
        location_id: str,
        player_message: str,
        reply: str,
        team_intent: bool | None = None,
    ) -> None:
        """Record the already-generated NPC reply without creating another utterance."""
        event = self.adapter.event_from_player_action(
            "talk_response", actor_id=npc_id, target_id=player_id,
            location_id=location_id,
            payload={
                "success": True,
                "player_id": player_id,
                "npc_id": npc_id,
                "player_message": player_message,
                "reply": reply,
                "team_intent": team_intent,
                "description": f"第 {self.world_api.day} 天私聊。玩家说：{player_message}。你当时答：{reply}",
                "day": self.world_api.day,
                "participants": [player_id, npc_id],
                "knowledge_source": "conversation",
                "visibility": "private",
                "memory_recipient_ids": [npc_id],
            },
        )
        if npc_id in self.adapter.integrated.system.list_agents():
            self.adapter.handle_event(event, [npc_id])
        else:
            self.adapter.event_bus.emit("game_event.handled", npc_id, {"event": event.to_dict(), "targets": []})

    def _record_npc_dialogue_event(
        self,
        npc_a: str,
        npc_b: str,
        location_id: str,
        messages: list[dict[str, str]],
    ) -> None:
        """Persist the actual NPC-NPC dialogue as one event and memory source."""
        description = "\n".join(
            f"{message['speaker']}：{message['content']}" for message in messages
        )
        event = self.adapter.event_from_player_action(
            "npc_dialogue",
            actor_id=npc_a,
            target_id=npc_b,
            location_id=location_id,
            payload={
                "npc_a": npc_a,
                "npc_b": npc_b,
                "messages": messages,
                "description": description,
                "visibility": "private",
                "memory_recipient_ids": [npc_a, npc_b],
            },
        )
        recipients = [
            npc_id for npc_id in (npc_a, npc_b)
            if npc_id in self.adapter.integrated.system.list_agents()
        ]
        if recipients:
            self.adapter.handle_event(event, recipients)
        else:
            self.adapter.event_bus.emit(
                "game_event.handled", npc_a,
                {"event": event.to_dict(), "targets": []},
            )

    def night_status(self):
        with self._lock:
            day = self.world_api.day
            alive_count = len(self.world_api.alive_agents)
            exile_limit = self.world_api.exile_limit(alive_count)
            exile = self._request_results.get(f"night:exile:{day}")
            if exile is None and self._flow["round"] == 4 and exile_limit == 0:
                exile = {"skipped": True, "proposals": [], "exiled": []}
            return deepcopy({"day": day, "alive_count": alive_count,
                             "exile_votes_required": self.world_api.exile_votes_required(alive_count),
                             "exile_limit": exile_limit,
                             "exile_nomination_limit": MAX_EXILE_NOMINATIONS,
                             "exile": exile,
                             "duty": self._request_results.get(f"night:duty:{day}")})

    def _resolve_night_watch_roster(self):
        alive = sorted(self.world_api.alive_agents)
        if "player" not in alive or len(alive) < SHIFT_COUNT:
            self._flow["phase"] = self.PHASE_ENDED
        elif len(alive) == SHIFT_COUNT and self._flow["phase"] == self._PHASES_BY_ROUND[4]:
            self._assign_night_watch(alive)
            progress = self._game_progress["round4"]
            progress.update(duty=alive, duty_ready=True, duty_vote_open=False)
            self._request_results[f"night:duty:{self.world_api.day}"] = {
                "duty": alive, "votes": {}, "ballots": [], "volunteers": [], "automatic": True,
            }

    def cast_exile_ballot(self, nominees, *, expected_day, game_instance_id):
        with self._lock:
            key = self._night_request_key("exile", expected_day, game_instance_id)
            if key in self._request_results:
                return deepcopy(self._request_results[key])
            self._require_phase("流放投票", self._PHASES_BY_ROUND[4])
            if self.world_api.exile_limit(len(self.world_api.alive_agents)) == 0:
                raise PhaseError("EXILE_UNAVAILABLE", "幸存者不足四人，已跳过流放")
            if not isinstance(nominees, list):
                raise ValueError("请提交提名名单或明确弃权")
            alive = sorted(self.world_api.alive_agents)
            if self.world_api.day in self._exile_settled_days:
                result = {"proposals": [], "exiled": [entry["agent_id"]
                    for entry in self.world_api.world_state.death_log
                    if entry["day"] == self.world_api.day and entry["cause"] == "exiled"]}
                self._request_results[key] = result
                self._autosave_snapshot_quietly()
                return deepcopy(result)
            exiled = self.settle_exile(nominees)
            records = self.world_api.world_state.vote_records.get(self.world_api.day, [])
            proposals = []
            proposed = list(dict.fromkeys([*nominees, *(record["target"] for record in records
                            if record["round_id"].startswith("bonfire:"))]))
            for nominee in proposed:
                supporters = {record["voter"] for record in records
                              if record["round_id"] == f"bonfire:{nominee}"
                              and record["voter"] in alive and record["voter"] != nominee}
                proposals.append({"candidate": nominee, "eligible": len(alive) - 1, "alive_at_vote": len(alive),
                        "votes_required": self.world_api.exile_votes_required(len(alive)),
                        "ballots": [{"voter": voter, "support": voter in supporters,
                                     "abstained": voter not in supporters}
                                for voter in alive if voter != nominee],
                    "votes": len(supporters)})
            result = {"proposals": proposals, "exiled": exiled,
                      "exile_limit": self.world_api.exile_limit(len(alive))}
            self._remember_ballots("exile", [
                {**ballot, "target": proposal["candidate"]}
                for proposal in proposals for ballot in proposal["ballots"]]
                or [{"voter": voter, "target": None, "abstained": True} for voter in alive], observers=alive)
            self._request_results[key] = result
            self._autosave_snapshot_quietly()
            return deepcopy(result)

    def prepare_night_settlement(self, *, expected_day=None, game_instance_id=None):
        with self._lock:
            key = self._night_request_key("prepare", expected_day, game_instance_id)
            if key in self._request_results:
                return self._request_results[key]
            if self._flow["phase"] == self.PHASE_NIGHT_SETTLE:
                return {"duty": list(self.world_api.shift_agents), "flow": self._flow_state()}
            self._require_phase("篝火结算", self._PHASES_BY_ROUND[4])
            night = self.night_status()
            if night["exile"] is None or night["duty"] is None:
                raise ValueError("请先提交流放投票或弃权，再确认值班结果")
            duty = night["duty"]["duty"]
            alive = set(self.world_api.alive_agents)
            if len(set(duty)) != SHIFT_COUNT or not set(duty) <= alive:
                raise ValueError("值班名单已变化，请重新确认")
            self._assign_night_watch(duty)
            response = {"duty": duty, "exiled": night["exile"]["exiled"], "flow": self._flow_state()}
            self._request_results[key] = response
            self._autosave_snapshot_quietly()
            return response

    def _assign_night_watch(self, duty):
        result = self.world_api.do_assign_duty(duty[0], duty[0], "night_watch", duty_targets=duty)
        if not result.success:
            raise ValueError(result.reason)
        self._flow["phase"] = self.PHASE_NIGHT_SETTLE
        self._route_new_world_events()

    def _night_request_key(self, operation, expected_day, game_instance_id):
        self._validate_game_instance(game_instance_id)
        day = self.world_api.day if expected_day is None else expected_day
        if type(day) is not int or not 1 <= day < TOTAL_DAYS:
            raise ValueError("无效的夜间结算日期")
        key = f"night:{operation}:{day}"
        if day != self.world_api.day and key not in self._request_results:
            raise ValueError("该夜间操作属于其他日期")
        return key

    def settle_daily(self, *, expected_day=None, game_instance_id=None) -> dict[str, Any]:
        with self._lock:
            key = self._night_request_key("daily", expected_day, game_instance_id)
            if key in self._request_results:
                return self._request_results[key]
            if self._flow["phase"] != self.PHASE_NIGHT_SETTLE:
                raise WrongRoundError("只有第四回合才能执行每日结算")
            day = int(self.world_api.day)
            if day in self._daily_settled_days:
                raise ValueError(f"Daily settlement already completed for day {day}")
            was_alive = self.world_api.is_alive("player")
            cost = self.world_api.world_state.daily_consumption("player")
            result = self.world_api.settle_daily_survival()
            if was_alive and self.world_api.is_alive("player"):
                result["player_consumption"] = cost
            next_day = int(self.world_api.day)
            alive = self.world_api.alive_agents
            if next_day >= TOTAL_DAYS:
                self.world_api.world_state.day = next_day = TOTAL_DAYS
            if len(alive) < SHIFT_COUNT or "player" not in alive:
                phase = self.PHASE_ENDED
            elif next_day == TOTAL_DAYS:
                phase = self.PHASE_RESCUE
            else:
                phase = self.PHASE_ROUND1_CHAT
            self._flow = {
                "day": next_day,
                "round": 1,
                "phase": phase,
            }
            self._game_progress["current_round"] = 1
            self._game_progress["round_completed"] = [False, False, False, False]
            self._game_progress["talked_npc_ids"] = []
            self._reset_round2_state(int(self.world_api.day))
            self._reset_round3_state(int(self.world_api.day))
            self._daily_settled_days.add(day)
            self._route_new_world_events()
            self._request_results[key] = result
            self._autosave_snapshot_quietly()
            return result

    def settle_exile(self, nominees=None) -> list[str]:
        with self._lock:
            self._require_phase("流放结算", self._PHASES_BY_ROUND[4])
            day = int(self.world_api.day)
            if day in self._exile_settled_days:
                return []
            alive = sorted(self.world_api.alive_agents)
            if self.world_api.exile_limit(len(alive)) == 0:
                return []
            nominees = [] if nominees is None else nominees
            if (not isinstance(nominees, list) or len(nominees) > MAX_EXILE_NOMINATIONS
                    or any(not isinstance(actor, str) or actor == "player" or actor not in alive for actor in nominees)
                    or len(set(nominees)) != len(nominees)):
                raise ValueError(f"可提名最多 {MAX_EXILE_NOMINATIONS} 名不同的存活 NPC")
            ballots = [("player", target, "玩家提名") for target in nominees]
            mentioned = self._campfire_exile_mentions()
            for voter in alive:
                if voter == "player":
                    continue
                eligible = [candidate for candidate in alive if candidate != voter]
                if eligible:
                    target = self._choose_night_vote_target(voter, eligible)
                    supported = []
                    for candidate in eligible:
                        if self._team_experience(voter, candidate)[1]:
                            priority, reason = 0, "根据亲历背叛投票"
                        elif candidate != target:
                            continue
                        elif candidate in mentioned:
                            priority, reason = 2, "参考本晚篝火讨论"
                        else:
                            priority, reason = 3, "从候选人中随机投票"
                        supported.append((priority, candidate != target, candidate, reason))
                    for _, _, candidate, reason in sorted(supported)[:MAX_EXILE_NOMINATIONS]:
                        ballots.append((voter, candidate, reason))
            for voter, target, reason in ballots:
                self.world_api.do_vote_exile(voter, target, round_id=f"bonfire:{target}", reason=reason)
            exiled = self.world_api.settle_exile_votes(round_prefix="bonfire:") if ballots else []
            self._exile_settled_days.add(day)
            self._route_new_world_events()
            self._resolve_night_watch_roster()
            return exiled

    def _choose_night_vote_target(self, voter: str, eligible: list[str], *, duty: bool = False) -> str:
        betrayals = {target: self._team_experience(voter, target)[1] for target in eligible}
        most = max(betrayals.values())
        candidates = [target for target in eligible if betrayals[target] == most]
        if duty and not most and "player" in candidates and len(candidates) > 1:
            weights = [0.8 if target == "player" else 1.0 for target in candidates]
            return random.choices(candidates, weights=weights, k=1)[0]
        if not most and self._flow["round"] == 4 and self.night_status()["exile"] is None:
            mentioned = self._campfire_exile_mentions()
            priority = self._campfire_self_exile_requests()
            preferred = [target for target in eligible if target in priority]
            if preferred:
                return random.choice(preferred)
            candidates.extend(target for target in eligible if target in mentioned)
        return random.choice(candidates)

    def _campfire_self_exile_requests(self):
        for line in self._game_progress["round4"]["group_messages"][-8:]:
            if line["speaker"] == "玩家" and any(
                self._player_is_exile_subject(sentence)
                and re.search(r"有本事|尽管|就来|试试|我愿意|我提议|我要求", sentence)
                and not re.search(r"不要|不能|不该|别|反对|不支持", sentence)
                for sentence in re.split(r"[。！？!?；;，,]", line["content"])
            ):
                return {"player"}
        return set()

    @staticmethod
    def _gather_offenders(group, victim):
        results = group["results"]
        if results.get(victim, {}).get("status") not in {"victim_of_alliance", "cheated", "death_risk"}:
            return set()
        return {actor for actor, result in results.items() if actor != victim
                and result.get("status") in {"betray", "alliance_betray"}}

    def _campfire_exile_mentions(self):
        targets = self._campfire_self_exile_requests()
        some_exile = r"流放|放逐|赶出营地|逐出营地"
        people = {actor: self._round3_agent_display_name(actor) for actor in self.world_api.alive_agents}
        if "player" in people:
            people["player"] = "玩家"
        speakers = {name: actor for actor, name in people.items()}
        for line in self._game_progress["round4"]["group_messages"][-8:]:
            message = line["content"]
            for sentence in re.split(r"[。！？!?；;]", message):
                if re.search(r"(?:不要|不能|不该|别|反对|不支持).{0,6}(?:" + some_exile + ")", sentence):
                    continue
                if re.search(r"我(?:提议|建议|支持)|应该", sentence) and re.search(some_exile, sentence):
                    targets.update(self._dialogue_subjects(sentence, people))
                if re.search(r"背叛|独吞|抢走|骗走", sentence):
                    speaker = speakers.get(line["speaker"])
                    for actor, name in people.items():
                        was_teammate = speaker and any({speaker, actor}.issubset(group["team"])
                            for groups in self.world_api.world_state.gather_log.values() for group in groups)
                        if was_teammate and re.search(
                            re.escape(name) + r"(?:他|她|白天|今天|昨天|之前|刚才|曾经|先|又|偷偷|当时|在搜集时|在雾里)*"
                            r"(?:背叛|独吞|抢走|骗走)", sentence,
                        ):
                            targets.add(actor)
        return targets

    def _rank_ballot_targets(self, actor: str, alive: list[str]) -> list[str]:
        return sorted((candidate for candidate in alive if candidate != actor),
                      key=lambda candidate: (-self._ballot_score(actor, candidate),
                                             self._ballot_tiebreak("escape", actor, candidate)))

    def _ballot_tiebreak(self, kind: str, voter: str, target: str) -> bytes:
        return sha256(f"{kind}:{self.world_api.day}:{voter}:{target}".encode()).digest()

    def _ballot_score(self, actor: str, candidate: str) -> float:
        relationships = self.adapter.integrated.system.get_state(actor).relationships
        relation = relationships.get(candidate)
        score = relation.trust + relation.affinity - relation.suspicion if relation else 0.9
        cooperation, betrayals = self._team_experience(actor, candidate)
        score += 0.2 * min(cooperation, 3) - 0.45 * min(betrayals, 3)
        memory = self.adapter.integrated.planner.memory
        relevant = memory.retrieve(actor, f"{candidate} team_result promise trade_result breach duty_volunteer 自愿值班", top_k=8)
        for record in relevant:
            if candidate not in record.participants:
                continue
            if "trade_result" in record.tags:
                score += 0.05
            if "duty_volunteer" in record.tags:
                score += 0.1
        return score

    def _remember_ballots(self, kind, ballots, *, observers=None):
        day = self.world_api.day
        label = {"exile": "流放", "duty": "值班", "escape": "登船"}[kind]
        memory = self.adapter.integrated.planner.memory
        observers = self.world_api.alive_agents if observers is None else observers
        for actor in sorted(set(self.agent_ids) & set(observers)):
            for ballot in ballots:
                voter, target = ballot["voter"], ballot["target"]
                volunteered = kind == "duty" and voter == target
                if volunteered:
                    memory.add(actor, f"第 {day} 天{self._round3_agent_display_name(voter)}在夜间投票中投给自己，自愿值班。",
                               tags=("vote_result", "duty", "duty_volunteer"), participants=[voter], importance=5,
                               metadata={"day": day, "ballot_type": kind, "volunteered": True, **ballot})
                    continue
                action = "弃权" if ballot.get("abstained") else "投票支持"
                subject = f"对{self._round3_agent_display_name(target)}" if target else ""
                memory.add(actor, f"第 {day} 天{label}投票，{self._round3_agent_display_name(voter)}{subject}{action}。",
                           tags=("vote_result", kind), participants=[item for item in (voter, target) if item], importance=4,
                           metadata={"day": day, "ballot_type": kind, **ballot})

    # ---- 第 5 天上船投票 ----
    def vote_escape(self, voter_id: str, target_id: str, reason: str = "") -> dict[str, Any]:
        with self._lock:
            self._require_phase("上船投票", self.PHASE_RESCUE)
            if voter_id != "player":
                raise ValueError("玩家只能提交自己的登船票")
            if any(v["voter"] == voter_id and v["target"] == target_id
                   for v in self.world_api.world_state.escape_votes):
                return {"success": True}
            r = self.world_api.vote_escape(voter_id, target_id, reason=reason)
            if not r.success:
                raise ValueError(r.reason)
            self._route_new_world_events()
            self._autosave_snapshot_quietly()
            return r.to_dict()

    def _npc_trade_limits(self, npc: str, incoming: str, outgoing: str, offered: int) -> tuple[int, int]:
        """Return the maximum purchase and payout for the NPC's current needs."""
        stock = self.world_api.get_private_inventory(npc)
        base = {"food": BASE_FOOD_PER_DAY, "water": BASE_WATER_PER_DAY}
        today = self.world_api.world_state.daily_consumption(npc)
        buy_limit = max(0, today[incoming] + base[incoming] - stock[incoming])
        purchase = min(offered, buy_limit)
        available = max(0, stock[outgoing] - today[outgoing])
        # Only units needed to survive today can earn a premium. Paying one
        # keeps enough outgoing stock for today and one more ordinary day.
        urgent_units = min(purchase, max(0, today[incoming] - stock[incoming]))
        extra = min(urgent_units, max(0, available - base[outgoing] - purchase))
        return purchase, min(available, purchase + extra)

    def _run_npc_supply_trades(self):
        """Give NPCs with a shortage a chance to exchange their spare resource."""
        if self._flow["phase"] != self.PHASE_ROUND1_CHAT or self.world_api.is_night():
            return
        world = self.world_api.world_state
        actors = [actor for actor in self.agent_ids if world.is_alive(actor)]
        resources = ("food", "water")
        changed = False
        for buyer in actors:
            stock = world.get_private_inventory(buyer)
            consumption = world.daily_consumption(buyer)
            for wanted, offered in (resources, resources[::-1]):
                spare = stock[offered] - consumption[offered]
                urgent = stock[wanted] < consumption[wanted]
                needs_reserve = stock[wanted] <= consumption[wanted] and spare >= 2
                if spare < 1 or not (urgent or needs_reserve):
                    continue
                for seller in actors:
                    if seller == buyer:
                        continue
                    purchase, payout = self._npc_trade_limits(seller, offered, wanted, 1)
                    if not purchase or not payout:
                        continue
                    give, receive = {offered: 1}, {wanted: 1}
                    trade_id = uuid4().hex
                    self.world_api.do_propose_trade(buyer, seller, give, receive)
                    result = self.world_api.do_accept_trade(buyer, seller, trade_id, give, receive)
                    if not result.success:
                        continue
                    food_or_water = {"food": "食物", "water": "淡水"}
                    for actor, partner, given, received in (
                        (buyer, seller, offered, wanted), (seller, buyer, wanted, offered),
                    ):
                        partner_name = self._round3_agent_display_name(partner)
                        self.adapter.integrated.planner.memory.add(
                            actor, f"第 {world.day} 天和{partner_name}成交，我给出 1 份{food_or_water[given]}，"
                                   f"收到 1 份{food_or_water[received]}。",
                            tags=("trade_result",), participants=(buyer, seller), importance=6,
                            metadata={"trade_id": trade_id, "day": world.day},
                        )
                    changed = True
                    break
                break
        if changed:
            self._route_new_world_events()

    def trade(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._require_round1_chat_phase()
            self._validate_game_instance(payload.get("game_instance_id"))
            quote_id = payload.get("quote_id")
            if quote_id is not None:
                if not isinstance(quote_id, str):
                    raise ValueError("无效报价编号")
                quote = self._request_results.get("quote:" + quote_id)
                if not quote or quote["day"] != self.world_api.day:
                    raise ValueError("报价不存在或已过期")
                if quote["status"] != "pending":
                    return quote
                if payload.get("accept") is not True:
                    quote["status"] = "rejected"
                else:
                    self._validate_player_chat_target("player", quote["npc_id"])
                    (incoming, offered), = quote["give"].items()
                    (outgoing, requested), = quote["receive"].items()
                    purchase, limit = self._npc_trade_limits(quote["npc_id"], incoming, outgoing, offered)
                    if purchase != offered or requested > limit:
                        quote.update(status="expired", reason="对方的需求或余量已变化，请重新报价。")
                        self._autosave_snapshot_quietly()
                        return quote
                    result = self.world_api.do_accept_trade(
                        "player", quote["npc_id"], quote_id, quote["give"], quote["receive"])
                    if not result.success:
                        raise ValueError("库存已变化，交易未完成")
                    quote["status"] = "completed"
                    received = "、".join(f"{count} {'食物' if name == 'food' else '淡水'}"
                                       for name, count in quote["give"].items())
                    given = "、".join(f"{count} {'食物' if name == 'food' else '淡水'}"
                                    for name, count in quote["receive"].items())
                    self.adapter.integrated.planner.memory.add(
                        quote["npc_id"], f"第 {self.world_api.day} 天和玩家成交，我给出 {given}，收到 {received}。",
                        tags=("trade_result",), participants=("player", quote["npc_id"]), importance=6,
                        metadata={"quote_id": quote_id, "day": self.world_api.day},
                    )
                    self._route_new_world_events()
                self._autosave_snapshot_quietly()
                return quote
            npc = _required_string(payload, "npc_id")
            self._validate_player_chat_target("player", npc)
            resource = _required_string(payload, "give")
            if resource not in {"food", "water"}:
                raise ValueError("请选择食物或淡水")
            desired = "water" if resource == "food" else "food"
            amount = payload.get("amount", 1)
            requested = payload.get("request_amount", amount)
            if any(type(value) is not int or not 1 <= value <= 9 for value in (amount, requested)):
                raise ValueError("报价数量须为 1 至 9")
            previous_id = payload.get("counter_to")
            previous = None
            if previous_id is not None:
                if not isinstance(previous_id, str):
                    raise ValueError("无效报价编号")
                previous = self._request_results.get("quote:" + previous_id)
                if (not previous or previous["npc_id"] != npc or previous["day"] != self.world_api.day
                        or previous["status"] != "pending"):
                    raise ValueError("原报价已失效")
            mine = self.world_api.get_private_inventory("player")
            if mine.get(resource, 0) < amount:
                raise ValueError("你的库存不足")
            give_count, payout_limit = self._npc_trade_limits(npc, resource, desired, amount)
            # A smaller counteroffer must preserve or improve the rate for the NPC.
            receive_count = min(payout_limit, requested * give_count // amount)
            if previous:
                previous["status"] = "superseded"
            if not receive_count:
                if previous:
                    self._autosave_snapshot_quietly()
                if not give_count:
                    reason = "对方暂时不需要这种物资。"
                elif not payout_limit:
                    reason = "对方没有可拿来交换的余量。"
                else:
                    reason = "对方只需要更少的物资，这个比例无法拆成整数份。请调整报价。"
                return {"status": "rejected", "reason": reason}
            quote_id = uuid4().hex
            quote = {"quote_id": quote_id, "day": self.world_api.day, "npc_id": npc,
                     "give": {resource: give_count}, "receive": {desired: receive_count}, "status": "pending",
                     "countered": give_count != amount or receive_count != requested}
            self.world_api.do_propose_trade("player", npc, quote["give"], quote["receive"])
            self._request_results["quote:" + quote_id] = quote
            self._route_new_world_events()
            self._autosave_snapshot_quietly()
            return quote

    def submit_escape_ballot(self, targets, game_instance_id) -> dict[str, Any]:
        with self._lock:
            self._validate_game_instance(game_instance_id)
            if self._escape_settled:
                return self.public_state()["rescue"]
            self._require_phase("登船投票", self.PHASE_RESCUE)
            if (not isinstance(targets, list)
                    or any(not isinstance(target, str) for target in targets)
                    or len(set(targets)) != len(targets)):
                raise ValueError("登船选票必须是不同的候选人")
            alive = self.world_api.alive_agents
            existing = {vote["target"] for vote in self.world_api.world_state.escape_votes
                        if vote["voter"] == "player"}
            if "player" not in alive or not set(targets).issubset(alive):
                raise ValueError("只能投票给存活的候选人")
            if len(existing.union(targets)) > ESCAPE_SLOTS:
                raise ValueError(f"登船投票最多可选 {ESCAPE_SLOTS} 人")
            for target in targets:
                if target not in existing:
                    result = self.world_api.vote_escape("player", target, reason="玩家选择")
                    if not result.success:
                        raise ValueError(result.reason)
            self.settle_escape()
            return self.public_state()["rescue"]

    def settle_escape(self) -> dict[str, Any]:
        with self._lock:
            if self._escape_settled:
                return self.public_state()["rescue"]
            self._require_phase("上船结算", self.PHASE_RESCUE)
            if getattr(self, "_escape_settled", False):
                raise ValueError("Escape settlement already completed")
            alive = sorted(self.world_api.alive_agents)
            for actor in alive:
                if actor == "player":
                    continue
                for target in self._rank_ballot_targets(actor, alive)[:ESCAPE_SLOTS]:
                    self.world_api.vote_escape(actor, target, reason="根据相处经历与信任投票")
            result = self.world_api.settle_escape()
            self._remember_ballots("escape", self.world_api.world_state.escape_votes)
            self._escape_settled = True
            self._flow["phase"] = self.PHASE_ENDED
            self._route_new_world_events()
            self._autosave_snapshot_quietly()
            return result

    def settle_gather(self, interaction_id: str, team_size: int = 2) -> list[dict[str, Any]]:
        """Prevent the legacy HTTP path from bypassing the confirmed team roster."""
        with self._lock:
            self._require_phase("搜集结算", self._PHASES_BY_ROUND[3])
            raise ValueError("请使用正式队伍的搜集面板结算")

    def _route_new_world_events(self) -> None:
        """Forward newly-created Role1 events to Role2 and Role3 once."""
        known_agents = set(self.adapter.integrated.system.list_agents())
        for raw_event in list(getattr(self.world_api.world_state, "game_events", [])):
            if not isinstance(raw_event, dict):
                continue
            event_id = raw_event.get("event_id")
            if not isinstance(event_id, str) or event_id in self._routed_world_event_ids:
                continue
            # Action results are already routed by Role4.  Mark their Role1
            # event IDs without sending a conflicting duplicate through Role2.
            consumed = self.adapter.integrated.planner.export_snapshot().get(
                "consumed_event_ids", []
            )
            if event_id in consumed:
                self._routed_world_event_ids.add(event_id)
                continue
            visible_event = dict(raw_event)
            actor_id = str(raw_event.get("actor_id", raw_event.get("source", "system")))
            if actor_id not in known_agents:
                visible_event["source"] = "system"
            raw_payload = dict(raw_event.get("payload", raw_event.get("data", {})) or {})
            raw_targets = raw_event.get("targets", raw_payload.get("affected_agent_ids", []))
            if not isinstance(raw_targets, list):
                raw_targets = [raw_targets] if raw_targets else []
            visible_targets = [str(item) for item in raw_targets if str(item) in known_agents]
            if raw_event.get("target_id") in known_agents and raw_event.get("target_id") not in visible_targets:
                visible_targets.append(str(raw_event["target_id"]))
            visible_event["targets"] = visible_targets
            payload = raw_payload
            payload["affected_agent_ids"] = visible_targets
            visible_event["payload"] = payload
            # Events concerning only Role1-owned NPCs must not enter Role2's
            # state store, because Role2 deliberately registers a smaller set.
            if not visible_targets:
                self._routed_world_event_ids.add(event_id)
                continue
            self.adapter.handle_role1_event(
                visible_event, timestamp=int(raw_event.get("timestamp", 0))
            )
            self._routed_world_event_ids.add(event_id)

    def save_snapshot(self) -> str:
        with self._lock:
            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.snapshot_path.with_name(self.snapshot_path.name + ".tmp")
            backup = self.snapshot_path.with_name(self.snapshot_path.name + ".bak")
            snapshot = self.export_snapshot()
            payload = json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True)
            with temporary.open("w", encoding="utf-8") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            if self.snapshot_path.exists():
                self.snapshot_path.replace(backup)
            temporary.replace(self.snapshot_path)
            self._unlock_current_ending()
            return str(self.snapshot_path)

    def _autosave_snapshot_quietly(self) -> None:
        try:
            self.save_snapshot()
        except Exception:
            logging.getLogger("game.snapshot").exception("autosave snapshot failed")

    def _snapshot_candidates(self) -> tuple[Path, Path]:
        return self.snapshot_path, self.snapshot_path.with_name(self.snapshot_path.name + ".bak")

    def load_snapshot(self) -> str:
        with self._lock:
            errors: list[str] = []
            for candidate in self._snapshot_candidates():
                if not candidate.exists():
                    continue
                try:
                    snapshot = json.loads(candidate.read_text(encoding="utf-8"))
                    self.import_snapshot(snapshot)
                    self._restore_chat_access()
                    self._game_instance_id = uuid4().hex
                    self._session_active = True
                    self._unlock_current_ending()
                    return str(candidate)
                except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                    errors.append(f"{candidate}: {exc}")
            if not errors:
                raise ValueError(f"Snapshot does not exist: {self.snapshot_path}")
            raise ValueError("Unable to restore local snapshot: " + " | ".join(errors))

    def _restore_chat_access(self) -> None:
        if self._flow["phase"] != self.PHASE_ROUND1_CHAT or not self.world_api.is_alive("player"):
            return
        meeting_point = None
        for actor in self.agent_ids:
            if not self.world_api.is_alive(actor):
                continue
            try:
                self.world_api.validate_talk("player", actor)
                return
            except TalkValidationError:
                meeting_point = meeting_point or self.world_api.get_position(actor)
        if meeting_point:
            self.world_api.set_position("player", meeting_point["x"], meeting_point["y"],
                                        meeting_point["location_id"])

    def export_snapshot(self) -> dict[str, Any]:
        """Export Role1, Role2, Role3 and Role4 state as one local save file."""
        return {
            "snapshot_version": self.SNAPSHOT_VERSION,
            "world": self.world_api.export_snapshot(),
            "role2": self.adapter.integrated.export_snapshot(),
            "role3": self.adapter.integrated.planner.export_snapshot(),
            "event_bus": self.adapter.event_bus.export_snapshot(),
            "request_results": json.loads(json.dumps(self._request_results)),
            "routed_world_event_ids": sorted(self._routed_world_event_ids),
            "daily_settled_days": sorted(self._daily_settled_days),
            "exile_settled_days": sorted(self._exile_settled_days),
            "escape_settled": bool(self._escape_settled),
            "round1_skipped_day": self._round1_skipped_day,
            "chat_log": list(self._chat_log),
            "chat_seq": int(self._chat_seq),
            "round2_conversations": {
                "day": self._round2_day,
                "started": bool(self._round2_conversation_started),
                "groups": list(self._round2_conversation_groups),
                "overheard_group_id": self._round2_overheard_group_id,
                "overheard_group_ids": list(self._round2_overheard_group_ids),
                "teams": [list(team) for team in self._round2_teams],
                "available_npcs": list(self._round2_available_npcs),
                "candidate_groups": list(self._round2_candidate_groups),
                "promised_npcs": sorted(self._round2_promised_npcs),
                "failed_contacts": {
                    npc_id: sorted(contacts)
                    for npc_id, contacts in sorted(self._round2_failed_contacts.items())
                },
                "actor_queue": list(self._round2_actor_queue),
                "processed_actors": sorted(self._round2_processed_actors),
                "negotiation_round": int(self._round2_negotiation_round),
                "forced_queue": list(self._round2_forced_queue),
                "attempts": int(self._round2_attempts),
                "complete": bool(self._round2_complete),
            },
            "round3_gather": {
                "day": self._round3_day,
                "completed": bool(getattr(self, "_round3_gather_completed", False)),
                "summary": json.loads(json.dumps(getattr(self, "_round3_gather_summary", None))),
                "teams": json.loads(json.dumps(self._round3_teams)),
                "pending_invites": [
                    {**invite, "invitees": list(invite["invitees"]),
                     "accepted": sorted(invite["accepted"]), "declined": sorted(invite["declined"])}
                    for invite in self._round3_pending_invites.values()
                    if invite["status"] == "pending" or "player" in [invite["inviter"], *invite["invitees"]]
                ],
                "messages": list(self._round3_group_chat_messages),
                "msg_seq": self._round3_msg_seq,
                "chat_msg_count": self._round3_chat_msg_count,
                "bootstrap_done": self._round3_bootstrap_done,
                "force_finalized": self._round3_force_finalized,
                "skipped": sorted(self._round3_skipped),
            },
            "game_progress": self.get_game_progress(),
            "flow": self._flow_state(),
        }

    def import_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore the complete local runtime after validating all sections."""
        if not isinstance(snapshot, dict) or snapshot.get("snapshot_version") != self.SNAPSHOT_VERSION:
            raise ValueError("Unsupported Role4 local snapshot version")
        required = (
            "world", "role2", "role3", "event_bus", "request_results",
            "routed_world_event_ids", "daily_settled_days", "exile_settled_days",
        )
        if any(key not in snapshot for key in required):
            raise ValueError("Local snapshot is missing a required runtime section")
        request_results = snapshot["request_results"]
        if not isinstance(request_results, dict):
            raise ValueError("request_results must be an object")
        routed_ids = snapshot["routed_world_event_ids"]
        if not isinstance(routed_ids, list) or not all(isinstance(item, str) for item in routed_ids):
            raise ValueError("routed_world_event_ids must be a string list")
        daily_days = snapshot["daily_settled_days"]
        exile_days = snapshot["exile_settled_days"]
        if not isinstance(daily_days, list) or not all(isinstance(item, int) for item in daily_days):
            raise ValueError("daily_settled_days must be an integer list")
        if not isinstance(exile_days, list) or not all(isinstance(item, int) for item in exile_days):
            raise ValueError("exile_settled_days must be an integer list")
        # Legacy snapshots predate client flow persistence.  They remain valid
        # but intentionally resume at the first round rather than guessing.
        chat_log = snapshot.get("chat_log", [])
        trusted_talked = self._talked_npc_ids_from_chat_log(chat_log)
        game_progress = snapshot.get("game_progress")
        normalized_progress = (
            self._default_game_progress()
            if game_progress is None else self._normalize_game_progress(
                game_progress,
                trusted_talked_npc_ids=trusted_talked,
            )
        )
        raw_flow = snapshot.get("flow")
        world_day = int(snapshot["world"].get("day", 0))
        normalized_flow = (
            self._flow_from_legacy_progress(normalized_progress, world_day)
            if raw_flow is None else self._validate_flow(raw_flow)
        )
        if normalized_flow["round"] != normalized_progress["current_round"]:
            raise ValueError("flow.round does not match game_progress.current_round")
        if normalized_flow["day"] != world_day:
            raise ValueError("flow.day does not match world day")

        round3_gather = snapshot.get("round3_gather", {})
        pending_invites = {}
        restored_teams = []
        if isinstance(round3_gather, dict) and round3_gather.get("day", world_day) == world_day:
            known = {"player", *self.agent_ids}
            alive = set(snapshot["world"]["alive_agents"])
            settled = round3_gather.get("completed") or bool(snapshot["world"]["gather_log"].get(
                str(world_day), snapshot["world"]["gather_log"].get(world_day)))
            raw_teams = round3_gather.get("teams", [])
            if not isinstance(raw_teams, list):
                raise ValueError("存档队伍列表无效")
            for team in raw_teams:
                try:
                    if not isinstance(team, dict):
                        raise ValueError("存档队伍格式无效")
                    members = self._team_membership([*restored_teams, team])
                    if not set(members) <= (known if settled else alive):
                        raise ValueError("存档队伍含无效成员")
                except ValueError:
                    if settled:
                        raise ValueError("已搜集的存档含冲突队伍，保留原有库存及存档")
                    continue
                restored_teams.append(deepcopy(team))
            occupied = self._team_membership(restored_teams)
            raw_invites = round3_gather.get("pending_invites", [])
            if not isinstance(raw_invites, list):
                raise ValueError("pending_invites must be a list")
            known = {"player", *self.agent_ids}
            for invite in raw_invites:
                if not isinstance(invite, dict):
                    raise ValueError("invalid saved team invitation")
                invite_id, inviter = invite.get("invite_id"), invite.get("inviter")
                invitees, accepted, declined = (invite.get(key) for key in ("invitees", "accepted", "declined"))
                if (not isinstance(invite_id, str) or not invite_id or invite_id in pending_invites
                        or not isinstance(inviter, str) or inviter not in known
                        or any(not isinstance(items, list) or any(not isinstance(actor, str) for actor in items)
                               for items in (invitees, accepted, declined))
                        or not 1 <= len(invitees) <= 2 or len(set(invitees)) != len(invitees)
                        or inviter in invitees or not set(invitees) <= known
                         or not (set(accepted) | set(declined)) <= set(invitees)
                         or set(accepted) & set(declined)
                         or invite.get("size") != len(invitees) + 1
                         or invite.get("status") not in {"pending", "formed", "cancelled"}):
                    raise ValueError("invalid saved team invitation")
                restored = {**invite, "invitees": list(invitees),
                            "accepted": set(accepted), "declined": set(declined)}
                members = {inviter, *invitees}
                if restored["status"] == "pending" and (
                        settled or members.intersection(occupied) or not members <= alive
                        or set(accepted) == set(invitees) or declined):
                    restored.update(status="cancelled", reason="存档中的邀请已经失效")
                pending_invites[invite_id] = restored

        # Snapshot state may contain old persona copies. Runtime state is kept,
        # but static identity is rebound to the current authoritative profiles.
        role2_snapshot = json.loads(json.dumps(snapshot["role2"]))
        raw_agents = role2_snapshot.get("agents", {})
        if set(raw_agents) != set(self._NPC_PROFILES):
            raise ValueError("Snapshot NPC IDs do not match authoritative profiles")
        positions = snapshot["world"].get("agent_positions", {})
        for npc_id, raw_agent in raw_agents.items():
            raw_agent["persona"] = self._authoritative_persona_payload(npc_id)
            raw_agent["state"]["location_id"] = positions.get(npc_id, {}).get(
                "location_id", self._NPC_PROFILES[npc_id]["living_area"]
            )

        # Validate all owned snapshots before mutating the live runtime.
        self.world_api.import_snapshot(snapshot["world"])
        self.adapter.integrated.import_snapshot(role2_snapshot)
        self.adapter.integrated.planner.restore_snapshot(snapshot["role3"])
        self.adapter.event_bus.restore_snapshot(snapshot["event_bus"])
        self._request_results = request_results
        self._routed_world_event_ids = set(routed_ids)
        self._daily_settled_days = set(daily_days)
        self._exile_settled_days = set(exile_days)
        self._escape_settled = bool(snapshot.get("escape_settled", False))
        self._round1_skipped_day = snapshot.get("round1_skipped_day")
        self._chat_log = list(chat_log)
        self._chat_seq = int(snapshot.get("chat_seq", len(self._chat_log)))
        round2 = snapshot.get("round2_conversations", {})
        if not isinstance(round2, dict):
            raise ValueError("round2_conversations must be an object")
        self._round2_conversation_started = bool(round2.get("started", False))
        round2_day = round2.get("day", normalized_flow["day"])
        self._round2_day = int(round2_day) if isinstance(round2_day, int) and not isinstance(round2_day, bool) else normalized_flow["day"]
        groups = round2.get("groups", [])
        teams = round2.get("teams", [])
        if not isinstance(groups, list) or not isinstance(teams, list):
            raise ValueError("round2 conversation groups and teams must be lists")
        self._round2_conversation_groups = list(groups)
        self._round2_processed_actors = {actor for actor in round2.get("processed_actors", []) if actor in self.agent_ids}
        self._round2_actor_appearance = {}
        self._round2_pair_count = {}
        for group in groups:
            participants = group.get("participants", [])
            for index, actor in enumerate(participants):
                self._round2_actor_appearance[actor] = self._round2_actor_appearance.get(actor, 0) + 1
                for other in participants[index + 1:]:
                    pair = tuple(sorted((actor, other)))
                    self._round2_pair_count[pair] = self._round2_pair_count.get(pair, 0) + 1
        self._round2_teams = [list(team) for team in teams if isinstance(team, list)]
        overheard = round2.get("overheard_group_id")
        self._round2_overheard_group_id = overheard if isinstance(overheard, str) else None
        overheard_ids = round2.get("overheard_group_ids")
        if isinstance(overheard_ids, list):
            restored_overheard_ids = [
                item for item in overheard_ids
                if isinstance(item, str)
            ]
            self._round2_overheard_group_ids = (
                restored_overheard_ids
                if self.ROUND2_MAX_OVERHEARS <= 0
                else restored_overheard_ids[:self.ROUND2_MAX_OVERHEARS]
            )
        elif self._round2_overheard_group_id:
            self._round2_overheard_group_ids = [self._round2_overheard_group_id]
        else:
            self._round2_overheard_group_ids = []
        available = round2.get("available_npcs", [])
        if not isinstance(available, list):
            raise ValueError("round2 available_npcs must be a list")
        self._round2_available_npcs = [item for item in available if isinstance(item, str)]
        candidate_groups = round2.get("candidate_groups", [])
        if not isinstance(candidate_groups, list):
            raise ValueError("round2 candidate_groups must be a list")
        self._round2_candidate_groups = list(candidate_groups)
        promised = round2.get("promised_npcs", [])
        if not isinstance(promised, list):
            raise ValueError("round2 promised_npcs must be a list")
        self._round2_promised_npcs = {
            item for item in promised
            if isinstance(item, str)
        }
        failed_contacts = round2.get("failed_contacts", {})
        if isinstance(failed_contacts, dict):
            self._round2_failed_contacts = {
                str(npc_id): {
                    str(item) for item in contacts
                    if isinstance(item, str)
                }
                for npc_id, contacts in failed_contacts.items()
                if isinstance(npc_id, str) and isinstance(contacts, list)
            }
        else:
            self._round2_failed_contacts = {}
        actor_queue = round2.get("actor_queue", [])
        self._round2_actor_queue = [
            item for item in actor_queue
            if isinstance(item, str)
        ] if isinstance(actor_queue, list) else []
        raw_negotiation_round = round2.get("negotiation_round", 1)
        self._round2_negotiation_round = (
            int(raw_negotiation_round)
            if isinstance(raw_negotiation_round, int) and not isinstance(raw_negotiation_round, bool)
            else 1
        )
        forced_queue = round2.get("forced_queue", [])
        self._round2_forced_queue = list(forced_queue) if isinstance(forced_queue, list) else []
        self._round2_attempts = int(round2.get("attempts", 0))
        self._round2_complete = bool(round2.get("complete", False))
        self._reset_round3_state(normalized_flow["day"])
        if isinstance(round3_gather, dict):
            gather_day = round3_gather.get("day", normalized_flow["day"])
            if gather_day == normalized_flow["day"]:
                self._round3_teams = restored_teams
                self._round3_pending_invites = pending_invites
                self._round3_group_chat_messages = list(round3_gather.get("messages", []))
                archived = {(entry.get("day"), entry.get("round3_message_id"))
                            for entry in self._chat_log if entry.get("kind") == "team_chat"}
                for message in self._round3_group_chat_messages:
                    if (message["day"], message["id"]) not in archived:
                        self._archive_round3_message(message)
                self._round3_msg_seq = int(round3_gather.get("msg_seq", 0))
                self._round3_chat_msg_count = int(round3_gather.get("chat_msg_count", 0))
                self._round3_bootstrap_done = bool(round3_gather.get("bootstrap_done", False))
                self._round3_force_finalized = bool(round3_gather.get("force_finalized", False))
                self._round3_skipped = set(round3_gather.get("skipped", [])) if len(alive) <= 1 else set()
                self._round3_gather_completed = bool(settled)
                summary = round3_gather.get("summary")
                self._round3_gather_summary = summary if isinstance(summary, dict) else None
            else:
                self._round3_gather_completed = False
                self._round3_gather_summary = None
        else:
            self._round3_gather_completed = False
            self._round3_gather_summary = None
        self._game_progress = normalized_progress
        self._flow = normalized_flow
        short_after_settlement = (
            world_day - 1 in self._daily_settled_days
            and len(self.world_api.alive_agents) < SHIFT_COUNT
        )
        if world_day >= TOTAL_DAYS:
            self.world_api.world_state.day = TOTAL_DAYS
            self.world_api.set_time_of_day("day")
            self._flow = {"day": TOTAL_DAYS, "round": 1,
                          "phase": self.PHASE_ENDED if (self._escape_settled or normalized_flow["phase"] == self.PHASE_ENDED
                                                        or short_after_settlement
                                                        or not self.world_api.is_alive("player")) else self.PHASE_RESCUE}
            self._game_progress["current_round"] = 1
        elif normalized_flow["round"] == 4:
            self.world_api.set_time_of_day("night")
            self._resolve_night_watch_roster()
        elif normalized_flow["phase"] == self.PHASE_ROUND1_CHAT and short_after_settlement:
            self._flow["phase"] = self.PHASE_ENDED

    def _authoritative_persona_payload(self, npc_id: str) -> dict[str, Any]:
        profile = self._NPC_PROFILES[npc_id]
        return {
            "agent_id": npc_id,
            "name": npc_display_name(profile),
            "role": profile["role"],
            "background": profile["backstory"],
            "personality": {"openness": 0.5, "conscientiousness": 0.5, "extraversion": 0.5, "agreeableness": 0.5, "neuroticism": 0.5},
            "abilities": ["talk", "move", "inspect", "wait"],
            "values": ["生存", "合作"],
        }


class RequestHandler(BaseHTTPRequestHandler):
    service: GameService

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        try:
            path, _, query = self.path.partition("?")
            if path == "/health":
                self._send_json({"ok": True, "agents": self.service.agent_ids})
            elif path == "/game/status":
                self._send_json(self.service.game_status())
            elif path == "/game/endings":
                self._send_json({"unlocked": self.service.ending_collection()})
            elif path == "/night/status":
                self._send_json(self.service.night_status())
            elif path == "/game/progress":
                self._send_json({
                    "ok": True,
                    "progress": self.service.get_game_progress(),
                    "flow": self.service._flow_state(),
                })
            elif path == "/state":
                self._send_json(self.service.public_state())
            elif path == "/events":
                limit = _query_int(query, "limit", 50)
                self._send_json({"events": self.service.events(limit)})
            elif path == "/chat/history":
                self._send_json({"history": self.service.chat_history(
                    kind=_query_str(query, "kind") or None,
                    npc_id=_query_str(query, "npc_id") or None,
                    day=_query_optional_int(query, "day"),
                    limit=_query_int(query, "limit", 100),
                    before_id=_query_optional_int(query, "before_id"),
                )})
            elif path == "/round2/conversations":
                self._send_json(self.service.round2_conversation_status())
            elif path == "/round3/group_chat":
                self._send_json(self.service.round3_group_chat_state())
            elif path == "/dev/config":
                self._send_json(self.service.get_dev_config())
            elif path == "/dev/llm_log":
                self._send_json(self.service.get_llm_log(_query_int(query, "limit", 50)))
            elif self._try_send_static(path):
                return
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
        except (ValueError, KeyError) as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception:
            logging.getLogger("game.http").exception("Unhandled GET request error path=%s", self.path)
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "游戏服务发生内部错误，请稍后重试")

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self._read_json()
            if self.path == "/actions":
                self._send_json(self.service.submit_player_action(payload))
            elif self.path == "/trade":
                self._send_json(self.service.trade(payload))
            elif self.path == "/npc/turn":
                self._send_json({
                    "results": self.service.run_npc_turn(
                        _required_string(payload, "agent_id")
                    )
                })
            elif self.path == "/npc/turn/all":
                self._send_json({"results": self.service.run_all_npc_turns()})
            elif self.path == "/gather/settle":
                interaction_id = _required_string(payload, "interaction_id")
                team_size = int(payload.get("team_size", 2))
                self._send_json({"results": self.service.settle_gather(interaction_id, team_size)})
            elif self.path == "/gather/start":
                _r = self.service.start_gather(
                    _required_string(payload, "target_id"),
                    _required_string(payload, "choice"),
                    payload.get("betray_target"),
                    _required_string(payload, "game_instance_id"),
                    day=_required_game_day(payload),
                    request_id=_required_string(payload, "request_id"),
                )
                # 兼容前端：results 是老字段（步骤列表），另附 summary
                self._send_json({"results": _r["steps"], "summary": _r["summary"]})
            elif self.path == "/companion/invite":
                self._send_json({"results": self.service.invite_companion_move(
                    _required_string(payload, "target_id"),
                    _required_string(payload, "destination"),
                )})
            elif self.path == "/settle/daily":
                self._send_json({"result": self.service.settle_daily(
                    expected_day=payload.get("day"), game_instance_id=payload.get("game_instance_id"))})
            elif self.path == "/night/prepare":
                self._send_json(self.service.prepare_night_settlement(
                    expected_day=_required_game_day(payload),
                    game_instance_id=_required_string(payload, "game_instance_id")))
            elif self.path == "/night/exile-ballot":
                self._send_json(self.service.cast_exile_ballot(payload.get("nominees"),
                    expected_day=_required_game_day(payload),
                    game_instance_id=_required_string(payload, "game_instance_id")))
            elif self.path == "/round3/tick":
                self._send_json(self.service.tick_gather_negotiation(
                    _required_string(payload, "game_instance_id"), _required_game_day(payload)))
            elif self.path == "/settle/exile":
                self._send_error(HTTPStatus.CONFLICT, "请先在夜间投票面板提交流放投票或弃权")
            elif self.path == "/vote/escape":
                self._send_json(self.service.vote_escape(
                    _required_string(payload, "voter_id"),
                    _required_string(payload, "target_id"),
                    reason=payload.get("reason", ""),
                ))
            elif self.path == "/settle/escape":
                if "targets" in payload:
                    self._send_json(self.service.submit_escape_ballot(
                        payload["targets"], _required_string(payload, "game_instance_id")))
                else:
                    self._send_json(self.service.settle_escape())
            elif self.path == "/snapshot/save":
                self._send_json({"path": self.service.save_snapshot()})
            elif self.path == "/snapshot/load":
                self._send_json({"path": self.service.load_snapshot()})
            elif self.path == "/game/reset":
                self._send_json({"ok": True, "state": self.service.reset_game()})
            elif self.path == "/game/progress":
                self._send_json({
                    "ok": True,
                    "progress": self.service.update_game_progress(payload.get("progress")),
                    "flow": self.service._flow_state(),
                })
            elif self.path == "/game/advance":
                self._send_json(self.service.advance_game(_required_string(payload, "game_instance_id")))
            elif self.path == "/game/force_skip":
                gid = payload.get("game_instance_id")
                self._send_json(self.service.force_skip_round(gid if isinstance(gid, str) else None))
            elif self.path == "/round3/force_start_gather":
                self._send_json(self.service.force_start_gather(
                    _required_string(payload, "game_instance_id"), day=_required_game_day(payload),
                    allow_player_reassign=payload.get("allow_player_reassign") is True,
                    expected_roster=payload.get("expected_roster")))
            elif self.path == "/round3/preview_roster":
                self._send_json(self.service.preview_gather_roster(
                    _required_string(payload, "game_instance_id"), _required_game_day(payload)))
            elif self.path == "/chat/talk":
                self._send_json(self.service.chat_talk(
                    _required_string(payload, "npc_id"),
                    _required_string(payload, "message"),
                    _required_string(payload, "game_instance_id"),
                    preset_id=payload.get("preset_id"),
                    message_id=payload.get("message_id"),
                ))
            elif self.path == "/chat/npc-dialogue":
                self._send_error(HTTPStatus.FORBIDDEN, "请从第二回合的对话组选择偷听", "OVERHEAR_REQUIRED")
            elif self.path == "/chat/npc-pairs":
                self._send_json({"pairs": self.service._NPC_PAIRS, "names": {
                    npc_id: npc_display_name(profile)
                    for npc_id, profile in self.service._NPC_PROFILES.items()
                }})
            elif self.path == "/round2/conversations":
                self._send_json(self.service.round2_start_conversations())
            elif self.path == "/round2/skip":
                self._send_json(self.service.round2_force_skip())
            elif self.path == "/round2/overhear":
                self._send_json(self.service.round2_overhear_conversation(
                    _required_string(payload, "group_id")
                ))
            elif self.path == "/round3/group_chat/send":
                team_id = payload.get("team_id")
                if team_id is not None and not isinstance(team_id, str):
                    raise ValueError("team_id must be a string")
                self._send_json(self.service.round3_send_message(
                    _required_string(payload, "content"),
                    team_id=team_id or None,
                    game_instance_id=_required_string(payload, "game_instance_id"),
                    day=_required_game_day(payload),
                ))
            elif self.path == "/round3/invite":
                invitees = payload.get("invitees")
                size = payload.get("size")
                if size is not None:
                    size = int(size)
                self._send_json(self.service.round3_invite(invitees, size=size,
                    game_instance_id=_required_string(payload, "game_instance_id"),
                    day=_required_game_day(payload), request_id=_required_string(payload, "request_id")))
            elif self.path == "/round3/invite/respond":
                if type(payload.get("accept")) is not bool:
                    raise ValueError("邀请答复必须是同意或拒绝")
                self._send_json(self.service.round3_invite_respond(
                    _required_string(payload, "invite_id"),
                    "player", payload["accept"],
                    game_instance_id=_required_string(payload, "game_instance_id"),
                    day=_required_game_day(payload),
                ))
            elif self.path == "/round3/invite/cancel":
                self._send_json(self.service.round3_cancel_invite(_required_string(payload, "invite_id"),
                    _required_string(payload, "game_instance_id"), _required_game_day(payload)))
            elif self.path == "/dev/config":
                self._send_json(self.service.save_dev_config(payload if isinstance(payload, dict) else {}))
            elif self.path == "/dev/llm_log/clear":
                self._send_json(self.service.clear_llm_log())
            elif self.path == "/round4/npc_speak":
                recent = payload.get("recent")
                self._send_json(self.service.round4_npc_speak(
                    [item for item in recent if isinstance(item, dict)] if isinstance(recent, list) else [],
                    _required_string(payload, "game_instance_id")))
            elif self.path == "/campfire/reply":
                self._send_json(self.service.campfire_reply(_required_string(payload, "message"),
                    _required_string(payload, "game_instance_id")))
            elif self.path == "/campfire/duty-ballot":
                self._send_json(self.service.campfire_duty_ballot(payload.get("player_vote"),
                    _required_string(payload, "game_instance_id"),
                    _required_game_day(payload)))
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
        except RoundNotCompletedError as exc:
            self._send_error(HTTPStatus.CONFLICT, str(exc), "ROUND_NOT_COMPLETED")
        except PhaseError as exc:
            self._send_error(HTTPStatus.CONFLICT, str(exc), exc.code)
        except AuthoritativeProgressError as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc), "AUTHORITATIVE_PROGRESS_REQUIRED")
        except ChatValidationError as exc:
            self._send_error(exc.status, str(exc), exc.code)
        except StaleGameSessionError as exc:
            self._send_error(HTTPStatus.CONFLICT, str(exc), "STALE_GAME_SESSION")
        except WrongRoundError as exc:
            self._send_error(HTTPStatus.CONFLICT, str(exc), "WRONG_ROUND")
        except RuntimeError as exc:
            self._send_error(HTTPStatus.CONFLICT, str(exc))
        except (ValueError, KeyError, TypeError) as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception:
            logging.getLogger("game.http").exception("Unhandled POST request error path=%s", self.path)
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "游戏服务发生内部错误，请稍后重试")

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_000_000:
            raise ValueError("request body must be a non-empty JSON object")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("request body must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")
        return payload

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _try_send_static(self, path: str) -> bool:
        from urllib.parse import unquote
        relative = "index.html" if path in {"", "/"} else unquote(path.lstrip("/"))
        if not relative or relative.startswith((".", "/")) or ".." in Path(relative).parts:
            return False
        target = (FRONTEND_ROOT / relative).resolve()
        try:
            target.relative_to(FRONTEND_ROOT.resolve())
        except ValueError:
            return False
        if not target.is_file():
            return False
        body = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Type", mimetypes.guess_type(str(target))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return True

    def _send_error(self, status: HTTPStatus, message: str, code: str | None = None) -> None:
        self._send_json({"ok": False, "error": message, "code": code or status.name}, status)


def create_server(
    host: str | None = None,
    port: int | None = None,
    *,
    client: Any | None = None,
) -> ThreadingHTTPServer:
    service = GameService(client)
    if os.environ.get("ROLE4_AUTO_LOAD_SNAPSHOT", "").strip().lower() in {"1", "true", "yes", "on"}:
        try:
            service.load_snapshot()
        except Exception:
            logging.getLogger("game.snapshot").info("No usable snapshot to auto-load", exc_info=True)

    class BoundRequestHandler(RequestHandler):
        pass

    BoundRequestHandler.service = service
    return ThreadingHTTPServer(
        (host or os.environ.get("ROLE4_HOST", "127.0.0.1"),
         port if port is not None else int(os.environ.get("ROLE4_PORT", "8080"))),
        BoundRequestHandler,
    )


def _required_game_day(payload: dict[str, Any]) -> int:
    day = payload.get("day")
    if type(day) is not int or not 1 <= day < TOTAL_DAYS:
        raise ValueError("组队操作必须指定有效日期")
    return day


def _required_string(payload: dict[str, Any], name: str) -> str:
    value = payload.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is required and must be a non-empty string")
    return value.strip()


def _query_int(query: str, name: str, default: int) -> int:
    for item in query.split("&"):
        key, _, value = item.partition("=")
        if key == name and value:
            return int(value)
    return default


def _query_str(query: str, name: str) -> str:
    from urllib.parse import unquote
    for item in query.split("&"):
        key, _, value = item.partition("=")
        if key == name and value:
            return unquote(value)
    return ""


def _query_optional_int(query: str, name: str) -> int | None:
    raw = _query_str(query, name)
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def main() -> None:
    server = create_server()
    print(f"Role4 service listening on http://{server.server_address[0]}:{server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
