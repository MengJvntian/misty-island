"""Small standard-library HTTP service for the unified Role4 runtime.

Run from the repository root with::

    python -m game.server

The service intentionally exposes public world state only.  Player actions are
converted to a Role2 Plan and validated before Role4 sends them to Role1's
WorldAPI.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import os
import random
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_ROOT = ROOT / "frontend"
from game.agents import Plan, PlanStep
from game.agents.models import AgentConfig, AgentState, Goal, Persona
from game.agents.plan_validator import PlanValidator
from game.llm import LLMManager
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

    def generate(self, system_prompt: str, user_prompt: str, *, json_mode=None, temperature=None):
        import time as _t, traceback as _tb
        started = _t.time()
        entry = {
            "ts": started,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "json_mode": json_mode,
            "temperature": temperature,
            "reply": "",
            "elapsed_ms": 0,
            "error": "",
        }
        try:
            out = self._inner.generate(system_prompt, user_prompt, json_mode=json_mode, temperature=temperature)
            entry["reply"] = out or ""
            return out
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            entry["elapsed_ms"] = int((_t.time() - started) * 1000)
            log = getattr(self._host, "_llm_log", None)
            if log is not None:
                log.append(entry)
                if len(log) > getattr(self._host, "_llm_log_max", 200):
                    del log[: len(log) - self._host._llm_log_max]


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
    ROUND2_MAX_OVERHEARS = 0  # 0 = 不限次数（GAME_INTRO 已改为可自由偷听所有组）
    ROUND2_MAX_NEGOTIATION_ROUNDS = 1
    ROUND2_MAX_GROUPS = 8  # 第二回合最多生成 8 组 NPC 对话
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
        self._npc_data_path = ROOT / "game" / "world" / "npc_data.json"
        self._dev_overrides_path = ROOT / "runtime" / "dev_overrides.json"
        self._load_npc_profiles()
        self._load_dev_overrides()
        self.validator = PlanValidator()
        self._lock = RLock()
        self.snapshot_path = Path(os.environ.get(
            "ROLE4_SNAPSHOT_PATH", str(ROOT / "runtime" / "game_snapshot.json")
        ))
        # A constructed world is not automatically a player-started session.
        self._session_active = False
        self._game_instance_id = uuid4().hex
        self._initialize_runtime()

    def _initialize_runtime(self, skip_tutorial: bool = False) -> None:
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
        self._round2_negotiation_round = 1
        self._round2_forced_queue: list[dict[str, Any]] = []
        self._round2_attempts = 0
        self._round2_complete = False
        self._round2_day: int | None = None
        self._round2_actor_appearance: dict[str, int] = {}
        self._round2_pair_count: dict[tuple[str, str], int] = {}
        self._reset_round3_state(day=1)
        self._game_progress = self._default_game_progress(skip_tutorial)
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
        if phase != self._PHASES_BY_ROUND[round_number]:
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

    def _default_game_progress(self, skip_tutorial: bool = False) -> dict[str, Any]:
        return {
            "current_round": 1,
            "round_completed": [False, False, False, False],
            "talked_npc_ids": [],
            "asked_presets": {},
            "presets_hidden": bool(skip_tutorial),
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
        enforce_round1: bool = False,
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
        if not isinstance(volunteers, list) or not all(isinstance(item, str) and item in npc_ids for item in volunteers):
            raise ValueError("round4.volunteers must contain known NPC IDs")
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
        round1_complete = len(trusted_talked) >= self.ROUND1_REQUIRED_TALKS
        normalized["round_completed"][0] = round1_complete
        if enforce_round1 and current_round >= 2 and not round1_complete:
            raise RoundNotCompletedError("完成至少一次 NPC 对话后才能进入下一回合")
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
                enforce_round1=False,
            )
            authoritative_fields = ("current_round", "round_completed", "talked_npc_ids")
            if any(normalized[field] != self._game_progress[field] for field in authoritative_fields):
                raise AuthoritativeProgressError("客户端不能修改权威回合进度")
            self._game_progress = normalized
            return json.loads(json.dumps(normalized))

    def force_skip_round(self, game_instance_id: str | None = None) -> dict[str, Any]:
        """强制跳过当前回合（任何回合可用）。
        R1: 免除必须聊过 NPC 的门槛；
        R2: 直接标 complete；
        R3: 先把所有落单幸存者塞进 2 人队/skipped，再标 complete；
        R4: 无效（Round 4 有自己的结算 → 请用每日结算按钮）。
        推进逻辑复用 advance_game。"""
        with self._lock:
            self._validate_game_instance(game_instance_id)
            current_round = int(self._flow["round"])
            if current_round == 1:
                # 允许绕过"至少聊 1 次 NPC"的门槛
                self._game_progress["round_completed"][0] = True
                # 塞一个占位 talked_npc_id，避免 advance_game 门槛
                if not self._game_progress["talked_npc_ids"]:
                    ids = list(self._NPC_PROFILES.keys())
                    if ids:
                        self._game_progress["talked_npc_ids"].append(ids[0])
            elif current_round == 2:
                self._round2_complete = True
                self._round2_conversation_started = True
            elif current_round == 3:
                # 强制收尾：把所有未组队者塞入现有 2 人队或标 skipped
                try:
                    self._round3_force_finalized = True
                    self._round3_force_settle_remaining()
                except Exception:
                    pass
            elif current_round == 4:
                raise ValueError("第四回合请使用每日结算按钮，无法用跳过")
        # 在锁外调用 advance_game
        return self.advance_game(game_instance_id)

    def force_start_gather(self, game_instance_id: str | None = None) -> dict[str, Any]:
        """Round 3 半途：把当前未组队的幸存者直接标为 skipped（无收益），
        允许已组队的成员立刻开始搜集。玩家如果未组队也会被跳过。"""
        with self._lock:
            self._validate_game_instance(game_instance_id)
            self._require_phase("Round 3 强制开始搜集", self._PHASES_BY_ROUND[3])
            leftover = self._round3_survivors_without_team()
            for aid in leftover:
                self._round3_skipped.add(aid)
                nm = self._round3_agent_display_name(aid)
                self._round3_append_message(
                    sender_id="system", kind="system",
                    content=(f"{nm} 未能加入任何队伍，玩家已开启搜集阶段，本回合无收益。"
                             if aid != "player"
                             else "你未能加入任何队伍，本回合被跳过搜集。"),
                    extra={"skipped_agent": aid, "manual_force": True},
                )
            # 作废所有 pending 邀请
            for inv in self._round3_pending_invites.values():
                if inv.get("status") == "pending":
                    inv["status"] = "cancelled"
            self._round3_force_finalized = True
            return self._round3_public_payload()

    def advance_game(self, game_instance_id: str | None = None) -> dict[str, Any]:
        """Atomically advance the local four-round day flow."""
        with self._lock:
            self._validate_game_instance(game_instance_id)
            current_round = int(self._flow["round"])
            if current_round == 1:
                if self._flow["phase"] != self.PHASE_ROUND1_CHAT:
                    raise PhaseError("INVALID_ROUND_TRANSITION", "当前回合不能继续推进")
                if not self._game_progress["round_completed"][0] or len(self._game_progress["talked_npc_ids"]) < self.ROUND1_REQUIRED_TALKS:
                    raise RoundNotCompletedError("完成至少一次 NPC 对话后才能进入下一回合")
            elif current_round == 2:
                if self._flow["phase"] != self.PHASE_ROUND2_ENTRY:
                    raise PhaseError("INVALID_ROUND_TRANSITION", "当前回合不能继续推进")
                if not self._round2_complete:
                    raise RoundNotCompletedError("NPC 对话组全部生成后，才能结束第二回合")
                self._game_progress["round_completed"][1] = True
            elif current_round == 3:
                if not self._round3_all_survivors_in_team():
                    missing = self._round3_survivors_without_team()
                    raise RoundNotCompletedError(f"还有 {len(missing)} 名幸存者未组队")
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
            return {"ok": True, "progress": self.get_game_progress(), "flow": self._flow_state()}

    def reset_game(self, skip_tutorial: bool = False) -> dict[str, Any]:
        """Discard all runtime state and start a brand-new game."""
        with self._lock:
            self._initialize_runtime(skip_tutorial)
            self._game_instance_id = uuid4().hex
            self._session_active = True
            return self.public_state()

    def game_status(self) -> dict[str, Any]:
        """Return whether the in-memory game may be continued without mutation."""
        with self._lock:
            return {
                "ok": True,
                "session": {
                    "active": self._session_active,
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
        for character in state.get("characters", []):
            agent_id = character.get("id")
            profile = self._NPC_PROFILES.get(agent_id)
            if profile:
                character["name"] = npc_display_name(profile)
                character["role"] = profile["role"]
                character["background"] = profile["backstory"]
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

    def events(self, limit: int = 50) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        return [
            envelope.payload.get("event", envelope.payload)
            for envelope in self.adapter.event_bus.history("game_event.handled")[-limit:]
        ]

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
        return self.submit_action(payload)

    def _submit_action_locked(self, payload: dict[str, Any]) -> dict[str, Any]:
        agent_id = _required_string(payload, "agent_id")
        action = _required_string(payload, "action")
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
                return self._player_display_style() or "石仁磊"
            except Exception:
                return "石仁磊"
        profile = self._NPC_PROFILES.get(agent_id)
        return npc_display_name(profile) if profile else agent_id

    def _round3_agents_in_team(self) -> set[str]:
        members: set[str] = set()
        for team in self._round3_teams:
            members.update(team["members"])
        return members

    def _round3_all_survivors_in_team(self) -> bool:
        return not self._round3_survivors_without_team()

    def _round3_survivors_without_team(self) -> list[str]:
        assigned = self._round3_agents_in_team()
        return [aid for aid in self._round3_alive_agents()
                if aid not in assigned and aid not in getattr(self, "_round3_skipped", set())]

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
        if len(self._round3_group_chat_messages) > 500:
            self._round3_group_chat_messages = self._round3_group_chat_messages[-500:]
        # 只统计大群里的"聊天"消息（不含 team_id 的 chat），系统消息和邀请卡不计
        if kind == "chat" and not (extra and extra.get("team_id")):
            self._round3_chat_msg_count += 1
        return entry

    def _round3_public_payload(self) -> dict[str, Any]:
        in_team = self._round3_agents_in_team()
        all_agents = [
            {"id": aid, "name": self._round3_agent_display_name(aid), "in_team": aid in in_team}
            for aid in self._round3_alive_agents()
        ]
        pending = []
        for invite_id, inv in self._round3_pending_invites.items():
            if inv.get("status") != "pending":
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
            })
        return {
            "ok": True,
            "day": int(self._flow["day"]),
            "messages": list(self._round3_group_chat_messages),
            "teams": [dict(t, members=list(t["members"])) for t in self._round3_teams],
            "pending_invites": pending,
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
            self._round3_ensure_day()
        # 每次前端轮询时，让 NPC 自发说话/发起邀请（带冷却）
        self._round3_auto_tick()
        with self._lock:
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
            if self._round3_force_finalized:
                pass
            elif self._round3_chat_msg_count >= self._ROUND3_MAX_CHAT_MSGS:
                # 触发强制收尾
                self._round3_force_finalized = True
            now = _time.time()
            do_bootstrap = not self._round3_bootstrap_done
            if not do_bootstrap:
                if now - self._round3_last_auto_ts < 5.0:
                    return
            self._round3_last_auto_ts = now
            self._round3_bootstrap_done = True
            force_finalize = self._round3_force_finalized
        if force_finalize:
            # 强制阶段：把落单塞进现有 2 人队 → 塞不进就跳过
            try:
                self._round3_force_settle_remaining()
            except Exception as exc:
                logging.getLogger("game.round3").warning("force settle failed: %s", exc)
            try:
                self._round3_process_npc_invite_responses()
            except Exception:
                pass
            return
        # 开局前两条破冰
        if do_bootstrap:
            self._round3_spontaneous_speak(count=2)
            self._round3_maybe_npc_initiate_invite(force=True)
            return
        # 后续 tick：70% 有个 NPC 自发说一句；40% 尝试发邀请；每次都处理未决邀请
        try:
            self._round3_process_npc_invite_responses()
        except Exception:
            pass
        if random.random() < 0.70:
            try:
                self._round3_spontaneous_speak(count=1)
            except Exception:
                pass
        if random.random() < 0.40:
            try:
                self._round3_maybe_npc_initiate_invite(force=True)
            except Exception:
                pass

    def _round3_spontaneous_speak(self, count: int = 1) -> None:
        """随机挑一个"未组队"的 NPC 自发在群里说一句关于组队的话。"""
        for _ in range(max(1, count)):
            with self._lock:
                in_team = self._round3_agents_in_team()
                free = [a for a in self.agent_ids if self.world_api.is_alive(a) and a not in in_team]
                if not free:
                    return
                speaker = random.choice(free)
                # 最近 6 条上下文，喂给 LLM 增加对话感
                recent = list(self._round3_group_chat_messages)[-6:]
            name = self._round3_agent_display_name(speaker)
            profile = self._NPC_PROFILES.get(speaker, {})
            history_txt = "\n".join(f"{m['sender_name']}: {m['content']}" for m in recent) or "（群聊刚开始）"
            system = (
                self._SURVIVAL_GOAL_PREFIX + "\n"
                f"你是《迷雾孤岛》里的 NPC {name}（{profile.get('age','?')}岁）。"
                f"性格：{profile.get('innate','')}；心态：{profile.get('currently','')}。"
                "现在你和其他幸存者围着篝火商量白天怎么 2-3 人组队去雾区搜集资源。"
                "请主动开口说一句中文（12-40 字），目的必须是上面【核心目的】里的一项："
                "提议对你有利的组队、拉拢你信得过的人、暗示某人不可靠好让别人排挤他、"
                "或先哭穷让别人少防备。别自我介绍，别说自己是 AI，别客套。"
            ) + self._INNER_PROMPT_SUFFIX
            user = f"最近群聊：\n{history_txt}\n\n请以 {name} 的身份主动说一句。"
            reply = ""
            try:
                reply = (self._chat_client.generate(system, user, json_mode=False, temperature=0.9) or "").strip()
            except Exception:
                reply = ""
            if not reply:
                fallbacks = [
                    "有没有人愿意跟我搭伙进雾区？只要两个人就够了。",
                    "我不想背叛谁，但也怕被人坑，怎么定规矩？",
                    "谁资源紧张？我们凑一组，别单干。",
                    f"({name}扫了一圈)你们别都盯着我，说话啊。",
                    "如果我们组队，我不藏私，说好平分。",
                ]
                reply = random.choice(fallbacks)
            inner_thought, spoken = self._split_inner_thought(reply)
            with self._lock:
                self._round3_append_message(sender_id=speaker, kind="chat", content=spoken,
                                            extra={"inner_thought": inner_thought} if inner_thought else None)

    def round3_send_message(self, content: str, team_id: str | None = None) -> dict[str, Any]:
        content = (content or "").strip()
        if not content:
            raise ValueError("message content must be non-empty")
        if len(content) > 500:
            raise ValueError("message too long")
        with self._lock:
            self._require_phase("Round 3 群聊", self._PHASES_BY_ROUND[3])
            self._round3_ensure_day()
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
            self._round3_generate_team_reply(team_id=team_id, trigger_content=content)
        else:
            # 大群聊
            self._round3_generate_npc_reply(trigger_sender="player", trigger_content=content)
            self._round3_process_npc_invite_responses()
            self._round3_maybe_npc_initiate_invite()
        with self._lock:
            return self._round3_public_payload()

    def _round3_generate_team_reply(self, team_id: str, trigger_content: str) -> None:
        with self._lock:
            team = next((t for t in self._round3_teams if t["team_id"] == team_id), None)
            if not team:
                return
            teammates = [m for m in team["members"] if m != "player"]
        for tid in teammates:
            profile = self._NPC_PROFILES.get(tid, {})
            name = self._round3_agent_display_name(tid)
            system = self._render_prompt(
                "round3_team_prompt_template",
                self._DEFAULT_ROUND3_TEAM_PROMPT_TEMPLATE,
                {"name": name, "team_id": team_id, "trigger_content": trigger_content,
                 "player_profile": self._player_display_style()},
            )
            system = self._SURVIVAL_GOAL_PREFIX + "\n" + system + (
                "\n【队内特别提示】队内小群聊里，你既要显得可信让队友愿意合作（合作各得 2 份），"
                "同时暗自评估：如果你背叛而对方合作，你独吞 3 份。用话术套出对方倾向，"
                "别把自己的真实打算说破。"
            ) + self._INNER_PROMPT_SUFFIX
            user = f"{self._round3_agent_display_name('player')}刚说：「{trigger_content}」\n请以 {name} 的身份，围绕合作/背叛信任回一句。"
            reply = ""
            try:
                reply = (self._chat_client.generate(system, user, json_mode=False, temperature=0.85) or "").strip()
            except Exception:
                reply = ""
            if not reply:
                options = [
                    f"我可以承诺合作，但你也得让我放心。",
                    f"说实话，我最怕的就是队友临阵背叛。",
                    f"我们要不要提前定个规矩，谁背叛就分文不得？",
                    f"({name}顿了一下)你先说，你会怎么选？",
                    f"我倾向合作，但看你怎么表现。",
                ]
                reply = random.choice(options)
            inner_thought, spoken = self._split_inner_thought(reply)
            with self._lock:
                self._round3_append_message(
                    sender_id=tid, kind="chat", content=spoken,
                    extra={"team_id": team_id, "inner_thought": inner_thought} if inner_thought else {"team_id": team_id},
                )

    def _round3_generate_npc_reply(self, trigger_sender: str, trigger_content: str) -> None:
        candidates = [aid for aid in self.agent_ids if self.world_api.is_alive(aid) and aid != trigger_sender]
        if not candidates:
            return
        responder = random.choice(candidates)
        name = self._round3_agent_display_name(responder)
        sender_name = self._round3_agent_display_name(trigger_sender)
        profile = self._NPC_PROFILES.get(responder, {})
        system = (
            self._SURVIVAL_GOAL_PREFIX + "\n"
            f"你是《迷雾孤岛》里的 NPC {name}，正在篝火群聊里"
            f"跟其他幸存者商量白天怎么 2-3 人组队去雾区搜集资源。"
            f"你刚听到 {sender_name} 说了一句话，请用一句中文短回应（10-40 字），"
            "回应必须服务【核心目的】：为自己争船票、争资源、争联盟、探对方底牌，"
            "或反手把 {sender_name} 塑造成不可靠的人。可以附和、反对、装糊涂、"
            "抛条件、下钩子。别客套，别自我介绍，别说自己是 AI。"
        ) + self._INNER_PROMPT_SUFFIX
        user = f"{sender_name} 说：「{trigger_content}」\n请以 {name} 的身份回一句。"
        reply = ""
        try:
            reply = (self._chat_client.generate(system, user, json_mode=False, temperature=0.9) or "").strip()
        except Exception:
            reply = ""
        if not reply:
            currently = profile.get("currently", "")
            options = [
                f"({name}沉吟片刻)嗯，我在想同一件事。",
                f"我倾向找两个我信得过的人一起走。",
                f"你这么说，我倒想问问谁愿意跟我一队。",
                f"{currently[:20]}……先别急着定。",
            ]
            reply = random.choice([o for o in options if o.strip()])
        inner_thought, spoken = self._split_inner_thought(reply)
        with self._lock:
            self._round3_append_message(sender_id=responder, kind="chat", content=spoken,
                                        extra={"inner_thought": inner_thought} if inner_thought else None)

    def round3_invite(self, invitees: list[str], size: int | None = None,
                       inviter: str = "player") -> dict[str, Any]:
        if not isinstance(invitees, list) or not invitees:
            raise ValueError("invitees must be a non-empty list")
        if not all(isinstance(x, str) for x in invitees):
            raise ValueError("invitees must be strings")
        unique_invitees = list(dict.fromkeys(invitees))
        if inviter in unique_invitees:
            raise ValueError("inviter cannot be in invitees list")
        team_size = len(unique_invitees) + 1
        if size is not None and int(size) != team_size:
            raise ValueError(f"size {size} does not match invitees+1 ({team_size})")
        if team_size not in (2, 3):
            raise ValueError("team size must be 2 or 3")
        with self._lock:
            self._require_phase("Round 3 群聊", self._PHASES_BY_ROUND[3])
            self._round3_ensure_day()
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
            }
            names = "、".join(self._round3_agent_display_name(x) for x in unique_invitees)
            content = f"{self._round3_agent_display_name(inviter)} 邀请 {names} 组队（{team_size}人）"
            self._round3_append_message(
                sender_id=inviter, kind="invite", content=content,
                extra={"invite_id": invite_id, "invitees": list(unique_invitees), "size": team_size},
            )
        # 让所有邀请对象里的 NPC 尝试自动答复
        self._round3_process_npc_invite_responses()
        with self._lock:
            return self._round3_public_payload()

    def round3_invite_respond(self, invite_id: str, agent_id: str, accept: bool) -> dict[str, Any]:
        with self._lock:
            self._require_phase("Round 3 群聊", self._PHASES_BY_ROUND[3])
            self._round3_ensure_day()
            inv = self._round3_pending_invites.get(invite_id)
            if inv is None or inv.get("status") != "pending":
                raise ValueError("invite not found or already resolved")
            if agent_id not in inv["invitees"]:
                raise ValueError("agent is not on invite list")
            if agent_id in inv["accepted"] or agent_id in inv["declined"]:
                raise ValueError("already responded")
            self._round3_apply_invite_response(invite_id, agent_id, accept)
        # 触发后续 NPC 自动答复（可能因为该邀请状态变化）
        self._round3_process_npc_invite_responses()
        with self._lock:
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
        inv["accepted"].add(agent_id)
        self._round3_append_message(
            sender_id=agent_id, kind="invite_accept",
            content=f"{name} 接受了组队邀请",
            extra={"invite_id": invite_id},
        )
        if inv["accepted"] >= set(inv["invitees"]):
            self._round3_finalize_team(invite_id)

    def _round3_finalize_team(self, invite_id: str) -> None:
        inv = self._round3_pending_invites.get(invite_id)
        if inv is None:
            return
        team_id = f"team_{uuid4().hex[:8]}"
        members = [inv["inviter"], *inv["invitees"]]
        # 调用 world_api.do_form_team。inviter 作为 actor，第一个 invitee 作为 target。
        try:
            self.world_api.do_form_team(
                inv["inviter"], inv["invitees"][0], team_id,
                team_size=len(members), members=list(inv["invitees"]),
            )
        except Exception as exc:
            logging.getLogger("game.round3").warning("do_form_team failed: %s", exc)
        import time as _time
        self._round3_teams.append({
            "team_id": team_id,
            "members": list(members),
            "formed_at": _time.time(),
        })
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
            new_invitees = [x for x in other["invitees"] if x not in members]
            if other["inviter"] in members or not new_invitees:
                other["status"] = "cancelled"
                self._round3_append_message(
                    sender_id="system", kind="system",
                    content=f"{self._round3_agent_display_name(other['inviter'])} 的邀请已自动作废（有人已入队）",
                    extra={"invite_id": other_id},
                )
                continue
            # 重构邀请：如果 size 已经无法满足，取消
            other["invitees"] = new_invitees
            other["size"] = len(new_invitees) + 1
            other["accepted"] = {x for x in other["accepted"] if x not in members}
            other["declined"] = {x for x in other["declined"] if x not in members}
            if other["size"] not in (2, 3):
                other["status"] = "cancelled"

    def _round3_process_npc_invite_responses(self) -> None:
        """For each pending invite, let unanswered NPCs decide once."""
        with self._lock:
            in_team = self._round3_agents_in_team()
            pending_ids = [iid for iid, inv in self._round3_pending_invites.items()
                           if inv.get("status") == "pending"]
            decisions: list[tuple[str, str, bool]] = []
            for iid in pending_ids:
                inv = self._round3_pending_invites[iid]
                for aid in list(inv["invitees"]):
                    if aid == "player":
                        continue
                    if aid in in_team:
                        continue
                    if aid in inv["accepted"] or aid in inv["declined"]:
                        continue
                    trust = 0.5
                    try:
                        rel = self.adapter.integrated.system.get_state(aid).relationships.get(inv["inviter"])
                        if rel is not None:
                            trust = float(rel.trust)
                    except Exception:
                        trust = 0.5
                    accept = (trust + random.uniform(-0.15, 0.15)) > 0.35
                    decisions.append((iid, aid, accept))
            for iid, aid, accept in decisions:
                inv = self._round3_pending_invites.get(iid)
                if inv is None or inv.get("status") != "pending":
                    continue
                self._round3_apply_invite_response(iid, aid, accept)

    def _round3_maybe_npc_initiate_invite(self, force: bool = False) -> None:
        if not force and random.random() >= 0.10:
            return
        with self._lock:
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
            others = [a for a in free_npcs if a != inviter]
            if player_free:
                others.append("player")
            ranked = self._round2_rank_partners(inviter, [o for o in others if o != "player"]) or []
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
        try:
            self.round3_invite(invitees, size=size, inviter=inviter)
        except Exception as exc:
            logging.getLogger("game.round3").debug("npc initiate invite failed: %s", exc)

    def _round3_force_settle_remaining(self) -> None:
        """强制收尾：把每个落单幸存者塞进现有 2 人队升级成 3 人队；
        塞不进（都已是 3 人队，或无 2 人队可用）就标为 skipped —— 本回合不参与搜集。
        同时取消所有尚未成交的 pending 邀请，防止 UI 上一直堆着卡片。"""
        with self._lock:
            leftover = self._round3_survivors_without_team()
            if not leftover:
                return
            # 优先把非玩家落单 NPC 塞进 2 人队
            npc_leftover = [a for a in leftover if a != "player"]
            player_leftover = "player" in leftover
            for aid in npc_leftover:
                slot_team = next((t for t in self._round3_teams if len(t["members"]) == 2), None)
                if slot_team is None:
                    self._round3_skipped.add(aid)
                    self._round3_append_message(
                        sender_id="system", kind="system",
                        content=f"{self._round3_agent_display_name(aid)} 未能加入任何队伍，本回合跳过搜集，无资源产出。",
                        extra={"skipped_agent": aid},
                    )
                    continue
                slot_team["members"].append(aid)
                # 同步 world_api（尽力而为）
                try:
                    self.world_api.do_form_team(
                        slot_team["members"][0], aid, slot_team["team_id"],
                        team_size=len(slot_team["members"]), members=list(slot_team["members"][1:]),
                    )
                except Exception:
                    pass
                self._round3_append_message(
                    sender_id="system", kind="system",
                    content=f"{self._round3_agent_display_name(aid)} 被系统安排加入 {slot_team['team_id']}（升级为 3 人队）。",
                    extra={"team_id": slot_team["team_id"], "auto_join": aid},
                )
            # 玩家落单：如果玩家自愿组队但没成，最后也塞进一个 2 人队
            if player_leftover:
                slot_team = next((t for t in self._round3_teams if len(t["members"]) == 2), None)
                if slot_team is not None:
                    slot_team["members"].append("player")
                    self._round3_append_message(
                        sender_id="system", kind="system",
                        content=f"你被系统安排加入 {slot_team['team_id']}（升级为 3 人队）。",
                        extra={"team_id": slot_team["team_id"], "auto_join": "player"},
                    )
                else:
                    self._round3_skipped.add("player")
                    self._round3_append_message(
                        sender_id="system", kind="system",
                        content="你未能加入任何队伍，本回合跳过搜集，无资源产出。",
                        extra={"skipped_agent": "player"},
                    )
            # 强制阶段：作废剩余 pending 邀请
            for iid, inv in list(self._round3_pending_invites.items()):
                if inv.get("status") == "pending":
                    inv["status"] = "cancelled"

    def start_gather(self, target_id: str, player_choice: str) -> list[dict[str, Any]]:
        """Run one complete two-person gather in the fog zone.

        The player chooses only their own stance.  The teammate's stance is
        chosen from that NPC's public social state, then the authoritative
        Role1 gather settlement distributes the result.
        """
        if player_choice not in {"cooperate", "betray"}:
            raise ValueError("Gather choice must be cooperate or betray")
        with self._lock:
            self._require_phase("组队搜集", self._PHASES_BY_ROUND[3])
            self._round3_ensure_day()
            if getattr(self, "_round3_gather_completed", False):
                raise ValueError("本回合已经完成过搜集，合作和背叛合计只能选择一次")
            if target_id not in self.agent_ids:
                raise ValueError("Choose an AI-controlled NPC as the gather teammate")
            if not self.world_api.is_alive("player") or not self.world_api.is_alive(target_id):
                raise ValueError("Both gather participants must be alive")
            # 位置校验已移除（GAME_INTRO 更新：白天迷雾无毒，随时可组队搜集）
            # 强制全员组队：所有存活者必须先加入队伍（跳过者除外）
            unassigned = self._round3_survivors_without_team()
            if unassigned:
                names_ = "、".join(self._round3_agent_display_name(a) for a in unassigned)
                raise ValueError(f"还有未组队的幸存者：{names_}，全员组队后才能开始搜集")
            if "player" in self._round3_skipped:
                raise ValueError("你被跳过本回合搜集，无法开始搜集")
            if target_id in self._round3_skipped:
                raise ValueError("该 NPC 本回合被跳过搜集，无法作为你的队友")
            interaction_id = f"gather_{uuid4().hex[:10]}"
            team_step = PlanStep(
                action="form_team", target_id=target_id, purpose="gather resources",
                parameters={"team_id": interaction_id, "members": [target_id], "team_size": 2, "objective": "gather"},
            )
            formation = self.adapter.execute_step("player", team_step)
            if not formation.success:
                raise ValueError(formation.reason)
            self._record_action_event(formation, "player")

            player_action = "choose_cooperate" if player_choice == "cooperate" else "choose_betray"
            player_result = self.adapter.execute_step("player", PlanStep(
                action=player_action, target_id=target_id, purpose="player gather choice",
                parameters={"interaction_id": interaction_id, "team": ["player", target_id], "team_size": 2},
            ))
            self._record_action_event(player_result, "player")

            npc_choice = self._npc_gather_choice(target_id)
            npc_action = "choose_cooperate" if npc_choice == "cooperate" else "choose_betray"
            npc_result = self.adapter.execute_step(target_id, PlanStep(
                action=npc_action, target_id="player", purpose="NPC gather choice",
                parameters={"interaction_id": interaction_id, "team": ["player", target_id], "team_size": 2},
            ))
            self._record_action_event(npc_result, target_id)

            # 结算前后玩家/队友库存快照，用于告诉前端资源变化
            inv_before_player = dict(self.world_api.get_private_inventory("player") or {})
            inv_before_npc = dict(self.world_api.get_private_inventory(target_id) or {})
            settled = self.adapter.settle_gather(interaction_id, 2)
            inv_after_player = dict(self.world_api.get_private_inventory("player") or {})
            inv_after_npc = dict(self.world_api.get_private_inventory(target_id) or {})
            def _delta(a, b):
                return {"food": int(b.get("food", 0)) - int(a.get("food", 0)),
                        "water": int(b.get("water", 0)) - int(a.get("water", 0))}
            summary = {
                "player_choice": player_choice,
                "npc_choice": npc_choice,
                "player": {
                    "id": "player",
                    "name": self._round3_agent_display_name("player"),
                    "before": {"food": int(inv_before_player.get("food", 0)), "water": int(inv_before_player.get("water", 0))},
                    "after": {"food": int(inv_after_player.get("food", 0)), "water": int(inv_after_player.get("water", 0))},
                    "delta": _delta(inv_before_player, inv_after_player),
                },
                "teammate": {
                    "id": target_id,
                    "name": self._round3_agent_display_name(target_id),
                    "before": {"food": int(inv_before_npc.get("food", 0)), "water": int(inv_before_npc.get("water", 0))},
                    "after": {"food": int(inv_after_npc.get("food", 0)), "water": int(inv_after_npc.get("water", 0))},
                    "delta": _delta(inv_before_npc, inv_after_npc),
                },
            }
            try:
                self._record_gather_history(summary)
            except Exception:
                pass
            self._round3_gather_completed = True
            self._round3_gather_summary = json.loads(json.dumps(summary))
            return {
                "steps": [item.to_dict() for item in [formation, player_result, npc_result, *settled]],
                "summary": summary,
            }

    # ─────── Round 4 记录：把 Round 3 的合作/背叛结果留下，供 Round 4 群聊爆料 ───────
    def _record_gather_history(self, summary: dict) -> None:
        with self._lock:
            if not hasattr(self, "_gather_history") or self._gather_history is None:
                self._gather_history = []
            self._gather_history.append(summary)
            if len(self._gather_history) > 40:
                self._gather_history = self._gather_history[-40:]

    def round4_npc_speak(self, recent_messages: list[dict] | None = None) -> dict:
        """让一个存活 NPC 在 Round 4 篝火群聊里自发说一句（有目的，有爆料）。
        recent_messages: 前端传入的最近 6 条群聊上下文（{speaker, content}）。
        返回 {ok, speaker_id, speaker_name, content}."""
        alive = [aid for aid in self.agent_ids if self.world_api.is_alive(aid)]
        if not alive:
            return {"ok": False, "error": "no NPC alive"}
        speaker = random.choice(alive)
        name = self._round3_agent_display_name(speaker)
        profile = self._NPC_PROFILES.get(speaker, {})
        recent = recent_messages or []
        history_txt = "\n".join(f"{m.get('speaker','?')}: {m.get('content','')}" for m in recent[-6:]) or "（篝火刚点起，还没人开口）"
        # 从 gather history 拼 speaker 的观察（他自己参与的合作/背叛结果）
        gather_lines = []
        for g in list(getattr(self, "_gather_history", []) or [])[-6:]:
            p = g.get("player", {}); t = g.get("teammate", {})
            if speaker == p.get("id") or speaker == t.get("id"):
                other = t if speaker == p.get("id") else p
                mine = p if speaker == p.get("id") else t
                my_choice = g.get("player_choice") if speaker == p.get("id") else g.get("npc_choice")
                other_choice = g.get("npc_choice") if speaker == p.get("id") else g.get("player_choice")
                gather_lines.append(
                    f"- 你和 {other.get('name')} 组队时，你选了「{my_choice}」，对方选了「{other_choice}」，"
                    f"你食物变化 {mine.get('delta',{}).get('food',0):+d}、水变化 {mine.get('delta',{}).get('water',0):+d}。"
                )
            else:
                # 旁观八卦（不确定信息，可以谎报）
                gather_lines.append(
                    f"- 你听说 {p.get('name')} 和 {t.get('name')} 组过队，但你不知道他们各自选了合作还是背叛。"
                )
        gather_context = "\n".join(gather_lines) or "（今天你没参与过组队搜集）"

        alive_names = "、".join(self._round3_agent_display_name(a) for a in ["player"] + alive if a != speaker)
        system = self._SURVIVAL_GOAL_PREFIX + "\n" + (
            f"你是《迷雾孤岛》里的 NPC {name}（{profile.get('age','?')}岁·{profile.get('role','')}）。"
            f"性格：{profile.get('innate','')}。心态：{profile.get('currently','')}。\n"
            "现在是第 X 天晚上，全体幸存者围在篝火，马上要投票流放一个人。"
            "还活着的其他人：" + alive_names + "。\n"
            "【你的一手信息（真实）】\n" + gather_context + "\n"
            "【你可以做的事】揭发某人白天背叛了你（如果真的发生，用真数据显得可信）；"
            "反过来诬告一个你想投票淘汰掉的人；替某个盟友辩护；哭穷让别人同情；"
            "刺激两个人互咬转移火力。目标是把票引向对你威胁最大的人，同时避免自己成为被投的人。\n"
            "输出：一句中文（15-50 字），自然口语化，别自我介绍，别说自己是 AI，"
            "别用 markdown/JSON。"
        ) + self._INNER_PROMPT_SUFFIX
        user = f"最近群聊（最新在下面）：\n{history_txt}\n\n请以 {name} 的身份说一句，目的明确。"
        reply = ""
        try:
            reply = (self._chat_client.generate(system, user, json_mode=False, temperature=0.95) or "").strip()
        except Exception:
            reply = ""
        if not reply:
            fallbacks = [
                f"我告诉你们，白天有人明摆着背叛队友，我不点名，你们心里有数。",
                f"别投我，我今天资源都被人坑光了，再走我就真没意义了。",
                f"要投就投那个装老实的，我看他眼神就不对。",
                f"({name}摊手)大家心里都有本账，别当自己是圣人。",
                f"我提议，先问问谁今天进过雾区，他们最清楚谁靠谱。",
            ]
            reply = random.choice(fallbacks)
        inner_thought, spoken = self._split_inner_thought(reply)
        return {"ok": True, "speaker_id": speaker, "speaker_name": name, "content": spoken, "inner_thought": inner_thought}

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

    def _npc_gather_choice(self, agent_id: str) -> str:
        state = self.adapter.integrated.system.get_state(agent_id)
        relationship = state.relationships.get("player")
        trust = relationship.trust if relationship else 0.5
        suspicion = relationship.suspicion if relationship else 0.0
        fear = state.emotions.get("fear", 0.0)
        return "betray" if suspicion + fear > trust + 0.25 else "cooperate"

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
            return out

    # 默认 prompt 模板（供前端展示"重置"用）；实际调用位置若 override 非空则使用之
    _DEFAULT_CHAT_PROMPT_TEMPLATE = """【世界观】迷雾孤岛：一片被有毒浓雾笼罩的荒岛，走出居住区就会中毒。岛上有4个地点：residential(居住区，安全)、square(广场，公共集会)、fog(毒雾区，搜集资源但可能中毒)、campfire(篝火，夜晚投票淘汰1人)。救援船只在第5天清晨到达，船上只有2个名额。资源(食物/水)每天消耗，不够就会饿死。你必须活下来，并且争取上船。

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
    def get_llm_log(self, limit: int = 50) -> dict:
        with self._lock:
            log = list(self._llm_log)
        return {"ok": True, "entries": log[-limit:]}

    def clear_llm_log(self) -> dict:
        with self._lock:
            self._llm_log.clear()
        return {"ok": True}

    # ─────── .env 读写 ───────
    def get_env_config(self) -> dict:
        env_path = ROOT / ".env"
        cfg = {
            "LLM_MODEL_CONFIG": "config/model.json",
            "LLM_MODEL_PATH": "models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "LLM_MODEL_SEARCH_DIRS": "models",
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
        return {"ok": True, "config": cfg, "has_key": False, "model_status": llm_status}

    def save_env_config(self, cfg: dict) -> dict:
        env_path = ROOT / ".env"
        allowed = [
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
            "OPENAI_API_BASE",
            "OPENAI_API_KEY",
            "OPENAI_CHAT_MODEL",
            "OPENAI_TIMEOUT_SECONDS",
            "OPENAI_MAX_RETRIES",
            "OPENAI_RETRY_BACKOFF_SECONDS",
            "OPENAI_JSON_MODE",
            "LLM_PROVIDER",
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
                    if key not in allowed and key not in legacy_llm_keys:
                        preserved[key] = v.strip()
        except Exception:
            pass
        merged = dict(preserved)
        for k in allowed:
            if k in cfg and isinstance(cfg[k], str):
                v = cfg[k].strip()
                merged[k] = v
        lines = [f"{k}={v}" for k, v in merged.items() if v]
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        # 立即刷新环境变量并重建 client
        for k in legacy_llm_keys:
            os.environ.pop(k, None)
        for k in allowed:
            if k in merged:
                os.environ[k] = merged[k]
        try:
            new_client = LLMManager()
            self._chat_client = _LLMLogWrapper(new_client, self)
        except Exception as exc:
            return {"ok": False, "error": f"新配置初始化 LLM 客户端失败：{exc}"}
        return {"ok": True}

    def chat_talk(
        self,
        npc_id: str,
        message: str,
        game_instance_id: str | None = None,
    ) -> dict[str, Any]:
        """Player talks to NPC; NPC responds via LLM with persona awareness."""
        return self._chat_talk_locked(npc_id, message, game_instance_id)

    def _validate_game_instance(self, game_instance_id: str | None) -> None:
        if game_instance_id is not None and game_instance_id != self._game_instance_id:
            raise StaleGameSessionError("The chat request belongs to an older game instance")

    def _chat_talk_locked(
        self,
        npc_id: str,
        message: str,
        game_instance_id: str | None,
    ) -> dict[str, Any]:
        """Validate first, then revalidate before writing a generated reply."""
        with self._lock:
            self._validate_game_instance(game_instance_id)
            self._require_round1_chat_phase()
            self._validate_player_chat_target("player", npc_id)
        profile = self._NPC_PROFILES[npc_id]
        name = npc_display_name(profile)
        location_id = (self.world_api.get_position(npc_id) or {}).get("location_id", "residential")
        day = self.world_api.day
        alive = len(self.world_api.alive_agents)
        inv = self.world_api.get_private_inventory(npc_id)
        ctx = {
            "name": name, "age": profile.get("age", "?"),
            "innate": profile.get("innate", ""), "learned": profile.get("learned", ""),
            "currently": profile.get("currently", ""), "lifestyle": profile.get("lifestyle", ""),
            "backstory": profile.get("backstory", ""),
            "day": day, "location_id": location_id, "alive": alive,
            "food": inv.get("food", 0), "water": inv.get("water", 0),
            "player_profile": self._player_display_style(),
            "memory_block": self._memory_prompt_block([npc_id]),
        }
        system = self._render_prompt("chat_prompt_template", self._DEFAULT_CHAT_PROMPT_TEMPLATE, ctx)
        # 把玩家 profile 也补充进去（默认模板里没写占位符，直接追加一行更保险）
        if "{player_profile}" not in (self._dev_overrides.get("chat_prompt_template") or ""):
            system = system + "\n\n【玩家信息】" + self._player_display_style()
        if "{memory_block}" not in (self._dev_overrides.get("chat_prompt_template") or ""):
            system = system + (
                "\n\n【你的近期记忆】\n"
                + str(ctx["memory_block"])
                + "\n请先参考这些记忆再回答。若玩家提到过去的对话、承诺、态度或资源线索，要自然承认并延续；不要表现得像第一次见面。"
            )
        system = self._SURVIVAL_GOAL_PREFIX + "\n" + system + self._INNER_PROMPT_SUFFIX
        user = f"玩家(另一名幸存者)走到你面前说：「{message}」\n请以{name}的身份回复。"
        try:
            reply = self._chat_client.generate(system, user, json_mode=False, temperature=0.85)
            reply = (reply or "").strip()
            if not reply:
                raise ValueError("empty reply")
        except Exception as exc:
            import logging as _lg
            _lg.getLogger("game.chat").warning("chat_talk LLM failed npc=%s err=%s", npc_id, exc)
            reply = self._fallback_chat_reply(npc_id)
        inner_thought, spoken = self._split_inner_thought(reply)
        # 只有 spoken 会被其他 NPC / 历史消费；inner_thought 单独回给玩家
        with self._lock:
            # Reset/load may have completed while the model call was in flight.
            self._validate_game_instance(game_instance_id)
            self._require_round1_chat_phase()
            self._validate_player_chat_target("player", npc_id)
        # The generated reply is the only NPC utterance for this interaction.
        # Event, memory, history, snapshot, and HTTP response all reuse it.
            talked = set(self._game_progress["talked_npc_ids"])
            self._record_player_npc_chat_event(
                npc_id=npc_id,
                player_id="player",
                location_id=location_id,
                player_message=message,
                reply=spoken,
            )
            self._append_chat_log(
                kind="player_npc",
                npc_id=npc_id,
                npc_name=name,
                location_id=location_id,
                payload={"player_message": message, "npc_reply": spoken, "inner_thought": inner_thought},
            )
            talked.add(npc_id)
            self._game_progress["talked_npc_ids"] = sorted(talked)
            self._game_progress["round_completed"][0] = (
                len(talked) >= self.ROUND1_REQUIRED_TALKS
            )
            progress = json.loads(json.dumps(self._game_progress))
        result = {
            "ok": True, "npc_id": npc_id, "npc_name": name,
            "message": message, "reply": spoken, "inner_thought": inner_thought,
            "progress": progress,
        }
        return result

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
            f"两人在{loc}相遇。话题围绕：物资分配、投票拉票、结盟猜忌、上船资格。\n"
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
        system = self._SURVIVAL_GOAL_PREFIX + "\n" + system + (
            "\n【生成额外要求】两人对话不能是客套或流水账，必须体现算计："
            "至少 1 次试探对方库存或盟友；至少 1 次隐性承诺+隐性防备；"
            "允许撒谎、拉拢、暗示排挤第三人。语气自然，别把'我在算计你'说破。"
        )
        user = f"生成{name_a}和{name_b}的{turns}轮对话。"
        try:
            raw = self._chat_client.generate(system, user, json_mode=True, temperature=0.85)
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
            for index, message in enumerate(parsed):
                message["speaker"] = name_a if index % 2 == 0 else name_b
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
        with self._lock:
            self._require_phase("NPC conversations", self.PHASE_ROUND2_ENTRY)
            self._ensure_round2_state_for_current_day()
            if self._round2_complete:
                return self._round2_conversation_payload(include_messages=False)
            if len(self._round2_conversation_groups) >= self.ROUND2_MAX_GROUPS:
                self._round2_complete = True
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

        if len(available) < 2:
            with self._lock:
                self._round2_complete = True
                return self._round2_conversation_payload(include_messages=False)

        with self._lock:
            candidate = self._round2_next_candidate_group(available)
            if candidate is None:
                self._round2_complete = True
                payload = self._round2_conversation_payload(include_messages=False)
                self._autosave_snapshot_quietly()
                return payload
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
                # Round 2 只聊天，不组队：intent/accepted 恒为假；不累加到 _round2_teams
                self._round2_conversation_groups.append(result)
                self._round2_attempts += 1
                if not self._round2_actor_queue:
                    self._round2_complete = True
                payload = self._round2_conversation_payload(include_messages=False)
                self._autosave_snapshot_quietly()
                return payload

        with self._lock:
            self._round2_complete = True
            payload = self._round2_conversation_payload(include_messages=False)
            self._autosave_snapshot_quietly()
            return payload

    def _round2_next_candidate_group(self, available: list[str]) -> dict[str, Any] | None:
        while self._round2_actor_queue:
            actor_id = self._round2_actor_queue.pop(0)
            if actor_id not in available or not self.world_api.is_alive(actor_id):
                continue
            candidate = self._round2_choose_actor_candidate(
                actor_id,
                available,
                negotiation_round=1,
            )
            if candidate is not None:
                return candidate

        # Round 2 only runs one initiator pass: each living NPC gets one chance
        # to pick one or two partners through LLM relationship reasoning.
        return None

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
            raw = self._chat_client.generate(system, user, json_mode=True, temperature=0.85)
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
            return None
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
        size = 3 if len(partners) >= 2 and random.random() < 0.35 else 2
        return {
            "participants": [actor_id, *partners[: size - 1]],
            "forced": False,
            "source": "fallback_actor_choice",
            "initiator_id": actor_id,
            "negotiation_round": negotiation_round,
        }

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
        return {
            npc_id: self._recent_memory_summaries(npc_id, limit=6)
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

    def _memory_prompt_block(self, npc_ids: list[str]) -> str:
        lines: list[str] = []
        for npc_id in npc_ids:
            profile = self._NPC_PROFILES.get(npc_id)
            name = npc_display_name(profile) if profile else npc_id
            memories = self._recent_memory_summaries(npc_id, limit=6)
            if memories:
                lines.append(f"{name} 的近期记忆：")
                lines.extend(f"- {item}" for item in memories)
            else:
                lines.append(f"{name} 的近期记忆：暂无。")
        return "\n".join(lines)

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
            # 偷听次数已改为不限（GAME_INTRO 更新后）
            if group_id not in self._round2_overheard_group_ids:
                self._round2_overheard_group_ids.append(group_id)
                self._mark_round2_group_overheard(group_id)
            self._round2_overheard_group_id = group_id
            return self._round2_conversation_payload(include_messages=True)

    def _ensure_round2_state_for_current_day(self) -> None:
        current_day = int(self._flow["day"])
        if self._round2_day is None:
            self._round2_day = current_day
        stale_groups = any(group.get("day") != current_day for group in self._round2_conversation_groups)
        if self._round2_day != current_day or stale_groups:
            self._reset_round2_state(current_day)
            return
        if self._round2_conversation_started and not self._round2_complete:
            available = [
                npc_id for npc_id in (self._round2_available_npcs or sorted(self.agent_ids))
                if self.world_api.is_alive(npc_id)
            ]
            self._round2_available_npcs = available
            initiated = {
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

    def _mark_round2_group_overheard(self, group_id: str) -> None:
        for entry in self._chat_log:
            if entry.get("kind") == "npc_npc" and entry.get("round2_group_id") == group_id:
                entry["overheard"] = True
                entry["visibility"] = "overheard"
                break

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
                "participants": list(group["participants"]),
                "participant_names": dict(group["participant_names"]),
                "accepted": bool(group["accepted"]),
                "forced": bool(group["forced"]),
                "team_members": list(group.get("team_members", [])),
                "overheard": is_overheard,
                "hidden": not is_overheard,
            }
            if include_messages and is_overheard:
                public["messages"] = list(group["messages"])
                public["team_intent"] = dict(group.get("team_intent", {}))
            groups.append(public)
        return {
            "ok": True,
            "day": int(self._flow["day"]),
            "started": bool(self._round2_conversation_started),
            "complete": bool(self._round2_complete),
            "groups": groups,
            "overheard_group_id": self._round2_overheard_group_id,
            "overheard_group_ids": list(self._round2_overheard_group_ids),
            "max_overhears": self.ROUND2_MAX_OVERHEARS,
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
    ) -> dict[str, Any]:
        names = {
            npc_id: npc_display_name(self._NPC_PROFILES[npc_id])
            for npc_id in participants
        }
        location_id = (self.world_api.get_position(participants[0]) or {}).get("location_id", "square")
        prompt_names = "、".join(names.values())
        memory_block = self._memory_prompt_block(participants)
        # 用中文明确规格 + few-shot 示例，显著提升 JSON 结构一致性
        system = (
            "你是《迷雾孤岛》的对话导演。为一组幸存者生成一段"
            "第二回合的私下意向打探对话——他们只是在互相试探"
            "「明天你想跟谁一起走？想去哪块雾区？」等，不做任何具体组队承诺。\n"
            "严格返回 JSON 对象（不要额外说明、不要 markdown），必须包含两个键：\n"
            "1. dialogue: 数组，每项形如 {\"speaker\": \"显示名\", \"content\": \"这句话\"}，"
            "至少 3 条、最多 6 条，speaker 必须来自给定名单。\n"
            "2. team_intent: 对象，键是显示名，值一律为 false（本回合任何人都不会当场承诺组队）。\n"
            "示例（三人交换意向）：\n"
            "{\"dialogue\":["
            "{\"speaker\":\"甲\",\"content\":\"你明天打算跟谁走？我还没定。\"},"
            "{\"speaker\":\"乙\",\"content\":\"我想先看看谁靠谱，雾北那块听说资源多。\"},"
            "{\"speaker\":\"丙\",\"content\":\"我更担心背后有人捅刀，先聊聊看。\"}"
            "],\"team_intent\":{\"甲\":false,\"乙\":false,\"丙\":false}}"
        )
        system = system + (
            "\n\n【参与者近期记忆】\n"
            + memory_block
            + "\n生成对话前先参考这些记忆。每个 NPC 只能依据自己的记忆和当前听到的话发言；"
            "如果记忆里有过去的承诺、冲突、被背叛、资源线索或组队倾向，要自然影响语气和选择。"
        )
        forced_note = "剧情所需，让他们都开口说点意向，不要拒绝对话本身。" if forced else "话题围绕互相打探、交换情报，不要做出具体组队承诺。"
        user = (
            f"参与者显示名：{prompt_names}。"
            f"当前地点：{location_id}。{forced_note} "
            "口吻用中文口语，句子简短。严格按上面示例的 JSON 结构返回。"
        )
        messages: list[dict[str, str]] = []
        intent: dict[str, bool] = {}
        last_err: Exception | None = None
        # 最多尝试两次（本地已带 http 层重试），第二次降温
        for _try in range(2):
            try:
                raw = self._chat_client.generate(
                    system,
                    user,
                    json_mode=True,
                    temperature=0.7 if _try == 0 else 0.4,
                )
                data = self._parse_llm_json_object(raw)
                messages = self._parse_round2_messages(data, names)
                intent = self._parse_round2_intent(data, names)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                continue
        if last_err is not None:
            logging.getLogger("game.chat").warning(
                "round2 dialogue LLM failed participants=%s err=%s (using fallback)",
                participants,
                last_err,
            )
            messages, intent = self._fallback_round2_group_dialogue(
                participants,
                names,
                forced=forced,
                attempt_index=attempt_index,
            )
        if forced:
            intent = {name: False for name in names.values()}
        else:
            intent = {name: False for name in names.values()}
        # Round 2 = 只聊天/打探意向，不做任何组队承诺
        accepted = False
        team_members: list[str] = []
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
        intent: dict[str, bool],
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
            # keep the log bounded so a long game doesn't blow up memory
            if len(self._chat_log) > 500:
                self._chat_log = self._chat_log[-500:]

    def chat_history(
        self,
        *,
        kind: str | None = None,
        npc_id: str | None = None,
        day: int | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return chat history filtered by kind / npc / day, newest last."""
        limit = max(1, min(int(limit), 500))
        with self._lock:
            items = list(self._chat_log)
        if kind:
            items = [e for e in items if e.get("kind") == kind]
        items = [
            e for e in items
            if e.get("kind") != "npc_npc"
            or bool(e.get("overheard"))
        ]
        if day is not None:
            items = [e for e in items if e.get("day") == int(day)]
        if npc_id:
            def _matches(entry: dict[str, Any]) -> bool:
                if entry.get("kind") == "player_npc":
                    return entry.get("npc_id") == npc_id
                participants = entry.get("participants")
                if isinstance(participants, list):
                    return npc_id in participants
                return entry.get("npc_a") == npc_id or entry.get("npc_b") == npc_id
            items = [e for e in items if _matches(e)]
        return items[-limit:]

    def _fallback_chat_reply(self, npc_id: str) -> str:
        """Return a character-appropriate response when LLM is unavailable."""
        profile = self._NPC_PROFILES.get(npc_id)
        if profile is None:
            raise ValueError(f"Unknown authoritative NPC: {npc_id}")
        return f"{npc_display_name(profile)}谨慎地看了你一眼：\"现在必须先考虑怎么活下去。你想谈什么？\""

    def _record_player_npc_chat_event(
        self,
        *,
        npc_id: str,
        player_id: str,
        location_id: str,
        player_message: str,
        reply: str,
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
                # Role3 stores this deterministic description as the memory summary.
                "description": reply,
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

    def settle_daily(self) -> dict[str, Any]:
        with self._lock:
            if self._flow["phase"] != self._PHASES_BY_ROUND[4]:
                raise WrongRoundError("只有第四回合才能执行每日结算")
            day = int(self.world_api.day)
            if day in self._daily_settled_days:
                raise ValueError(f"Daily settlement already completed for day {day}")
            result = self.world_api.settle_daily_survival()
            self._flow = {
                "day": int(self.world_api.day),
                "round": 1,
                "phase": self.PHASE_ROUND1_CHAT,
            }
            self._game_progress["current_round"] = 1
            self._game_progress["round_completed"] = [False, False, False, False]
            self._game_progress["talked_npc_ids"] = []
            self._reset_round2_state(int(self.world_api.day))
            self._reset_round3_state(int(self.world_api.day))
            self._daily_settled_days.add(day)
            self._route_new_world_events()
            return result

    def settle_exile(self) -> list[str]:
        with self._lock:
            self._require_phase("流放结算", self._PHASES_BY_ROUND[4])
            day = int(self.world_api.day)
            if day in self._exile_settled_days:
                raise ValueError(f"Exile settlement already completed for day {day}")
            exiled = self.world_api.settle_exile_votes()
            self._exile_settled_days.add(day)
            self._route_new_world_events()
            return exiled

    # ---- 第 5 天上船投票 ----
    def vote_escape(self, voter_id: str, target_id: str, reason: str = "") -> dict[str, Any]:
        with self._lock:
            self._require_phase("上船投票", self._PHASES_BY_ROUND[4])
            r = self.world_api.vote_escape(voter_id, target_id, reason=reason)
            self._route_new_world_events()
            return r.to_dict()

    def settle_escape(self) -> dict[str, Any]:
        with self._lock:
            self._require_phase("上船结算", self._PHASES_BY_ROUND[4])
            if getattr(self, "_escape_settled", False):
                raise ValueError("Escape settlement already completed")
            result = self.world_api.settle_escape()
            self._escape_settled = True
            self._route_new_world_events()
            return result

    def settle_gather(self, interaction_id: str, team_size: int = 2) -> list[dict[str, Any]]:
        """Guard direct gather settlement until the round-3 rules own it."""
        with self._lock:
            self._require_phase("搜集结算", self._PHASES_BY_ROUND[3])
            return [result.to_dict() for result in self.adapter.settle_gather(interaction_id, team_size)]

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
            return str(self.snapshot_path)

    def _autosave_snapshot_quietly(self) -> None:
        try:
            self.save_snapshot()
        except Exception:
            logging.getLogger("game.snapshot").exception("autosave snapshot failed")

    def load_snapshot(self) -> str:
        with self._lock:
            candidates = [self.snapshot_path, self.snapshot_path.with_name(self.snapshot_path.name + ".bak")]
            errors: list[str] = []
            for candidate in candidates:
                if not candidate.exists():
                    continue
                try:
                    snapshot = json.loads(candidate.read_text(encoding="utf-8"))
                    self.import_snapshot(snapshot)
                    self._game_instance_id = uuid4().hex
                    self._session_active = True
                    return str(candidate)
                except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                    errors.append(f"{candidate}: {exc}")
            if not errors:
                raise ValueError(f"Snapshot does not exist: {self.snapshot_path}")
            raise ValueError("Unable to restore local snapshot: " + " | ".join(errors))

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
                "negotiation_round": int(self._round2_negotiation_round),
                "forced_queue": list(self._round2_forced_queue),
                "attempts": int(self._round2_attempts),
                "complete": bool(self._round2_complete),
            },
            "round3_gather": {
                "day": self._round3_day,
                "completed": bool(getattr(self, "_round3_gather_completed", False)),
                "summary": json.loads(json.dumps(getattr(self, "_round3_gather_summary", None))),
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
                enforce_round1=True,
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
        if normalized_flow["round"] >= 2 and not normalized_progress["round_completed"][0]:
            raise RoundNotCompletedError("完成至少一次 NPC 对话后才能进入下一回合")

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
        if normalized_flow["round"] == 3:
            self._round3_day = normalized_flow["day"]
        round3_gather = snapshot.get("round3_gather", {})
        if isinstance(round3_gather, dict):
            gather_day = round3_gather.get("day", normalized_flow["day"])
            if gather_day == normalized_flow["day"]:
                self._round3_gather_completed = bool(round3_gather.get("completed", False))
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
                )
                # 兼容前端：results 是老字段（步骤列表），另附 summary
                self._send_json({"results": _r["steps"], "summary": _r["summary"]})
            elif self.path == "/companion/invite":
                self._send_json({"results": self.service.invite_companion_move(
                    _required_string(payload, "target_id"),
                    _required_string(payload, "destination"),
                )})
            elif self.path == "/settle/daily":
                self._send_json({"result": self.service.settle_daily()})
            elif self.path == "/settle/exile":
                self._send_json({"exiled": self.service.settle_exile()})
            elif self.path == "/vote/escape":
                self._send_json(self.service.vote_escape(
                    _required_string(payload, "voter_id"),
                    _required_string(payload, "target_id"),
                    reason=payload.get("reason", ""),
                ))
            elif self.path == "/settle/escape":
                self._send_json(self.service.settle_escape())
            elif self.path == "/snapshot/save":
                self._send_json({"path": self.service.save_snapshot()})
            elif self.path == "/snapshot/load":
                self._send_json({"path": self.service.load_snapshot()})
            elif self.path == "/game/reset":
                skip_tutorial = payload.get("skip_tutorial", False)
                if not isinstance(skip_tutorial, bool):
                    raise ValueError("skip_tutorial must be a boolean")
                self._send_json({"ok": True, "state": self.service.reset_game(skip_tutorial)})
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
                gid = payload.get("game_instance_id")
                self._send_json(self.service.force_start_gather(gid if isinstance(gid, str) else None))
            elif self.path == "/chat/talk":
                self._send_json(self.service.chat_talk(
                    _required_string(payload, "npc_id"),
                    _required_string(payload, "message"),
                    _required_string(payload, "game_instance_id"),
                ))
            elif self.path == "/chat/npc-dialogue":
                self._send_json(self.service.npc_dialogue(
                    _required_string(payload, "npc_a"),
                    _required_string(payload, "npc_b"),
                    int(payload.get("turns", 4)),
                ))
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
                ))
            elif self.path == "/round3/invite":
                invitees = payload.get("invitees")
                size = payload.get("size")
                if size is not None:
                    size = int(size)
                self._send_json(self.service.round3_invite(invitees, size=size))
            elif self.path == "/round3/invite/respond":
                self._send_json(self.service.round3_invite_respond(
                    _required_string(payload, "invite_id"),
                    _required_string(payload, "agent_id"),
                    bool(payload.get("accept", False)),
                ))
            elif self.path == "/dev/config":
                self._send_json(self.service.save_dev_config(payload if isinstance(payload, dict) else {}))
            elif self.path == "/dev/llm_log/clear":
                self._send_json(self.service.clear_llm_log())
            elif self.path == "/round4/npc_speak":
                _recent = payload.get("recent") if isinstance(payload, dict) else None
                self._send_json(self.service.round4_npc_speak(_recent if isinstance(_recent, list) else []))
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
