"""
迷雾孤岛 角色1 统一调用入口 (v3.0)
Unified World API — the ONLY interface Role 4 should call.

Wraps: WorldState（唯一数据源）
Provides: 权威动作结算方法 + 标准事件。

签药: All world mutations MUST go through this API.
Role 4 must NOT maintain its own inventory or survival settlement.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from .game_config import (
    BASE_FOOD_PER_DAY, BASE_WATER_PER_DAY,
    SHIFT_FOOD_PENALTY, SHIFT_WATER_PENALTY,
    SHIFT_COUNT, MIN_SURVIVORS, EXILE_MAJORITY_RATIO, MAX_EXILE_NOMINATIONS,
    GATHER_2P_FOOD, GATHER_2P_WATER,
    GATHER_3P_FOOD, GATHER_3P_WATER,
    GATHER_COOP_POINTS, GATHER_BETRAY_POINTS,
    GATHER_ALL_BETRAY_PT, GATHER_STEAL_POINTS,
    BETRAYAL_DEATH_PROB, ESCAPE_SLOTS, TOTAL_DAYS,
    VALID_LOCATIONS,
)
from .world_state import WorldState


def _as_tuple(value: Any) -> Any:
    """Convert JSON-loaded RNG state lists back to tuples recursively."""
    if isinstance(value, list):
        return tuple(_as_tuple(item) for item in value)
    return value


# ---------------------------------------------------------------------------
# Standard Action Result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ActionResult:
    """Returned by every authoritative action method."""
    success: bool
    action: str
    agent_id: str
    reason: str = ""
    event: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "action": self.action,
            "agent_id": self.agent_id,
            "reason": self.reason,
            "event": self.event,
            "details": self.details,
        }


class TalkValidationError(ValueError):
    """A side-effect-free rejection from the world talk boundary."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# Unified World API
# ---------------------------------------------------------------------------

class WorldAPI:
    """Single entry point for Role 4 to interact with the game world.

    Usage:
        api = WorldAPI(npc_data_path="npc_data.json")
        api.init_game(["npc_doctor", "npc_mayor", ..., "player"])

    Random source: pass `seed` for reproducible tests, or `rng` for
    a custom random.Random instance. Default uses random.SystemRandom.
    """

    # 角色三世界种子（地点列表和生存配置的权威来源）
    ROLE3_SEED_PATH = Path(__file__).resolve().parents[2] / "data" / "templates" / "mist-island.world.seed.json"

    def __init__(self, npc_data_path: str | None = None,
                 seed: int | None = None,
                 rng: random.Random | None = None):
        self.npc_data_path = Path(npc_data_path) if npc_data_path else None
        self._stock_rng = random.Random(seed) if seed is not None else random.SystemRandom()
        self._rng = rng if rng is not None else (
            random.Random(seed) if seed is not None else random.SystemRandom()
        )
        self.world_state = WorldState()
        # 收集中的中间状态：{interaction_id: [(agent_id, choice), ...]}
        self._pending_gathers: dict[str, list[tuple[str, str]]] = {}

    # ---- INIT ----

    def init_game(self, agent_ids: list[str]) -> dict[str, Any]:
        """Load NPC data、initial resource and world state."""
        if self.npc_data_path and self.npc_data_path.exists():
            self.world_state.init_from_npc_data(str(self.npc_data_path), stock_rng=self._stock_rng)
        else:
            for aid in agent_ids:
                self.world_state.alive_agents.add(aid)
                self.world_state.agent_positions[aid] = {
                    "x": 0, "y": 0, "location_id": "residential"
                }
                self.world_state.set_private_inventory(aid, 4, 4)

        self.world_state.day = 1
        self.world_state.global_step = 0
        return self.get_frontend_state()

    # ========================================================================
    # AUTHORITATIVE ACTION METHODS
    # All methods check agent is alive before executing.
    # 参数合同对齐 PROJECT_GUIDE.md §4。
    # ========================================================================

    # ---- 1. move(target_id) ----
    def do_move(self, agent_id: str, to_location_id: str) -> ActionResult:
        try:
            self.world_state.require_alive(agent_id)
        except ValueError as e:
            return ActionResult(False, "move", agent_id, reason=str(e))
        if to_location_id not in VALID_LOCATIONS:
            return ActionResult(False, "move", agent_id,
                                reason=f"Unknown location: {to_location_id}")
        if to_location_id == "fog" and self.world_state.is_night():
            return ActionResult(False, "move", agent_id, reason="夜间禁止进入迷雾")
        self.world_state.set_position(agent_id, 0, 0, to_location_id)
        self._step()
        ev = self._make_event("move", agent_id, location_id=to_location_id)
        self.world_state.push_public_event("move",
                                           f"{agent_id} moved to {to_location_id}")
        return ActionResult(True, "move", agent_id,
                            reason=f"{agent_id} moved to {to_location_id}",
                            event=ev)

    # ---- 2. talk(target_id, message?) ----
    def validate_talk(self, agent_id: str, target_id: str) -> None:
        """Check the authoritative live-world conditions for a conversation."""
        state = self.world_state
        if agent_id not in state.agent_positions:
            raise TalkValidationError("ACTOR_NOT_FOUND", "The speaking agent does not exist")
        if target_id not in state.agent_positions:
            raise TalkValidationError("TARGET_NOT_FOUND", "The talk target does not exist")
        if not state.is_alive(agent_id):
            raise TalkValidationError("ACTOR_NOT_ALIVE", "The speaking agent is not alive")
        if not state.is_alive(target_id):
            raise TalkValidationError("TARGET_NOT_ALIVE", "The talk target is not alive")
        actor_position = state.get_position(agent_id)
        target_position = state.get_position(target_id)
        if not actor_position or not target_position:
            raise TalkValidationError("TALK_NOT_ALLOWED", "Talk positions are unavailable")
        if actor_position.get("location_id") != target_position.get("location_id"):
            raise TalkValidationError("OUT_OF_RANGE", "The talk target is in another location")
        if target_id != agent_id:
            dx = abs(int(target_position.get("x", 0)) - int(actor_position.get("x", 0)))
            dy = abs(int(target_position.get("y", 0)) - int(actor_position.get("y", 0)))
            if dx > 5 or dy > 5:
                raise TalkValidationError("OUT_OF_RANGE", "The talk target is too far away")

    def do_talk(self, agent_id: str, target_id: str, message: str = "") -> ActionResult:
        try:
            self.validate_talk(agent_id, target_id)
        except TalkValidationError as e:
            return ActionResult(False, "talk", agent_id, reason=str(e))
        self._step()
        ev = self._make_event("talk", agent_id, target_id,
                              payload={"message": message})
        self.world_state.push_public_event("talk",
                                           f"{agent_id} talked to {target_id}")
        return ActionResult(True, "talk", agent_id,
                            reason=f"{agent_id} talked to {target_id}",
                            event=ev)

    # ---- 3. inspect(target_id) ----
    def do_inspect(self, agent_id: str, target_id: str) -> ActionResult:
        try:
            self.world_state.require_alive(agent_id)
        except ValueError as e:
            return ActionResult(False, "inspect", agent_id, reason=str(e))
        self._step()
        ev = self._make_event("inspect", agent_id, target_id)
        self.world_state.push_public_event("inspect",
                                           f"{agent_id} inspected {target_id}")
        return ActionResult(True, "inspect", agent_id,
                            reason=f"{agent_id} inspected {target_id}",
                            event=ev)

    # ---- 4. wait() ----
    def do_wait(self, agent_id: str) -> ActionResult:
        try:
            self.world_state.require_alive(agent_id)
        except ValueError as e:
            return ActionResult(False, "wait", agent_id, reason=str(e))
        self._step()
        ev = self._make_event("wait", agent_id)
        return ActionResult(True, "wait", agent_id,
                            reason=f"{agent_id} waited.",
                            event=ev)

    # ---- 5. propose_trade(target_id, offer, request) ----
    def do_propose_trade(self, agent_id: str, target_id: str,
                         offer: dict[str, int], request: dict[str, int]) -> ActionResult:
        try:
            self.world_state.require_alive(agent_id)
            self.world_state.require_alive(target_id)
        except ValueError as e:
            return ActionResult(False, "propose_trade", agent_id, reason=str(e))
        self._step()
        offer_food = offer.get("food", 0)
        offer_water = offer.get("water", offer.get("fresh-water", 0))
        req_food = request.get("food", 0)
        req_water = request.get("water", request.get("fresh-water", 0))
        ev = self._make_event("propose_trade", agent_id, target_id,
                              payload={"offer": {"food": offer_food, "water": offer_water},
                                       "request": {"food": req_food, "water": req_water}})
        self.world_state.push_public_event("propose_trade",
                                           f"{agent_id} proposed trade to {target_id}")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "propose_trade", agent_id,
                            reason=f"Proposed trade to {target_id}",
                            event=ev,
                            details={"offer": {"food": offer_food, "water": offer_water},
                                     "request": {"food": req_food, "water": req_water}})

    # ---- 6. accept_trade(target_id, trade_id, give, receive) ----
    def do_accept_trade(self, agent_id: str, target_id: str, trade_id: str,
                        give: dict[str, int], receive: dict[str, int]) -> ActionResult:
        """Execute a trade: agent gives 'give', receives 'receive' from target_id."""
        try:
            self.world_state.require_alive(agent_id)
            self.world_state.require_alive(target_id)
        except ValueError as e:
            return ActionResult(False, "accept_trade", agent_id, reason=str(e))

        gf = give.get("food", 0)
        gw = give.get("water", give.get("fresh-water", 0))
        rf = receive.get("food", 0)
        rw = receive.get("water", receive.get("fresh-water", 0))

        src = self.world_state.private_inventory.get(agent_id, {})
        dst = self.world_state.private_inventory.get(target_id, {})

        if src.get("food", 0) < gf:
            return ActionResult(False, "accept_trade", agent_id,
                                reason=f"Insufficient food: need {gf}, have {src.get('food', 0)}")
        if src.get("water", 0) < gw:
            return ActionResult(False, "accept_trade", agent_id,
                                reason=f"Insufficient water: need {gw}, have {src.get('water', 0)}")
        if dst.get("food", 0) < rf:
            return ActionResult(False, "accept_trade", agent_id,
                                reason=f"Partner lacks food: need {rf}, have {dst.get('food', 0)}")
        if dst.get("water", 0) < rw:
            return ActionResult(False, "accept_trade", agent_id,
                                reason=f"Partner lacks water: need {rw}, have {dst.get('water', 0)}")

        self.world_state.transfer_resource(agent_id, target_id, gf, gw)
        self.world_state.transfer_resource(target_id, agent_id, rf, rw)

        self._step()
        ev = self._make_event("trade_result", agent_id, target_id,
                              payload={"trade_id": trade_id,
                                       "agent_gave": {"food": gf, "water": gw},
                                       "agent_received": {"food": rf, "water": rw},
                                       "result": "completed"},
                              intensity=0.7)
        self.world_state.trade_log.append({
            "from": agent_id, "to": target_id,
            "trade_id": trade_id,
            "food_gave": gf, "water_gave": gw,
            "food_got": rf, "water_got": rw,
            "day": self.day,
        })
        self.world_state.push_public_event("trade_result",
                                           f"{agent_id} completed trade with {target_id}")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "accept_trade", agent_id,
                            reason=f"Trade completed: {agent_id} ↔ {target_id}",
                            event=ev,
                            details={"trade_id": trade_id,
                                     "gave": {"food": gf, "water": gw},
                                     "got": {"food": rf, "water": rw}})

    # ---- 7. reject_trade(target_id, trade_id, reason?) ----
    def do_reject_trade(self, agent_id: str, target_id: str,
                        trade_id: str, reason: str = "") -> ActionResult:
        try:
            self.world_state.require_alive(agent_id)
        except ValueError as e:
            return ActionResult(False, "reject_trade", agent_id, reason=str(e))
        self._step()
        ev = self._make_event("reject_trade", agent_id, target_id,
                              payload={"trade_id": trade_id, "reason": reason})
        self.world_state.push_public_event("reject_trade",
                                           f"{agent_id} rejected trade from {target_id}")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "reject_trade", agent_id,
                            reason=f"Rejected {target_id}: {reason or 'no reason given'}",
                            event=ev,
                            details={"trade_id": trade_id})

    # ---- 8. promise(target_id, promise_id, content, deadline?, conditions?) ----
    def do_promise(self, agent_id: str, target_id: str, promise_id: str,
                   content: str,
                   resource: dict[str, int] | None = None,
                   deadline: int | None = None,
                   conditions: str | None = None) -> ActionResult:
        """Register a promise. Tracks for later breach detection."""
        try:
            self.world_state.require_alive(agent_id)
            self.world_state.require_alive(target_id)
        except ValueError as e:
            return ActionResult(False, "promise", agent_id, reason=str(e))
        self._step()
        res = resource or {}
        res_food = res.get("food", res.get("fresh-water", 0) if "fresh-water" in res else 0)
        res_water = res.get("water", res.get("fresh-water", 0))
        int_pid = self.world_state.register_promise(agent_id, target_id, content,
                                                     {"food": res_food, "water": res_water})
        ev = self._make_event("promise", agent_id, target_id,
                              payload={"promise_id": promise_id,
                                       "internal_promise_id": int_pid,
                                       "content": content,
                                       "resource_promised": {"food": res_food, "water": res_water},
                                       "deadline": deadline,
                                       "conditions": conditions},
                              intensity=0.5)
        self.world_state.push_public_event("promise",
                                           f"{agent_id} made a promise to {target_id}")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "promise", agent_id,
                            reason=f"Promise recorded: {agent_id} → {target_id}",
                            event=ev,
                            details={"promise_id": promise_id, "content": content})

    # ---- breach ----
    def do_breach(self, agent_id: str, promise_id: int) -> ActionResult:
        """Record a promise breach."""
        try:
            self.world_state.require_alive(agent_id)
        except ValueError as e:
            return ActionResult(False, "breach", agent_id, reason=str(e))
        victim = self.world_state.mark_promise_breached(promise_id)
        if victim is None:
            return ActionResult(False, "breach", agent_id,
                                reason=f"Invalid promise_id: {promise_id}")
        self._step()
        ev = self._make_event("breach", agent_id, target_id=victim,
                              payload={"promise_id": promise_id}, intensity=1.0)
        self.world_state.push_public_event("breach",
                                           f"{agent_id} broke a promise to {victim}")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "breach", agent_id,
                            reason=f"Breach: #{promise_id} to {victim}",
                            event=ev,
                            details={"promise_id": promise_id, "victim": victim})

    def do_fulfill_promise(self, agent_id: str, promise_id: int) -> ActionResult:
        """Mark a promise as fulfilled."""
        self.world_state.mark_promise_fulfilled(promise_id)
        self._step()
        ev = self._make_event("promise_fulfilled", agent_id,
                              payload={"promise_id": promise_id})
        self.world_state.record_game_event(ev)
        return ActionResult(True, "promise_fulfilled", agent_id,
                            reason=f"Promise #{promise_id} fulfilled",
                            event=ev)

    # ---- 9. form_team(target_id, team_id, objective?, members?) ----
    def do_form_team(self, agent_id: str, target_id: str, team_id: str,
                     team_size: int = 2,
                     objective: str = "",
                     members: list[str] | None = None) -> ActionResult:
        """Form a gathering team."""
        try:
            self.world_state.require_alive(agent_id)
            for mid in (members or []):
                self.world_state.require_alive(mid)
        except ValueError as e:
            return ActionResult(False, "form_team", agent_id, reason=str(e))
        if objective == "":
            objective = "gather"
        team = [agent_id] + (members or [])
        if len(team) != team_size:
            return ActionResult(False, "form_team", agent_id,
                                reason=f"Team size mismatch: expected {team_size}, got {len(team)}")
        self._step()
        ev = self._make_event("form_team", agent_id, target_id=target_id,
                              payload={"team_id": team_id, "team": team,
                                       "team_size": team_size,
                                       "objective": objective})
        self.world_state.push_public_event("form_team",
                                           f"{agent_id} formed a {team_size}-person team")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "form_team", agent_id,
                            reason=f"Team formed: {team}",
                            event=ev,
                            details={"team_id": team_id, "team": team,
                                     "team_size": team_size})

    # ---- 10. choose_cooperate(target_id, interaction_id, team?, team_size?) ----
    def do_choose_cooperate(self, agent_id: str, target_id: str,
                            interaction_id: str,
                            team: list[str] | None = None,
                            team_size: int | None = None) -> ActionResult:
        """Record a cooperate choice during gathering. Settlement is deferred."""
        try:
            self.world_state.require_alive(agent_id)
        except ValueError as e:
            return ActionResult(False, "choose_cooperate", agent_id, reason=str(e))
        self._step()
        self._pending_gathers.setdefault(interaction_id, [])
        self._pending_gathers[interaction_id].append((agent_id, "cooperate"))
        sz = team_size or (len(team) if team else 2)
        ev = self._make_event("choose_cooperate", agent_id, target_id=target_id,
                              payload={"interaction_id": interaction_id,
                                       "team": team, "team_size": sz})
        self.world_state.record_game_event(ev)
        return ActionResult(True, "choose_cooperate", agent_id,
                            reason=f"Agent cooperates in {interaction_id}",
                            event=ev,
                            details={"interaction_id": interaction_id, "choice": "cooperate"})

    # ---- 11. choose_betray(target_id, interaction_id, team?, team_size?) ----
    def do_choose_betray(self, agent_id: str, target_id: str,
                         interaction_id: str,
                         team: list[str] | None = None,
                         team_size: int | None = None) -> ActionResult:
        """Record a betray choice during gathering. Settlement is deferred."""
        try:
            self.world_state.require_alive(agent_id)
        except ValueError as e:
            return ActionResult(False, "choose_betray", agent_id, reason=str(e))
        self._step()
        self._pending_gathers.setdefault(interaction_id, [])
        self._pending_gathers[interaction_id].append((agent_id, "betray"))
        sz = team_size or (len(team) if team else 2)
        ev = self._make_event("choose_betray", agent_id, target_id=target_id,
                              payload={"interaction_id": interaction_id,
                                       "team": team, "team_size": sz})
        self.world_state.record_game_event(ev)
        return ActionResult(True, "choose_betray", agent_id,
                            reason=f"Agent betrays in {interaction_id}",
                            event=ev,
                            details={"interaction_id": interaction_id, "choice": "betray"})

    # ---- gather settlement: execute when all choices are in ----
    def do_gather_settle(self, interaction_id: str,
                         team_size: int = 2) -> list[ActionResult]:
        """Execute a gathering settlement for the given interaction_id.
        Uses the fixed/injectable RNG for deterministic testability.
        夜间禁止在迷雾区结算搜集（fog 只白天开放）。
        """
        if self.world_state.is_night():
            return [ActionResult(False, "gather_settle", "system",
                                 reason="fog is forbidden at night")]
        team = self._pending_gathers.pop(interaction_id, [])
        if not team:
            return [ActionResult(False, "gather_settle", "system",
                                 reason=f"No pending gather for {interaction_id}")]

        # Alive check
        for agent_id, _ in team:
            if not self.world_state.is_alive(agent_id):
                return [ActionResult(False, "gather_settle", agent_id,
                                     reason=f"{agent_id} is not alive")]

        choices = [c for _, c in team]
        mode = self._determine_gather_mode(choices)

        if team_size == 2:
            food_yield, water_yield = GATHER_2P_FOOD, GATHER_2P_WATER
        else:
            food_yield, water_yield = GATHER_3P_FOOD, GATHER_3P_WATER

        results = self._compute_gather_results(team, mode, food_yield, water_yield)

        ans = []
        self.world_state.gather_log.setdefault(self.day, [])

        for agent_id, choice in team:
            r = results.get(agent_id, {})
            self._step()
            self.world_state.update_private_inventory(
                agent_id,
                food_delta=r.get("food", 0),
                water_delta=r.get("water", 0),
            )
            action = "choose_cooperate" if choice == "cooperate" else "choose_betray"

            if r.get("status") == "death_risk":
                self.world_state.kill_agent(agent_id, "gather_betrayal")
                self.world_state.push_public_event("elimination",
                                                   f"{agent_id} eliminated: gather_betrayal")

            ev = self._make_event("team_result", agent_id,
                                  payload={"interaction_id": interaction_id,
                                           "mode": mode, "choice": choice,
                                           "food_gained": r.get("food", 0),
                                           "water_gained": r.get("water", 0),
                                           "status": r.get("status", "")})
            self.world_state.record_game_event(ev)
            ans.append(ActionResult(True, action, agent_id,
                                    reason=f"Gather result: {r.get('status', '')}",
                                    event=ev, details=r))

        self.world_state.gather_log[self.day].append({
            "interaction_id": interaction_id,
            "team": [aid for aid, _ in team],
            "mode": mode,
            "results": results,
        })
        return ans

    # ---- legacy alias: team as [(agent_id, choice), ...] ----
    def roll_gather_decision(self) -> float:
        return self._rng.random()

    def do_gather_settle_direct(self, team: list[tuple[str, str]],
                                team_size: int = 2, *, betray_targets: dict | None = None) -> list[ActionResult]:
        """Direct gather settlement with explicit team list.
        Uses injectable RNG for deterministic tests.
        夜间禁止在迷雾区结算搜集。
        """
        if self.world_state.is_night():
            return [ActionResult(False, "gather", "system",
                                 reason="fog is forbidden at night")]
        for agent_id, _ in team:
            if not self.world_state.is_alive(agent_id):
                return [ActionResult(False, "gather", agent_id,
                                     reason=f"{agent_id} is not alive")]
        choices = [c for _, c in team]
        mode = self._determine_gather_mode(choices)
        if mode == "alliance_betray" and betray_targets is not None:
            victim = next(actor for actor, choice in team if choice == "cooperate")
            if any(betray_targets.get(actor) != victim for actor, choice in team if choice == "betray"):
                mode = "single_betray"
        if team_size == 2:
            food_yield, water_yield = GATHER_2P_FOOD, GATHER_2P_WATER
        else:
            food_yield, water_yield = GATHER_3P_FOOD, GATHER_3P_WATER
        results = self._compute_gather_results(team, mode, food_yield, water_yield)
        ans = []
        self.world_state.gather_log.setdefault(self.day, [])
        for agent_id, choice in team:
            r = results.get(agent_id, {})
            self._step()
            self.world_state.update_private_inventory(
                agent_id, food_delta=r.get("food", 0), water_delta=r.get("water", 0))
            action = "choose_cooperate" if choice == "cooperate" else "choose_betray"
            if r.get("status") == "death_risk":
                self.world_state.kill_agent(agent_id, "gather_betrayal")
                self.world_state.push_public_event("elimination",
                                                   f"{agent_id} eliminated: gather_betrayal")
            ev = self._make_event("team_result", agent_id,
                                  payload={"mode": mode, "choice": choice,
                                           "food_gained": r.get("food", 0),
                                           "water_gained": r.get("water", 0),
                                           "status": r.get("status", "")})
            self.world_state.record_game_event(ev)
            ans.append(ActionResult(True, action, agent_id,
                                    reason=f"Gather result: {r.get('status', '')}",
                                    event=ev, details=r))
        self.world_state.gather_log[self.day].append({
            "team": [aid for aid, _ in team], "mode": mode, "results": results,
        })
        return ans

    def _compute_gather_results(self, team: list[tuple[str, str]],
                                 mode: str, food_yield: int, water_yield: int
                                 ) -> dict[str, dict[str, Any]]:
        """v3 组队搜集结算 —— 详见 game_config.py 三、迷雾搜集产出配置。
        每人得到的点数独立随机分配为 food 或 water（bernoulli 0.5）。
        组队搜集本身永不致死。
        参数 food_yield / water_yield 已废弃，仅为向后兼容保留占位。
        """
        results: dict[str, dict[str, Any]] = {}
        n = len(team)

        def _split(points: int) -> tuple[int, int]:
            """把 N 个独立点随机分成 food/water。"""
            food = sum(1 for _ in range(points) if self._rng.random() < 0.5)
            return food, points - food

        if mode == "all_cooperate":
            # 纯合作：不论 2 人还是 3 人，每人 +2（点独立随机 food/water）
            for agent_id, _ in team:
                f, w = _split(GATHER_COOP_POINTS)
                results[agent_id] = {"food": f, "water": w, "status": "cooperate"}

        elif mode == "single_betray":
            betrayers = [aid for aid, c in team if c == "betray"]
            cooperators = [aid for aid, c in team if c == "cooperate"]
            if n == 2:
                # 2 人单背叛：背叛者独吞 4 点，合作者 0
                aid = betrayers[0]
                f, w = _split(GATHER_BETRAY_POINTS)
                results[aid] = {"food": f, "water": w, "status": "betray"}
                for aid in cooperators:
                    results[aid] = {"food": 0, "water": 0, "status": "cheated"}
            else:
                # 3 人里孤单背叛：失败——背叛者 0，其他两位无辜合作者仍 +2
                for aid in betrayers:
                    results[aid] = {"food": 0, "water": 0, "status": "lone_betray_failed"}
                for aid in cooperators:
                    f, w = _split(GATHER_COOP_POINTS)
                    results[aid] = {"food": f, "water": w, "status": "cooperate"}

        elif mode == "alliance_betray":
            # 3 人 2v1 结盟成功：结盟双方各 +2（1 采集 + 1 掠夺），
            # 受害者 0 收益 且 私库额外 -GATHER_STEAL_POINTS
            allies = [aid for aid, c in team if c == "betray"]
            victims = [aid for aid, c in team if c == "cooperate"]
            victim = victims[0]
            remaining = dict(self.world_state.get_private_inventory(victim))
            stolen = {"food": 0, "water": 0}
            for aid in allies:
                f, w = _split(1)
                first = "food" if _split(1)[0] else "water"
                second = "water" if first == "food" else "food"
                for resource in (first, second):
                    if remaining.get(resource, 0) > 0:
                        remaining[resource] -= 1
                        stolen[resource] += 1
                        f += int(resource == "food")
                        w += int(resource == "water")
                        break
                results[aid] = {"food": f, "water": w, "status": "alliance_betray"}
            results[victim] = {
                "food": -stolen["food"], "water": -stolen["water"],
                "status": "victim_of_alliance",
                "stolen_food": stolen["food"], "stolen_water": stolen["water"],
            }

        elif mode == "all_betray":
            if n == 2:
                # 2 人互背叛：各 +1
                for agent_id, _ in team:
                    f, w = _split(GATHER_ALL_BETRAY_PT)
                    results[agent_id] = {"food": f, "water": w, "status": "all_betray"}
            else:
                # 3 人全背叛：视为无有效合谋，全部 0
                for agent_id, _ in team:
                    results[agent_id] = {"food": 0, "water": 0, "status": "all_betray"}

        return results

    @staticmethod
    def _determine_gather_mode(choices: list[str]) -> str:
        """判定组队搜集模式。
        2 人：全合作 / single_betray / all_betray
        3 人：全合作 / single_betray（1 人独叛，2 人合作）/ alliance_betray（2v1 结盟）/ all_betray
        """
        n = len(choices)
        betrayers = sum(1 for c in choices if c == "betray")
        if betrayers == 0:
            return "all_cooperate"
        if betrayers == n:
            return "all_betray"
        if betrayers == 1:
            return "single_betray"
        # 剩下的都是 3 人里 2 背叛 —— 结盟 2v1
        return "alliance_betray"

    # ---- 12. assign_duty(target_id, duty, shift?, location_id?, duty_targets?) ----
    def do_assign_duty(self, agent_id: str, target_id: str, duty: str,
                       shift: str = "night",
                       location_id: str = "",
                       duty_targets: list[str] | None = None, *,
                       allow_short_roster: bool = False) -> ActionResult:
        """Assign duty targets for the night."""
        targets = duty_targets or [target_id]
        required = min(SHIFT_COUNT, len(self.alive_agents)) if allow_short_roster else SHIFT_COUNT
        if len(targets) != required or len(set(targets)) != required:
            return ActionResult(False, "assign_duty", agent_id,
                                reason=f"Need exactly {required} duty agents, got {len(targets)}")
        try:
            self.world_state.require_alive(agent_id)
            for dt in targets:
                self.world_state.require_alive(dt)
        except ValueError as e:
            return ActionResult(False, "assign_duty", agent_id, reason=str(e))
        self.world_state.shift_agents = list(targets)
        self.world_state.shift_history[self.day] = list(targets)
        self._step()
        loc = location_id or "campfire"
        ev = self._make_event("duty_assignment", agent_id, location_id=loc,
                              payload={"duty": duty, "shift": shift,
                                       "shift_agents": list(targets)})
        self.world_state.push_public_event("duty_assignment",
                                           f"Duty assigned: {targets}")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "assign_duty", agent_id,
                            reason=f"Duty: {targets}",
                            event=ev,
                            details={"duty": duty, "shift_agents": list(targets)})

    # ---- 13. vote_exile(target_id, round_id, reason?) ----
    def do_vote_exile(self, voter_id: str, target_id: str,
                      round_id: str = "",
                      reason: str = "") -> ActionResult:
        try:
            self.world_state.require_alive(voter_id)
        except ValueError as e:
            return ActionResult(False, "vote_exile", voter_id, reason=str(e))
        if voter_id == target_id:
            return ActionResult(False, "vote_exile", voter_id, reason="不能投票流放自己")
        if target_id not in self.world_state.alive_agents:
            return ActionResult(False, "vote_exile", voter_id,
                                reason=f"{target_id} is not a valid exile target")
        self.world_state.vote_records.setdefault(self.day, [])
        if any(vote["voter"] == voter_id and vote["round_id"] == round_id
               for vote in self.world_state.vote_records[self.day]):
            return ActionResult(False, "vote_exile", voter_id, reason="本轮已经投票")
        if sum(vote["voter"] == voter_id for vote in self.world_state.vote_records[self.day]) >= MAX_EXILE_NOMINATIONS:
            return ActionResult(False, "vote_exile", voter_id, reason=f"每人每晚最多投 {MAX_EXILE_NOMINATIONS} 票")
        self.world_state.vote_records[self.day].append(
            {"voter": voter_id, "target": target_id, "round_id": round_id, "reason": reason}
        )
        self._step()
        ev = self._make_event("vote_result", voter_id, target_id,
                              payload={"round_id": round_id, "reason": reason},
                              intensity=0.7)
        self.world_state.push_public_event("vote_result",
                                           f"{voter_id} voted to exile {target_id}")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "vote_exile", voter_id,
                            reason=f"Voted to exile {target_id}",
                            event=ev,
                            details={"round_id": round_id})

    @staticmethod
    def exile_votes_required(alive_count: int) -> int:
        return max(0, alive_count - 1) // 2 + 1

    @staticmethod
    def exile_limit(alive_count: int) -> int:
        return max(0, alive_count // 2 - 1)

    def settle_exile_votes(self, *, round_prefix: str | None = None) -> list[str]:
        """按开票时的存活人数计算通过票数与流放上限。"""
        if any(death["day"] == self.day and death["cause"] == "exiled"
               for death in self.world_state.death_log):
            return []
        votes = self.world_state.vote_records.get(self.day, [])
        if round_prefix is not None:
            votes = [vote for vote in votes if vote["round_id"].startswith(round_prefix)]
        if not votes:
            return []
        tally: dict[str, int] = {}
        alive_at_vote = set(self.world_state.alive_agents)
        for voter, target in {(r["voter"], r["target"]) for r in votes}:
            if voter != target and voter in alive_at_vote and target in alive_at_vote:
                tally[target] = tally.get(target, 0) + 1
        # 存活人数用于计算过半阈值（按当前活人数）
        alive_count = len(alive_at_vote)
        votes_required = self.exile_votes_required(alive_count)
        exile_limit = self.exile_limit(alive_count)
        # 票数从高到低；同票按 agent_id 稳定排序，保证确定性
        ranked = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
        passed = [(target, count) for target, count in ranked if count >= votes_required][:exile_limit]
        self.world_state.kill_agents([{"agent_id": target, "cause": "exiled"} for target, _ in passed])
        for target, count in passed:
            self.world_state.push_public_event(
                "elimination", f"{target} eliminated: exiled ({count} votes)"
            )
            ev = self._make_event(
                "elimination", "system", target_id=target,
                payload={
                    "cause": "exiled",
                    "vote_count": count,
                    "vote_tally": dict(tally),
                    "threshold": (alive_count - 1) * EXILE_MAJORITY_RATIO,
                    "votes_required": votes_required,
                    "alive_at_vote": alive_count,
                },
                intensity=1.0,
            )
            self.world_state.record_game_event(ev)
        return [target for target, _ in passed]

    # ---- 第 5 天上船投票 ----
    def do_vote_escape(self, voter_id: str, target_id: str,
                       reason: str = "") -> ActionResult:
        """全体投票选谁上船。每位存活者对每位候选人只能投 1 票。
        仅在第 TOTAL_DAYS 天开放。
        """
        if self.day != TOTAL_DAYS:
            return ActionResult(False, "vote_escape", voter_id,
                                reason=f"Escape vote only opens on day {TOTAL_DAYS}")
        try:
            self.world_state.require_alive(voter_id)
        except ValueError as e:
            return ActionResult(False, "vote_escape", voter_id, reason=str(e))
        if target_id not in self.world_state.alive_agents:
            return ActionResult(False, "vote_escape", voter_id,
                                reason=f"{target_id} is not a valid escape target")
        # 去重：同一人对同一目标只算一票
        voter_prior = [r for r in self.world_state.escape_votes if r["voter"] == voter_id]
        for r in voter_prior:
            if r["target"] == target_id:
                return ActionResult(False, "vote_escape", voter_id,
                                    reason=f"{voter_id} already voted for {target_id}")
        # 每位投票者最多投 ESCAPE_SLOTS 张不同的票（GAME_INTRO §六）
        if len(voter_prior) >= ESCAPE_SLOTS:
            return ActionResult(False, "vote_escape", voter_id,
                                reason=f"{voter_id} already used {ESCAPE_SLOTS} escape votes")
        self.world_state.escape_votes.append(
            {"voter": voter_id, "target": target_id, "reason": reason}
        )
        self._step()
        ev = self._make_event("vote_escape", voter_id, target_id,
                              payload={"reason": reason}, intensity=0.9)
        self.world_state.push_public_event("vote_escape",
                                           f"{voter_id} voted for {target_id} to board")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "vote_escape", voter_id,
                            reason=f"Voted {target_id} to board", event=ev)

    def settle_escape_votes(self) -> dict[str, Any]:
        """按票数选出前 ESCAPE_SLOTS 名上船者；平票时按 agent_id 字典序稳定排序。
        剩余存活者视为失败结局。
        返回 {"escaped": [...], "left_behind": [...], "tally": {aid: count}}
        """
        if self.day != TOTAL_DAYS:
            raise ValueError(f"Escape settlement only on day {TOTAL_DAYS}")
        tally: dict[str, int] = {}
        for aid in self.world_state.alive_agents:
            tally[aid] = 0
        for r in self.world_state.escape_votes:
            if r["target"] in tally:
                tally[r["target"]] += 1
        # 票高优先；同票按 agent_id 稳定排序
        ranked = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
        escaped = [aid for aid, _ in ranked[:ESCAPE_SLOTS]]
        left = [aid for aid in self.world_state.alive_agents if aid not in escaped]
        self.world_state.escaped_agents = list(escaped)
        for aid in escaped:
            ev = self._make_event("escape_win", "system", target_id=aid,
                                  payload={"votes": tally[aid]}, intensity=1.0)
            self.world_state.push_public_event("escape_win",
                                               f"{aid} boarded the rescue ship")
            self.world_state.record_game_event(ev)
        for aid in left:
            ev = self._make_event("escape_lose", "system", target_id=aid,
                                  payload={"votes": tally.get(aid, 0)}, intensity=0.9)
            self.world_state.push_public_event("escape_lose",
                                               f"{aid} was left on the island")
            self.world_state.record_game_event(ev)
        return {"escaped": escaped, "left_behind": left, "tally": tally}

    # ---- 14. listen_in(target_id, conversation_id, participants?) ----
    def do_listen_in(self, agent_id: str, target_id: str,
                     conversation_id: str,
                     participants: list[str] | None = None,
                     location_id: str = "") -> ActionResult:
        try:
            self.world_state.require_alive(agent_id)
        except ValueError as e:
            return ActionResult(False, "listen_in", agent_id, reason=str(e))
        loc = location_id or "square"
        if loc not in VALID_LOCATIONS:
            return ActionResult(False, "listen_in", agent_id,
                                reason=f"Cannot eavesdrop at {loc}")
        chances = {"square": 0.8, "campfire": 0.7, "residential": 0.3, "fog": 0.5}
        chance = chances.get(loc, 0.3)
        self._step()
        ev = self._make_event("overheard", agent_id, target_id=target_id,
                              location_id=loc,
                              payload={"conversation_id": conversation_id,
                                       "participants": participants or [],
                                       "chance": chance})
        self.world_state.push_public_event("overheard",
                                           f"{agent_id} overheard at {loc}")
        self.world_state.record_game_event(ev)
        return ActionResult(True, "listen_in", agent_id,
                            reason=f"Overheard at {loc} (accuracy: {chance:.0%})",
                            event=ev,
                            details={"conversation_id": conversation_id,
                                     "accuracy": chance, "location_id": loc})

    # ========================================================================
    # SURVIVAL SETTLEMENT（每日结算，Role4 在日终调用一次）
    # ========================================================================

    def settle_daily_survival(self) -> dict[str, Any]:
        """Run daily consumption + duty penalty. Call ONCE per day-end."""
        deaths = self.world_state.apply_daily_consumption()
        for d in deaths:
            self.world_state.push_public_event("elimination",
                                               f"{d['agent_id']} eliminated: {d['cause']}")
            ev = self._make_event("elimination", "system", target_id=d["agent_id"],
                                  payload={"cause": d["cause"]}, intensity=1.0)
            self.world_state.record_game_event(ev)
        self.world_state.shift_agents = []
        self.world_state.day += 1
        self.world_state.set_time_of_day("day")
        return {"deaths": deaths, "alive_count": len(self.world_state.alive_agents)}

    # ========================================================================
    # FRONTEND / WORLD CONTEXT（供 Role3 & Role4）
    # ========================================================================

    def get_frontend_state(self) -> dict[str, Any]:
        """Public game state for the frontend. NEVER leaks private inventory."""
        return self.world_state.get_frontend_state()

    def export_snapshot(self) -> dict[str, Any]:
        """Export complete authoritative world state for a local save game."""
        ws = self.world_state
        try:
            rng_state = self._rng.getstate()
        except NotImplementedError:
            rng_state = None
        return {
            "snapshot_version": 1,
            "day": ws.day,
            "phase": ws.phase,
            "time_of_day": ws.time_of_day,
            "global_step": ws.global_step,
            "agent_positions": ws.agent_positions,
            "private_inventory": ws.private_inventory,
            "alive_agents": sorted(ws.alive_agents),
            "dead_agents": sorted(ws.dead_agents),
            "death_log": ws.death_log,
            "shift_agents": ws.shift_agents,
            "shift_history": ws.shift_history,
            "vote_records": ws.vote_records,
            "escape_votes": ws.escape_votes,
            "escaped_agents": ws.escaped_agents,
            "trade_log": ws.trade_log,
            "gather_log": ws.gather_log,
            "promise_registry": ws.promise_registry,
            "public_events": ws.public_events,
            "game_events": ws.game_events,
            "pending_gathers": self._pending_gathers,
            "rng_state": rng_state,
        }

    def import_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore a snapshot previously returned by :meth:`export_snapshot`."""
        if snapshot.get("snapshot_version") != 1:
            raise ValueError("Unsupported world snapshot version")
        ws = self.world_state
        ws.day = int(snapshot["day"])
        ws.phase = snapshot.get("phase")
        ws.time_of_day = snapshot.get("time_of_day", "day")
        ws.global_step = int(snapshot["global_step"])
        ws.agent_positions = dict(snapshot["agent_positions"])
        ws.private_inventory = dict(snapshot["private_inventory"])
        ws.alive_agents = set(snapshot["alive_agents"])
        ws.dead_agents = set(snapshot["dead_agents"])
        ws.death_log = list(snapshot["death_log"])
        ws.shift_agents = list(snapshot["shift_agents"])
        ws.shift_history = {int(k): v for k, v in snapshot["shift_history"].items()}
        ws.vote_records = {int(k): v for k, v in snapshot["vote_records"].items()}
        ws.escape_votes = list(snapshot.get("escape_votes", []))
        ws.escaped_agents = list(snapshot.get("escaped_agents", []))
        ws.trade_log = list(snapshot["trade_log"])
        ws.gather_log = {int(k): v for k, v in snapshot["gather_log"].items()}
        ws.promise_registry = list(snapshot["promise_registry"])
        ws.public_events = list(snapshot["public_events"])
        ws.game_events = list(snapshot["game_events"])
        self._pending_gathers = {
            str(key): [tuple(item) for item in value]
            for key, value in snapshot.get("pending_gathers", {}).items()
        }
        if snapshot.get("rng_state") is not None:
            self._rng.setstate(_as_tuple(snapshot["rng_state"]))

    def build_world_context(self, agent_id: str) -> dict[str, Any]:
        """Build Role3's WorldContext. Only shows own inventory."""
        own_inv = self.world_state.get_private_inventory(agent_id)
        ctx = self.world_state.build_world_context(agent_id)
        ctx["world_facts"]["own_inventory"] = own_inv
        ctx["world_facts"]["day"] = self.world_state.day
        ctx["world_facts"]["phase"] = self.world_state.phase
        ctx["world_facts"]["on_shift"] = list(self.world_state.shift_agents)
        return ctx

    # ---- 角色四用查询方法 ----

    def get_private_inventory(self, agent_id: str) -> dict[str, int]:
        return self.world_state.get_private_inventory(agent_id)

    def transfer_resource(self, from_id: str, to_id: str,
                          food: int, water: int) -> tuple[int, int]:
        return self.world_state.transfer_resource(from_id, to_id, food, water)

    def get_position(self, agent_id: str):
        return self.world_state.get_position(agent_id)

    def set_position(self, agent_id: str, x: int, y: int, location_id: str):
        return self.world_state.set_position(agent_id, x, y, location_id)

    def is_alive(self, agent_id: str) -> bool:
        return self.world_state.is_alive(agent_id)

    # ---- 昼夜阶段暴露给 role4/前端 ----
    def set_time_of_day(self, tod: str):
        """切换白天/夜晚。夜间迷雾禁入且必须 3 人值班。"""
        self.world_state.set_time_of_day(tod)

    def is_night(self) -> bool:
        return self.world_state.is_night()

    def advance_day(self):
        """进入下一天，自动回到白天，清空当日值班。"""
        self.world_state.advance_day()

    # ---- 第 5 天上船投票（对外委托） ----
    def vote_escape(self, voter_id: str, target_id: str, reason: str = ""):
        return self.do_vote_escape(voter_id, target_id, reason=reason)

    def settle_escape(self) -> dict[str, Any]:
        return self.settle_escape_votes()

    @property
    def escaped_agents(self):
        return list(self.world_state.escaped_agents)

    @property
    def time_of_day(self):
        return self.world_state.time_of_day

    @property
    def agent_positions(self):
        return self.world_state.agent_positions

    @property
    def alive_agents(self):
        return self.world_state.alive_agents

    @property
    def shift_agents(self):
        return self.world_state.shift_agents

    @property
    def day(self) -> int:
        return self.world_state.day

    @property
    def phase(self):
        return self.world_state.phase

    # ========================================================================
    # INTERNALS
    # ========================================================================

    def _step(self):
        self.world_state.global_step += 1

    def _make_event(self, event_type: str, actor_id: str,
                    target_id: str | None = None,
                    location_id: str = "",
                    payload: dict[str, Any] | None = None,
                    intensity: float = 0.5) -> dict[str, Any]:
        """Build a standard event dict matching Role3/4 contract."""
        if not location_id:
            pos = self.world_state.agent_positions.get(actor_id, {})
            location_id = pos.get("location_id", "residential")
        affected = [actor_id]
        if target_id:
            affected.append(target_id)
        if payload and "shift_agents" in payload:
            affected = list(set(affected + payload["shift_agents"]))
        if payload and "team" in payload:
            affected = list(set(affected + payload["team"]))
        return {
            "event_id": f"{event_type}-{self.world_state.global_step}-{uuid4().hex[:6]}",
            "event_type": event_type,
            "actor_id": actor_id,
            "target_id": target_id,
            "location_id": location_id,
            "intensity": intensity,
            "timestamp": self.world_state.global_step,
            "day": self.world_state.day,
            "payload": {
                "affected_agent_ids": list(set(affected)),
                **(payload or {}),
            },
        }
