"""
《迷雾孤岛：生存博弈》— 世界运行时状态 (v2.0)
角色1：游戏世界与剧情设计

**唯一数据源** — 所有库存、位置、存活状态、承诺追踪均由此维护。
Role4、ResourceManager、GameEventManager 均通过此对象读写。
"""
import json
import random
from .game_config import *
from .npc_profiles import load_npc_profiles


class WorldState:
    """
    世界运行时状态管理器 — 单一数据源。
    所有组件通过此对象读取/更新世界状态，不得自行维护副本。
    """

    def __init__(self):
        # === 时间 ===
        self.day = 1              # 当前天数 (1-5)
        self.phase = None         # 当前阶段 (DayPhase 枚举值)
        self.time_of_day = "day"  # "day" | "night" —— 白天可搜集迷雾；夜间迷雾禁入且须 3 人值班
        self.global_step = 0      # 全局时间步

        # === NPC 位置 ===
        self.agent_positions = {}   # {agent_id: {"x": int, "y": int, "location_id": str}}

        # === 私密库存（唯一权威来源；所有资源均为私有） ===
        self.private_inventory = {}  # {agent_id: {"food": int, "water": int}}

        # === 存活/淘汰 ===
        self.alive_agents = set()
        self.dead_agents = set()
        self.death_log = []  # [{agent_id, cause, day, timestamp}]

        # === 值班 ===
        self.shift_agents = []     # 今晚值班者
        self.shift_history = {}    # {day: [agent_ids]}

        # === 投票 ===
        self.vote_records = {}     # {day: [{voter, target}]}
        # === 第 5 天上船投票（每人可投多票，最多 ESCAPE_SLOTS 个不同目标） ===
        self.escape_votes = []     # [{voter, target}]
        self.escaped_agents = []   # 最终上船的名单

        # === 交易记录 ===
        self.trade_log = []        # [{from, to, food, water, success, day}]

        # === 搜集记录 ===
        self.gather_log = {}       # {day: [{team, mode, results}]}

        # === 承诺追踪（新增：用于检测 breach） ===
        self.promise_registry = []  # [{from_id, to_id, content, resource, day, fulfilled, breached}]

        # === 公开事件流（前端展示用） ===
        self.public_events = []    # [{event_type, description, day, timestamp}]

        # === 标准事件流（供 Role3/Role4 消费） ===
        self.game_events = []      # [event_dict, ...] 标准事件格式

    # ========== 初始化 ==========

    def init_from_npc_data(self, npc_data_path, *, stock_rng=None):
        """从 npc_data.json 初始化角色位置和库存"""
        profiles = load_npc_profiles(npc_data_path)
        with open(npc_data_path, encoding='utf-8') as f:
            data = json.load(f)

        stock_rng = stock_rng or random.SystemRandom()
        npc_stocks = [NPC_INITIAL_STOCK[::(-1 if index % 2 else 1)] for index in range(len(profiles))]
        stock_rng.shuffle(npc_stocks)
        for npc, (food, water) in zip(profiles.values(), npc_stocks):
            aid = npc["id"]
            self.alive_agents.add(aid)
            location_id = npc.get("living_area", "residential")
            if location_id not in VALID_LOCATIONS:
                raise ValueError(f"Invalid NPC initial location for {aid}: {location_id}")
            self.agent_positions[aid] = {"x": 0, "y": 0, "location_id": location_id}
            self.private_inventory[aid] = {
                "food": food,
                "water": water,
            }

        player = data.get("player", {})
        if player:
            pid = player["id"]
            self.alive_agents.add(pid)
            self.agent_positions[pid] = {"x": 0, "y": 0, "location_id": "residential"}
            food, water = stock_rng.choice((PLAYER_INITIAL_STOCK, PLAYER_INITIAL_STOCK[::-1]))
            self.private_inventory[pid] = {
                "food": food,
                "water": water,
            }

    # ========== 存活检查 ==========

    def is_alive(self, agent_id):
        return agent_id in self.alive_agents

    def is_dead(self, agent_id):
        return agent_id in self.dead_agents

    def require_alive(self, agent_id):
        """抛出异常如果角色已淘汰"""
        if agent_id not in self.alive_agents:
            raise ValueError(f"{agent_id} is not alive (dead or never existed)")

    # ========== 位置查询 ==========

    def set_position(self, agent_id, x, y, location_id):
        if location_id not in VALID_LOCATIONS:
            raise ValueError(f"Invalid location: {location_id}. Valid: {VALID_LOCATIONS}")
        self.agent_positions[agent_id] = {"x": x, "y": y, "location_id": location_id}

    def get_position(self, agent_id):
        return self.agent_positions.get(agent_id)

    def get_nearby_agents(self, agent_id, range_tiles=5):
        """获取附近角色列表"""
        pos = self.agent_positions.get(agent_id)
        if not pos:
            return []
        nearby = []
        for aid, apos in self.agent_positions.items():
            if aid == agent_id or aid not in self.alive_agents:
                continue
            dx = abs(apos["x"] - pos["x"])
            dy = abs(apos["y"] - pos["y"])
            if dx <= range_tiles and dy <= range_tiles:
                nearby.append(aid)
        return nearby

    def get_agents_at_location(self, location_id):
        """获取某地点的所有活着角色"""
        return [aid for aid, pos in self.agent_positions.items()
                if pos.get("location_id") == location_id and aid in self.alive_agents]

    # ========== 库存读写（唯一入口） ==========

    def get_private_inventory(self, agent_id):
        """获取本人库存（仅本人/Role1内部调用）"""
        return dict(self.private_inventory.get(agent_id, {"food": 0, "water": 0}))

    def update_private_inventory(self, agent_id, food_delta=0, water_delta=0):
        """增减本人库存"""
        if agent_id in self.private_inventory:
            inv = self.private_inventory[agent_id]
            inv["food"] = max(0, inv["food"] + food_delta)
            inv["water"] = max(0, inv["water"] + water_delta)

    def set_private_inventory(self, agent_id, food, water):
        """直接设置库存（仅初始化用）"""
        self.private_inventory[agent_id] = {"food": max(0, food), "water": max(0, water)}

    def transfer_resource(self, from_id, to_id, food, water):
        """资源转移（交易执行）。自动校验库存充足。"""
        src = self.private_inventory.get(from_id, {})
        actual_food = min(food, src.get("food", 0))
        actual_water = min(water, src.get("water", 0))
        self.update_private_inventory(from_id, -actual_food, -actual_water)
        self.update_private_inventory(to_id, actual_food, actual_water)
        return actual_food, actual_water

    def get_public_inventory(self, agent_id):
        """获取公开信息版库存（外部调用永远返回 None）"""
        return None  # 信息不对称核心规则

    # ========== 昼夜与阶段推进 ==========

    def set_time_of_day(self, tod):
        """设置白天/夜晚。合法值：'day' 或 'night'。"""
        if tod not in ("day", "night"):
            raise ValueError(f"invalid time_of_day: {tod}")
        self.time_of_day = tod

    def is_night(self):
        return self.time_of_day == "night"

    def advance_day(self):
        """进入下一天，重置为白天，并清空当日值班列表（历史保留）。"""
        self.day += 1
        self.time_of_day = "day"
        self.shift_agents = []

    # ========== 承诺追踪 ==========

    def register_promise(self, from_id, to_id, content, resource=None):
        """记录一个承诺，返回 promise_id"""
        pid = len(self.promise_registry)
        self.promise_registry.append({
            "promise_id": pid,
            "from_id": from_id,
            "to_id": to_id,
            "content": content,
            "resource": resource or {},
            "day": self.day,
            "fulfilled": False,
            "breached": False,
        })
        return pid

    def mark_promise_fulfilled(self, promise_id):
        """标记承诺已履行"""
        if promise_id < len(self.promise_registry):
            self.promise_registry[promise_id]["fulfilled"] = True

    def mark_promise_breached(self, promise_id):
        """标记承诺被违反，返回被违约的受害者"""
        if promise_id < len(self.promise_registry):
            self.promise_registry[promise_id]["breached"] = True
            return self.promise_registry[promise_id]["to_id"]
        return None

    def get_pending_promises(self, agent_id):
        """获取某角色作为承诺方的未完成承诺"""
        return [p for p in self.promise_registry
                if p["from_id"] == agent_id and not p["fulfilled"] and not p["breached"]]

    def get_promises_to(self, agent_id):
        """获取对某角色做出的承诺（别人承诺给他的）"""
        return [p for p in self.promise_registry
                if p["to_id"] == agent_id and not p["breached"]]

    # ========== 每日结算 ==========

    def daily_consumption(self, agent_id: str) -> dict[str, int]:
        if agent_id in self.shift_history.get(self.day, self.shift_agents):
            return {"food": SHIFT_FOOD_PENALTY, "water": SHIFT_WATER_PENALTY}
        return {"food": BASE_FOOD_PER_DAY, "water": BASE_WATER_PER_DAY}

    def apply_daily_consumption(self):
        """对所有存活角色扣除每日消耗，返回淘汰名单"""
        deaths = []
        for aid in sorted(self.alive_agents):
            inv = self.private_inventory.get(aid, {"food": 0, "water": 0})
            cost = self.daily_consumption(aid)
            need_food, need_water = cost["food"], cost["water"]

            if inv["food"] < need_food:
                deaths.append({"agent_id": aid, "cause": "starvation"})
            elif inv["water"] < need_water:
                deaths.append({"agent_id": aid, "cause": "dehydration"})
            else:
                inv["food"] -= need_food
                inv["water"] -= need_water
        self.kill_agents(deaths)
        return deaths

    def kill_agent(self, agent_id, cause):
        self.kill_agents([{"agent_id": agent_id, "cause": cause}])

    def kill_agents(self, deaths):
        """淘汰角色并清空其物资。"""
        for death in deaths:
            agent_id = death["agent_id"]
            if agent_id not in self.alive_agents:
                continue
            self.alive_agents.remove(agent_id)
            self.dead_agents.add(agent_id)
            self.set_private_inventory(agent_id, 0, 0)
            self.death_log.append({
                "agent_id": agent_id,
                "cause": death["cause"],
                "day": self.day,
                "timestamp": self.global_step,
            })

    # ========== 事件记录 ==========

    def push_public_event(self, event_type, description, intensity=0.5, data=None):
        """推入一条公开事件（前端展示用）"""
        self.public_events.append({
            "event_type": event_type,
            "description": description,
            "day": self.day,
            "timestamp": self.global_step,
            "intensity": intensity,
            "data": data or {},
        })

    def record_game_event(self, event_dict):
        """记录一条标准格式游戏事件（供 Role3/Role4 消费）"""
        self.game_events.append(event_dict)

    def get_recent_events(self, n=20):
        """获取最近N条标准事件"""
        return self.game_events[-n:]

    # ========== 给 角色3 的 WorldContext ==========

    def build_world_context(self, agent_id):
        """为角色3构造每个NPC决策前的世界上下文"""
        return {
            "agent_id": agent_id,
            "location_id": self.agent_positions.get(agent_id, {}).get("location_id", ""),
            "nearby_entities": self.get_nearby_agents(agent_id),
            "available_actions": [
                "talk", "move", "inspect", "wait",
                "propose_trade", "accept_trade", "reject_trade",
                "promise", "form_team", "choose_cooperate", "choose_betray",
                "assign_duty", "vote_exile", "listen_in",
            ],
            "reachable_locations": ["residential", "square", "fog", "campfire"],
            "interactable_targets": self.get_nearby_agents(agent_id),
            "world_facts": {
                "day": self.day,
                "alive_count": len(self.alive_agents),
                "on_shift": self.shift_agents,
                "time_of_day": self.time_of_day,
                "fog_open": self.time_of_day == "day",
            }
        }

    # ========== 给 角色4 的前端数据 ==========

    def get_frontend_state(self):
        """返回前端需要的完整公开世界状态。绝不泄露私人库存。"""
        all_chars = []
        for aid in sorted(self.alive_agents):
            all_chars.append({
                "id": aid,
                "alive": True,
                "position": self.agent_positions.get(aid),
                "is_on_shift": aid in self.shift_agents,
            })
        for aid in sorted(self.dead_agents):
            death_info = next((d for d in self.death_log if d["agent_id"] == aid), {})
            all_chars.append({
                "id": aid,
                "alive": False,
                "position": self.agent_positions.get(aid),
                "is_on_shift": False,
                "death_cause": death_info.get("cause", "unknown"),
                "death_day": death_info.get("day", "?"),
            })

        return {
            "world": {
                "day": self.day,
                "phase": self.phase,
                "time_of_day": self.time_of_day,
                "fog_open": self.time_of_day == "day",
                "global_step": self.global_step,
                "alive_count": len(self.alive_agents),
                "total_agents": len(self.alive_agents) + len(self.dead_agents),
                "is_game_over": len(self.alive_agents) < MIN_SURVIVORS,
                "days_remaining": max(0, TOTAL_DAYS - self.day + 1),
            },
            "survival_config": {
                "daily_consumption": {"food": BASE_FOOD_PER_DAY, "water": BASE_WATER_PER_DAY},
                "duty_consumption": {"food": SHIFT_FOOD_PENALTY, "water": SHIFT_WATER_PENALTY},
                "escape_slots": ESCAPE_SLOTS,
                "rescue_day": TOTAL_DAYS,
            },
            "characters": all_chars,
            "recent_events": self.public_events[-20:],
            "shift": {
                "required_count": SHIFT_COUNT,
                "current": list(self.shift_agents),
            },
        }
