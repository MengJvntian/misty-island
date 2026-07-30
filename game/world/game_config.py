"""
《迷雾孤岛：生存博弈》— 全局游戏配置
角色1：游戏世界与剧情设计

所有数值常量统一管理，方便调参。
"""

# ============================================================
# 一、孤岛基础参数
# ============================================================

# 地图尺寸（匹配界面渲染）
MAZE_WIDTH = 140
MAZE_HEIGHT = 100
SQ_TILE_SIZE = 32

# 孤岛世界名称
ISLAND_NAME = "the_fog_island"

# 总天数
TOTAL_DAYS = 5

# 玩家数量
PLAYER_COUNT = 1

# NPC 数量
NPC_COUNT = 8

# 总人数
TOTAL_AGENTS = PLAYER_COUNT + NPC_COUNT

# 登船名额
ESCAPE_SLOTS = 2

# ============================================================
# 二、双生存资源参数
# ============================================================

# 每日基础消耗（每人每天必须 ≥ 此值，否则淘汰）
BASE_FOOD_PER_DAY = 1   # 基础食物消耗
BASE_WATER_PER_DAY = 1  # 基础淡水消耗

# 值班惩罚（次日消耗翻倍）
SHIFT_FOOD_PENALTY = 2  # 值班者次日需要 2 食物
SHIFT_WATER_PENALTY = 2 # 值班者次日需要 2 淡水

# 初始资源（每人开局随机在范围内波动）
INIT_FOOD_MIN = 3
INIT_FOOD_MAX = 5
INIT_WATER_MIN = 3
INIT_WATER_MAX = 5

# ============================================================
# 三、迷雾搜集产出配置（v3 规则 — 组队搜集永不致死）
# ============================================================
#
# 双人（囚徒困境）：
#   双方合作     → 各得 2 点资源（每点独立随机为 food 或 water）
#   一方合作一方背叛 → 背叛者得 4 点，合作者得 0
#   双方背叛     → 各得 1 点
#
# 三人（结盟困境，最多允许一人被针对）：
#   纯合作 CCC       → 每人 +2
#   2v1 结盟成功     → 结盟双方各 +2（1 点采集 + 1 点从受害者私库掠夺），
#                     受害者 0 收益且私库-2
#   全合作里出现"孤单背叛"（即失败的独占尝试）→ 背叛者 0 收益，
#                     被针对目标不受影响（他人仍是正常合作者，各拿 +2）
#   无辜的合作者永远得 +2；不允许"两人同时背叛第三人"以外的双背叛。
#
# 组队搜集本身不会导致淘汰；淘汰只能来自饥渴或被投票流放。
# ============================================================

# 每人每轮搜集总点数（分随机 food/water）
GATHER_COOP_POINTS   = 2    # 双人合作 / 三人纯合作
GATHER_BETRAY_POINTS = 4    # 双人单方背叛的独吞收益
GATHER_ALL_BETRAY_PT = 1    # 双人双背叛
GATHER_STEAL_POINTS  = 2    # 三人结盟成功时从受害者掠夺的资源点

# 组队搜集永不致死
BETRAYAL_DEATH_PROB = 0.0

# 旧常量保留（若他处仍在读取，则给一个安全默认）
GATHER_2P_FOOD = 2
GATHER_2P_WATER = 2
GATHER_3P_FOOD = 2
GATHER_3P_WATER = 2

# ============================================================
# 四、夜间值班参数
# ============================================================

# 每晚固定值班人数
SHIFT_COUNT = 3

# 最小存活人数（低于此值触发团灭结局）
MIN_SURVIVORS = 3

# ============================================================
# 五、投票流放参数
# ============================================================

# 每日最多流放人数
MAX_EXILE_PER_DAY = 3

# 流放需要超过半数同意
EXILE_MAJORITY_RATIO = 0.5

# ============================================================
# 六、地图区域定义 — 与前端 mist-island-pixel-map.html 对齐
# ============================================================

# 四大区域（标准短ID）
LOCATION_RESIDENTIAL = "residential"  # 居住区：个人私密库存
LOCATION_SQUARE = "square"            # 补给广场：交易、公示、NPC私聊
LOCATION_FOG = "fog"                  # 毒雾搜集区：白天资源获取
LOCATION_CAMPFIRE = "campfire"        # 篝火营地：夜间讨论、值班、投票

# 旧常量别名（向后兼容）
SECTOR_LIVING = LOCATION_RESIDENTIAL
SECTOR_GATHER = LOCATION_FOG
SECTOR_MATERIAL = LOCATION_SQUARE
SECTOR_BONFIRE = LOCATION_CAMPFIRE

# 所有合法地点
VALID_LOCATIONS = [LOCATION_RESIDENTIAL, LOCATION_SQUARE, LOCATION_FOG, LOCATION_CAMPFIRE]

# 区域列表（简体中文标签）
SECTORS = {
    "residential": "居住区",
    "square": "补给广场",
    "fog": "毒雾搜集区",
    "campfire": "篝火营地",
}

# ============================================================
# 七、事件类型枚举
# ============================================================

class GameEventType:
    """游戏中所有事件类型（与角色3对齐）"""
    # 交易事件
    TRADE_PROPOSE = "trade_propose"
    TRADE_RESULT = "trade_result"      # ← 角色3用这个
    TRADE_REJECT = "reject_trade"
    TRADE_BETRAY = "trade_betray"

    # 承诺事件
    PROMISE = "promise"
    BREACH = "breach"                  # ← 角色3要求

    # 搜集事件
    TEAM_RESULT = "team_result"        # ← 角色3用这个（含组队+合作/背叛结果）
    GATHER_TEAM_FORM = "gather_team_form"
    GATHER_COOPERATE = "gather_cooperate"
    GATHER_BETRAY = "gather_betray"
    GATHER_ALLIANCE_BETRAY = "gather_alliance_betray"
    GATHER_ALL_BETRAY = "gather_all_betray"

    # 值班事件
    DUTY_ASSIGNMENT = "duty_assignment" # ← 角色3用这个
    SHIFT_DISCUSS = "shift_discuss"
    SHIFT_VOLUNTEER = "shift_volunteer"
    SHIFT_VOTED = "shift_voted"

    # 投票事件
    VOTE_RESULT = "vote_result"        # ← 角色3用这个
    VOTE_EXILE = "vote_exile"
    VOTE_ESCAPE = "vote_escape"

    # 生存事件
    ELIMINATION = "elimination"        # ← 角色3用这个
    STARVE_DEATH = "starve_death"
    THIRST_DEATH = "thirst_death"
    SHIFT_DEATH = "shift_death"
    MASS_EXTINCTION = "mass_extinction"

    # 终局事件
    ESCAPE_WIN = "escape_win"
    ESCAPE_LOSE = "escape_lose"

    # 信息事件
    OVERHEARD = "overheard"            # ← 角色3用这个
    OVERHEAR = "overhear"
    RUMOR_SPREAD = "rumor_spread"

    # 基础动作
    TALK = "talk"
    MOVE = "move"
    INSPECT = "inspect"
    WAIT = "wait"
    FORM_TEAM = "form_team"

    # 游戏生命周期
    GAME_START = "game_start"
    DAY_START = "day_start"
    DAY_END = "day_end"
    GAME_OVER = "game_over"


# 角色3 要求的 8 个事件类型，用这个列表校验
ROLE3_EVENT_TYPES = [
    "trade_result",
    "promise",
    "breach",
    "overheard",
    "team_result",
    "duty_assignment",
    "vote_result",
    "elimination",
]


# ============================================================
# 八、5 天回合流程定义
# ============================================================

class DayPhase:
    """每天的子阶段"""
    MORNING_SETUP = "morning_setup"           # 晨间初始（结算昨日，宣布淘汰）
    PLAYER_NEGOTIATE = "player_negotiate"      # 玩家私聊谈判
    NPC_NEGOTIATE = "npc_negotiate"            # NPC 自主私聊
    GATHER_PHASE = "gather_phase"              # 迷雾搜集
    BONFIRE_DISCUSS = "bonfire_discuss"        # 篝火谈判（值班讨论）
    VOTE_PHASE = "vote_phase"                  # 投票流放
    NIGHT_SHIFT = "night_shift"                # 夜间值班
    NIGHT_SETTLE = "night_settle"              # 夜间结算
    