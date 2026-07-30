import json
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
from game.agents import Plan, PlanStep, PlanValidator, WorldContext
from game.agents.action_specs import build_available_action_specs
from game.llm import MemoryStore, Role3Planner


class FakeClient:
    def __init__(self, response: dict):
        self.response = response

    def generate(self, system_prompt: str, user_prompt: str, *, json_mode: bool | None = None, temperature: float | None = None) -> str:
        return json.dumps(self.response, ensure_ascii=False)


ACTION_PARAMETERS = {
    "propose_trade": {
        "offer": {"food": 1},
        "request": {"water": 1},
    },
    "accept_trade": {
        "trade_id": "trade_1",
        "give": {"food": 1},
        "receive": {"water": 1},
    },
    "reject_trade": {"trade_id": "trade_1", "reason": "资源不足"},
    "promise": {
        "promise_id": "promise_1",
        "content": "今晚参与值班",
        "deadline": "night",
    },
    "form_team": {
        "team_id": "team_1",
        "objective": "调查仓库",
        "members": ["npc_agent", "npc_target"],
    },
    "choose_cooperate": {
        "interaction_id": "interaction_1",
        "team": ["npc_agent", "npc_target"],
        "team_size": 2,
    },
    "choose_betray": {
        "interaction_id": "interaction_1",
        "team": ["npc_agent", "npc_target"],
        "team_size": 2,
    },
    "assign_duty": {"duty": "night_watch", "shift": "night"},
    "vote_exile": {"round_id": "day_3_vote", "reason": "行为可疑"},
    "listen_in": {
        "conversation_id": "conversation_1",
        "participants": ["npc_target"],
    },
}


class Role2ContractCompatibilityTests(unittest.TestCase):
    def test_all_extended_actions_pass_role2_validator(self):
        for action, parameters in ACTION_PARAMETERS.items():
            with self.subTest(action=action):
                world = WorldContext(
                    agent_id="npc_agent",
                    location_id="camp",
                    nearby_entities=["npc_target"],
                    available_actions=[action, "wait"],
                    reachable_locations=["shore"],
                    interactable_targets=["npc_target"],
                    world_facts={
                        "own_inventory": {"food": 2},
                        "known_resources": ["food", "water"],
                    },
                )
                request = {
                    "agent_id": "npc_agent",
                    "persona": {"name": "Agent"},
                    "state": {"location_id": "camp"},
                    "active_goal": {
                        "goal_id": "survive",
                        "description": "在当前规则内生存",
                    },
                    "world_context": world.to_dict(),
                    "available_action_specs": build_available_action_specs(
                        world.available_actions
                    ),
                }
                response = {
                    "agent_id": "npc_agent",
                    "goal_id": "survive",
                    "steps": [{
                        "action": action,
                        "target_id": "npc_target",
                        "purpose": f"准备执行 {action}",
                        "parameters": parameters,
                    }],
                    "planner_type": "llm",
                    "reasoning_summary": "仅依据当前可见信息生成意图。",
                }
                result = Role3Planner(
                    MemoryStore(),
                    FakeClient(response),
                ).generate_with_llm(request)

                self.assertEqual(
                    result["planner_type"],
                    "llm",
                    f"{action} unexpectedly fell back: {result}",
                )
                plan = Plan(
                    agent_id=result["agent_id"],
                    goal_id=result["goal_id"],
                    steps=[PlanStep(**step) for step in result["steps"]],
                    planner_type=result["planner_type"],
                    reasoning_summary=result["reasoning_summary"],
                )
                validation = PlanValidator().validate(plan, world)
                self.assertTrue(validation.is_valid, validation.errors)


if __name__ == "__main__":
    unittest.main()
