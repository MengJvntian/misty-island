from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from game.llm import MemoryStore, Role3Planner
from game.llm.prompt import build_user_prompt


class FakeClient:
    def __init__(self, response: str):
        self.response = response

    def generate(self, system_prompt: str, user_prompt: str, *, json_mode: bool | None = None, temperature: float | None = None) -> str:
        return self.response


def request() -> dict:
    return {
        "agent_id": "npc_guard",
        "persona": {"name": "Guard"},
        "state": {"location_id": "square"},
        "active_goal": {"goal_id": "survive_day", "description": "Find water"},
        "world_context": {
            "location_id": "square",
            "nearby_entities": ["npc_trader"],
            "available_actions": ["talk", "move", "inspect", "wait"],
            "reachable_locations": ["fog"],
            "interactable_targets": ["water-cache"],
            "world_facts": {"day": 1},
        },
    }


class Role3PlannerTests(unittest.TestCase):
    def test_memory_retrieval_prioritizes_relevant_important_records(self):
        memory = MemoryStore()
        memory.add("npc_guard", "Trader broke a water promise.", tags=["breach", "fresh-water"], importance=9, timestamp=10)
        memory.add("npc_guard", "A quiet night passed.", tags=["idle"], importance=1, timestamp=11)
        result = memory.retrieve("npc_guard", "water promise", top_k=1, now=12)
        self.assertEqual(result[0].tags, ("breach", "fresh-water"))

    def test_valid_llm_plan_is_returned(self):
        raw = '{"agent_id":"npc_guard","goal_id":"survive_day","steps":[{"action":"talk","target_id":"npc_trader","purpose":"Trade","parameters":{}}]}'
        planner = Role3Planner(MemoryStore(), FakeClient(raw))
        result = planner.generate_with_llm(request())
        self.assertEqual(result["planner_type"], "llm")
        self.assertEqual(result["steps"][0]["action"], "talk")

    def test_invalid_output_uses_safe_fallback(self):
        raw = '{"agent_id":"npc_guard","goal_id":"survive_day","steps":[{"action":"move","target_id":"invented-place"}]}'
        planner = Role3Planner(MemoryStore(), FakeClient(raw))
        result = planner.generate_with_llm(request())
        self.assertEqual(result["planner_type"], "fallback")
        self.assertEqual(result["steps"][0]["action"], "wait")

    def test_mismatched_goal_uses_safe_fallback(self):
        raw = '{"agent_id":"npc_guard","goal_id":"other_goal","steps":[{"action":"wait","target_id":null}]}'
        planner = Role3Planner(MemoryStore(), FakeClient(raw))
        result = planner.generate_with_llm(request())
        self.assertEqual(result["planner_type"], "fallback")

    def test_prompt_strips_other_agents_private_inventory(self):
        unsafe_request = request()
        unsafe_request["world_context"]["world_facts"] = {
            "own_inventory": {"food": 1},
            "inventories": {"npc_trader": {"food": 99}},
            "private_inventories": {"npc_trader": {"fresh-water": 99}},
        }
        prompt = build_user_prompt(unsafe_request, [])
        self.assertIn("own_inventory", prompt)
        self.assertNotIn("private_inventories", prompt)
        self.assertNotIn("fresh-water", prompt)
        self.assertNotIn("99", prompt)

    def test_fallback_uses_valid_inspect_when_wait_is_unavailable(self):
        unsafe_request = request()
        unsafe_request["world_context"]["available_actions"] = ["inspect"]
        raw = "not json"
        planner = Role3Planner(MemoryStore(), FakeClient(raw))
        result = planner.generate_with_llm(unsafe_request)
        self.assertEqual(result["steps"][0]["action"], "inspect")
        self.assertEqual(result["steps"][0]["target_id"], "water-cache")

    def test_future_action_guidance_is_added_only_when_action_is_available(self):
        future_request = request()
        future_request["world_context"]["available_actions"].append("propose_trade")
        prompt = build_user_prompt(future_request, [])
        self.assertIn("offer and request", prompt)

    def test_json_fence_prose_and_trailing_comma_are_repaired(self):
        raw = '''模型计划如下：
```json
{"agent_id":"npc_guard","goal_id":"survive_day","steps":[
{"action":"wait","target_id":null,"purpose":"Observe","parameters":{},}
],"planner_type":"llm","reasoning_summary":"Safe",}
```'''
        planner = Role3Planner(MemoryStore(), FakeClient(raw))
        result = planner.generate_with_llm(request())
        self.assertEqual(result["planner_type"], "llm")
        self.assertEqual(result["steps"][0]["action"], "wait")

    def test_complex_action_with_out_of_scope_target_falls_back(self):
        unsafe_request = request()
        unsafe_request["world_context"]["available_actions"].append("propose_trade")
        raw = '''{
          "agent_id":"npc_guard",
          "goal_id":"survive_day",
          "steps":[{
            "action":"propose_trade",
            "target_id":"npc_invented",
            "purpose":"Offer food",
            "parameters":{"offer":{"food":1},"request":{"fresh-water":1}}
          }]
        }'''
        planner = Role3Planner(MemoryStore(), FakeClient(raw))
        result = planner.generate_with_llm(unsafe_request)
        self.assertEqual(result["planner_type"], "fallback")

    def test_planner_logs_redact_secrets(self):
        secret = "sk-demo-secret-123456"
        raw = f"not json; api_key={secret}"
        planner = Role3Planner(MemoryStore(), FakeClient(raw))
        planner.generate_with_llm(request())
        self.assertNotIn(secret, planner.logs[0].raw_response)
        self.assertIn("response redacted", planner.logs[0].raw_response)


if __name__ == "__main__":
    unittest.main()
