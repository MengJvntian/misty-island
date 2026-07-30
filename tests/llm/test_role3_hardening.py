from io import StringIO
import json
import logging
import os
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from game.llm import LLMConfig, LLMManager, MemoryStore, Role3Planner
from game.llm.prompt import build_user_prompt


class FakeClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error

    def generate(self, system_prompt: str, user_prompt: str, *, json_mode: bool | None = None, temperature: float | None = None) -> str:
        if self.error:
            raise self.error
        return self.response


def complex_request() -> dict:
    return {
        "agent_id": "npc_guard",
        "persona": {"name": "Guard"},
        "state": {"location_id": "camp"},
        "active_goal": {
            "goal_id": "secure_water",
            "description": "Secure water with npc_trader",
            "allowed_target_ids": ["npc_trader"],
        },
        "world_context": {
            "location_id": "camp",
            "nearby_entities": ["npc_trader", "npc_scout"],
            "available_actions": [
                "propose_trade", "promise", "form_team", "assign_duty",
                "vote_exile", "listen_in", "wait",
            ],
            "reachable_locations": ["shore"],
            "interactable_targets": ["conversation_7"],
            "action_targets": {
                "propose_trade": ["npc_trader"],
                "promise": ["npc_trader"],
                "form_team": ["npc_trader"],
                "assign_duty": ["npc_trader"],
                "vote_exile": ["npc_trader"],
                "listen_in": ["conversation_7"],
                "wait": [None],
            },
            "world_facts": {
                "own_inventory": {"food": 2},
                "known_resources": ["food", "water"],
            },
        },
        "available_action_specs": {
            "propose_trade": {
                "target_scope": "nearby",
                "required_parameters": {"offer": "dict", "request": "dict"},
                "optional_parameters": {"trade_id": "str", "message": "str"},
            },
            "promise": {
                "target_scope": "nearby",
                "required_parameters": {
                    "promise_id": "str",
                    "content": "str",
                },
                "optional_parameters": {
                    "deadline": "str",
                    "conditions": "dict",
                },
            },
            "form_team": {
                "target_scope": "nearby",
                "required_parameters": {"team_id": "str"},
            },
            "assign_duty": {
                "target_scope": "runtime",
                "required_parameters": {"duty": "str"},
            },
            "vote_exile": {
                "target_scope": "runtime",
                "required_parameters": {"round_id": "str"},
            },
            "listen_in": {
                "target_scope": "runtime",
                "required_parameters": {"conversation_id": "str"},
            },
            "wait": {
                "target_scope": "none",
                "required_parameters": {},
            },
        },
    }


class Role3HardeningTests(unittest.TestCase):
    def test_prompt_contains_explicit_gameplay_rules_and_current_scope(self):
        prompt = build_user_prompt(complex_request(), [])
        for text in (
            "propose_trade", "promise", "form_team", "choose_betray",
            "assign_duty", "vote_exile", "listen_in",
        ):
            # Only currently available action guidance is emitted; hard rules still
            # name betrayal in the system prompt, while this payload scopes its list.
            if text != "choose_betray":
                self.assertIn(text, prompt)
        payload = json.loads(prompt)
        self.assertEqual(
            payload["current_scope"]["action_target_ids"]["propose_trade"],
            ["npc_trader"],
        )
        self.assertEqual(
            payload["current_scope"]["goal_target_ids"],
            ["npc_trader"],
        )
        self.assertIn("propose_trade", payload["action_examples"])
        self.assertEqual(
            payload["action_examples"]["propose_trade"]["offer"],
            {"<owned_resource>": 1},
        )

    def test_accept_trade_requires_give_and_receive_and_checks_inventory(self):
        req = complex_request()
        req["world_context"]["available_actions"] = ["accept_trade", "wait"]
        req["world_context"]["action_targets"] = {
            "accept_trade": ["npc_trader"],
            "wait": [None],
        }
        req["available_action_specs"] = {
            "accept_trade": {
                "target_scope": "nearby",
                "required_parameters": {
                    "trade_id": "str",
                    "give": "dict",
                    "receive": "dict",
                },
            },
            "wait": {"target_scope": "none", "required_parameters": {}},
        }

        missing_receive = json.dumps({
            "agent_id": "npc_guard",
            "goal_id": "secure_water",
            "steps": [{
                "action": "accept_trade",
                "target_id": "npc_trader",
                "purpose": "Accept the visible trade.",
                "parameters": {
                    "trade_id": "trade_1",
                    "give": {"food": 1},
                },
            }],
        })
        result = Role3Planner(
            MemoryStore(), FakeClient(missing_receive)
        ).generate_with_llm(req)
        self.assertEqual(result["planner_type"], "fallback")

        excessive_give = json.dumps({
            "agent_id": "npc_guard",
            "goal_id": "secure_water",
            "steps": [{
                "action": "accept_trade",
                "target_id": "npc_trader",
                "purpose": "Accept the visible trade.",
                "parameters": {
                    "trade_id": "trade_1",
                    "give": {"food": 99},
                    "receive": {"water": 1},
                },
            }],
        })
        result = Role3Planner(
            MemoryStore(), FakeClient(excessive_give)
        ).generate_with_llm(req)
        self.assertEqual(result["planner_type"], "fallback")

    def test_team_and_team_size_must_match(self):
        req = complex_request()
        req["world_context"]["available_actions"] = [
            "choose_cooperate", "wait",
        ]
        req["world_context"]["action_targets"] = {
            "choose_cooperate": ["npc_trader"],
            "wait": [None],
        }
        req["available_action_specs"] = {
            "choose_cooperate": {
                "target_scope": "nearby",
                "required_parameters": {"interaction_id": "str"},
                "optional_parameters": {"team": "list", "team_size": "int"},
            },
            "wait": {"target_scope": "none", "required_parameters": {}},
        }
        raw = json.dumps({
            "agent_id": "npc_guard",
            "goal_id": "secure_water",
            "steps": [{
                "action": "choose_cooperate",
                "target_id": "npc_trader",
                "purpose": "Choose cooperation for the next gathering.",
                "parameters": {
                    "interaction_id": "interaction_1",
                    "team": ["npc_guard", "npc_trader"],
                    "team_size": 3,
                },
            }],
        })
        result = Role3Planner(
            MemoryStore(), FakeClient(raw)
        ).generate_with_llm(req)
        self.assertEqual(result["planner_type"], "fallback")

    def test_nested_private_inventory_is_removed_from_prompt(self):
        req = complex_request()
        req["world_context"]["nearby_entities"] = [{
            "agent_id": "npc_trader",
            "inventory": {"secret_water": 99},
            "hidden_goal": "betray guard",
        }]
        prompt = build_user_prompt(req, [])
        self.assertNotIn("secret_water", prompt)
        self.assertNotIn("betray guard", prompt)
        self.assertNotIn('"inventory"', prompt)

    def test_valid_trade_plan_passes(self):
        req = complex_request()
        raw = json.dumps({
            "agent_id": "npc_guard",
            "goal_id": "secure_water",
            "steps": [{
                "action": "propose_trade",
                "target_id": "npc_trader",
                "purpose": "Offer a future exchange for water.",
                "parameters": {
                    "offer": {"food": 1},
                    "request": {"water": 1},
                },
            }],
        })
        result = Role3Planner(MemoryStore(), FakeClient(raw)).generate_with_llm(req)
        self.assertEqual(result["planner_type"], "llm")

    def test_missing_required_action_parameter_falls_back(self):
        req = complex_request()
        raw = json.dumps({
            "agent_id": "npc_guard",
            "goal_id": "secure_water",
            "steps": [{
                "action": "promise",
                "target_id": "npc_trader",
                "purpose": "Make a future promise.",
                "parameters": {"promise_id": "promise_1"},
            }],
        })
        result = Role3Planner(MemoryStore(), FakeClient(raw)).generate_with_llm(req)
        self.assertEqual(result["planner_type"], "fallback")

    def test_out_of_scope_target_falls_back(self):
        req = complex_request()
        raw = json.dumps({
            "agent_id": "npc_guard",
            "goal_id": "secure_water",
            "steps": [{
                "action": "promise",
                "target_id": "npc_scout",
                "purpose": "Make a future promise.",
                "parameters": {
                    "promise_id": "promise_1",
                    "content": "stand watch",
                },
            }],
        })
        result = Role3Planner(MemoryStore(), FakeClient(raw)).generate_with_llm(req)
        self.assertEqual(result["planner_type"], "fallback")

    def test_completion_claim_falls_back(self):
        req = complex_request()
        raw = json.dumps({
            "agent_id": "npc_guard",
            "goal_id": "secure_water",
            "steps": [{
                "action": "promise",
                "target_id": "npc_trader",
                "purpose": "承诺已履行",
                "parameters": {
                    "promise_id": "promise_1",
                    "content": "stand watch",
                },
            }],
        }, ensure_ascii=False)
        result = Role3Planner(MemoryStore(), FakeClient(raw)).generate_with_llm(req)
        self.assertEqual(result["planner_type"], "fallback")

    def test_trailing_comma_json_is_repaired(self):
        req = complex_request()
        raw = """
        ```json
        {"agent_id":"npc_guard","goal_id":"secure_water","steps":[
          {"action":"wait","target_id":null,"purpose":"Wait safely.","parameters":{}},
        ],}
        ```
        """
        result = Role3Planner(MemoryStore(), FakeClient(raw)).generate_with_llm(req)
        self.assertEqual(result["planner_type"], "llm")

    def test_irreparable_json_uses_fallback(self):
        planner = Role3Planner(MemoryStore(), FakeClient("not-json"))
        result = planner.generate_with_llm(complex_request())
        self.assertEqual(result["planner_type"], "fallback")
        self.assertTrue(planner.logs[-1].used_fallback)

    def test_model_timeout_uses_fallback_and_log_is_redacted(self):
        planner = Role3Planner(
            MemoryStore(),
            FakeClient(error=TimeoutError("Bearer super-secret-token")),
        )
        result = planner.generate_with_llm(complex_request())
        self.assertEqual(result["planner_type"], "fallback")
        log = planner.logs[-1]
        self.assertNotIn("super-secret-token", log.error)
        self.assertEqual(log.raw_response, "")

    def test_all_required_event_types_receive_exact_tags(self):
        store = MemoryStore()
        event_types = (
            "trade_result", "promise", "breach", "overheard",
            "team_result", "duty_assignment", "vote_result", "elimination",
        )
        for index, event_type in enumerate(event_types):
            record = store.add_event("npc_a", {
                "type": event_type,
                "description": f"event {event_type}",
                "timestamp": index,
            })
            self.assertIn(event_type, record.tags)

    def test_overheard_memory_is_written_only_to_listener(self):
        store = MemoryStore()
        planner = Role3Planner(store, FakeClient("{}"))
        recipients = planner.record_event({
            "type": "overheard",
            "description": "A private conversation mentioned the hidden cache.",
            "participants": ["npc_a", "npc_b"],
            "payload": {
                "listener_id": "npc_listener",
                "speaker_ids": ["npc_a", "npc_b"],
                "private_text": "hidden cache",
            },
        }, ["npc_a", "npc_b", "npc_listener", "npc_other"])
        self.assertEqual(recipients, ["npc_listener"])
        self.assertEqual(len(store.list_for_agent("npc_listener")), 1)
        self.assertEqual(store.list_for_agent("npc_a"), [])
        self.assertEqual(store.list_for_agent("npc_b"), [])
        self.assertEqual(store.list_for_agent("npc_other"), [])

    def test_overheard_without_listener_is_not_broadcast(self):
        store = MemoryStore()
        planner = Role3Planner(store, FakeClient("{}"))
        recipients = planner.record_event(
            {"type": "overheard", "description": "private"},
            ["npc_a", "npc_b"],
        )
        self.assertEqual(recipients, [])
        self.assertEqual(store.list_for_agent("npc_a"), [])

    def test_role1_v3_overheard_uses_actor_as_listener_only(self):
        store = MemoryStore()
        planner = Role3Planner(store, FakeClient("{}"))
        recipients = planner.record_event({
            "event_type": "overheard",
            "actor_id": "npc_listener",
            "target_id": "npc_speaker",
            "description": "Role1 v3 canonical overheard event.",
            "payload": {
                "affected_agent_ids": ["npc_listener", "npc_speaker"],
            },
        }, ["npc_listener", "npc_speaker"])
        self.assertEqual(recipients, ["npc_listener"])
        self.assertEqual(len(store.list_for_agent("npc_listener")), 1)
        self.assertEqual(store.list_for_agent("npc_speaker"), [])

    def test_event_recipient_never_exceeds_caller_visibility_boundary(self):
        store = MemoryStore()
        planner = Role3Planner(store, FakeClient("{}"))
        recipients = planner.record_event({
            "type": "overheard",
            "payload": {
                "listener_id": "npc_listener",
                "speaker_ids": ["npc_a"],
                "content": "secret",
            },
        }, ["npc_a"])
        self.assertEqual(recipients, [])
        self.assertEqual(store.list_for_agent("npc_listener"), [])


class LLMClientTests(unittest.TestCase):
    def test_config_is_loaded_from_environment(self):
        env = {
            "LLM_REPO_ID": "repo/test",
            "LLM_FILENAME": "test.gguf",
            "LLM_MODEL_PATH": "models/test.gguf",
            "LLM_N_CTX": "2048",
            "LLM_MAX_TOKENS": "256",
            "LLM_MAX_CONCURRENCY": "2",
        }
        with patch.dict(os.environ, env, clear=True):
            config = LLMConfig.from_env()
        self.assertEqual(config.repo_id, "repo/test")
        self.assertEqual(config.filename, "test.gguf")
        self.assertEqual(config.model_path, Path(__file__).resolve().parents[2] / "models" / "test.gguf")
        self.assertEqual(config.n_ctx, 2048)
        self.assertEqual(config.max_tokens, 256)
        self.assertEqual(config.max_concurrency, 2)

    def test_config_can_load_allowlisted_values_from_project_env(self):
        env_text = "\n".join([
            "LLM_REPO_ID=repo/from-file",
            'LLM_FILENAME="local.gguf"',
            "LLM_MODEL_PATH=models/local.gguf",
            "OPENAI_API_KEY=must-not-load",
            "UNRELATED_SECRET=must-not-load",
        ])
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(env_text, encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                from game.llm.llm_client import _load_project_env

                _load_project_env(env_path)
                config = LLMConfig.from_env()
                self.assertNotIn("UNRELATED_SECRET", os.environ)
                self.assertNotIn("OPENAI_API_KEY", os.environ)
        self.assertEqual(config.repo_id, "repo/from-file")
        self.assertEqual(config.filename, "local.gguf")
        self.assertEqual(config.model_path, Path(__file__).resolve().parents[2] / "models" / "local.gguf")

    def test_process_environment_takes_priority_over_project_env(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "LLM_FILENAME=file-model.gguf\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"LLM_FILENAME": "process-model.gguf"},
                clear=True,
            ):
                from game.llm.llm_client import _load_project_env

                _load_project_env(env_path)
                self.assertEqual(
                    os.environ["LLM_FILENAME"],
                    "process-model.gguf",
                )

    def test_client_does_not_log_prompt_text(self):
        stream = StringIO()
        logger = logging.getLogger("role3-test")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.StreamHandler(stream))
        class Engine:
            def chat(self, messages, *, json_mode=False, temperature=0.2):
                return "{}"
        client = LLMManager(
            LLMConfig(),
            engine=Engine(),
            logger=logger,
        )
        self.assertEqual(client.generate("system", "user"), "{}")
        self.assertNotIn("system", stream.getvalue())
        self.assertNotIn("user", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
