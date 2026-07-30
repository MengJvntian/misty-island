import json
from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROLE3_ROOT = PROJECT_ROOT / "data"
from game.agents.action_specs import build_available_action_specs
from game.world.unified_api import WorldAPI


EXTENDED_ACTIONS = [
    "propose_trade",
    "accept_trade",
    "reject_trade",
    "promise",
    "form_team",
    "choose_cooperate",
    "choose_betray",
    "assign_duty",
    "vote_exile",
    "listen_in",
]


class V2ContractTests(unittest.TestCase):
    def test_role3_action_contract_matches_role2_specs(self):
        contract = self._load("contracts/role3-v2-contract.json")
        role2_specs = build_available_action_specs(EXTENDED_ACTIONS)
        for action in EXTENDED_ACTIONS:
            with self.subTest(action=action):
                self.assertEqual(
                    contract["actions"][action]["required"],
                    role2_specs[action]["required_parameters"],
                )
                self.assertEqual(
                    contract["actions"][action]["optional"],
                    role2_specs[action]["optional_parameters"],
                )

    def test_world_seed_uses_v2_ids_and_canonical_resources(self):
        seed = self._load("templates/mist-island.world.seed.json")
        contract = self._load("contracts/role3-v2-contract.json")
        self.assertEqual(
            {location["id"] for location in seed["locations"]},
            set(contract["location_ids"]),
        )
        self.assertEqual(
            {resource["id"] for resource in seed["resources"]},
            set(contract["resources"]["canonical"]),
        )
        serialized = json.dumps(seed, ensure_ascii=False)
        self.assertNotIn("fresh-water", serialized)

    def test_event_schema_uses_role1_v2_canonical_fields(self):
        schema = self._load("contracts/event.schema.json")
        template = self._load("templates/event.template.json")
        required = set(schema["required"])
        self.assertTrue(required.issubset(template))
        self.assertEqual(
            set(template["payload"]["affected_agent_ids"]),
            {"npc_doctor", "npc_mayor"},
        )

    def test_role1_runtime_event_fits_role3_event_schema_fields(self):
        schema = self._load("contracts/event.schema.json")
        api = WorldAPI()
        api.init_game(["npc_doctor"])
        event = api.do_wait("npc_doctor").event
        self.assertTrue(set(schema["required"]).issubset(event))
        self.assertTrue(set(event).issubset(schema["properties"]))
        self.assertIn(
            event["location_id"],
            schema["properties"]["location_id"]["enum"],
        )

    def test_plan_schema_requires_complete_step_shape(self):
        schema = self._load("contracts/role2-plan.schema.json")
        step_required = set(
            schema["properties"]["steps"]["items"]["required"]
        )
        self.assertEqual(
            step_required,
            {"action", "target_id", "purpose", "parameters"},
        )

    @staticmethod
    def _load(relative_path: str):
        return json.loads(
            (ROLE3_ROOT / relative_path).read_text(encoding="utf-8")
        )


if __name__ == "__main__":
    unittest.main()
