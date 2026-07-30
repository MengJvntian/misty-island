from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.action_specs import build_available_action_specs


class ActionContractConsistencyTests(unittest.TestCase):
    def test_extended_action_schema_matches_role3_contract(self) -> None:
        actions = [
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
        specs = build_available_action_specs(actions)

        self.assertEqual(set(specs), set(actions))
        self.assertEqual(
            specs["propose_trade"]["required_parameters"],
            {"offer": "dict", "request": "dict"},
        )
        self.assertEqual(
            specs["accept_trade"]["required_parameters"],
            {"trade_id": "str", "give": "dict", "receive": "dict"},
        )
        self.assertEqual(
            specs["promise"]["required_parameters"],
            {"promise_id": "str", "content": "str"},
        )
        self.assertEqual(
            specs["assign_duty"]["target_scope"],
            "runtime",
        )
        self.assertEqual(
            specs["listen_in"]["optional_parameters"],
            {"participants": "list"},
        )


if __name__ == "__main__":
    unittest.main()
