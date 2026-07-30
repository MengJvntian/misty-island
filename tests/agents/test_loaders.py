from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.loaders import load_agent_config


class LoaderTests(unittest.TestCase):
    def test_load_complete_agent_config(self) -> None:
        config = load_agent_config(
            PROJECT_ROOT / "data" / "agents" / "doctor.json"
        )

        self.assertEqual(config.persona.agent_id, "npc_doctor")
        self.assertEqual(config.persona.name, "林霜")
        self.assertEqual(config.persona.role, "前军医")
        self.assertEqual(config.initial_state.location_id, "residential")
        self.assertEqual(len(config.goals), 1)
        self.assertIn("player", config.initial_state.relationships)


if __name__ == "__main__":
    unittest.main()
