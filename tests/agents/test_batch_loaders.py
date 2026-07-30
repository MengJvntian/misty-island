from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from game.agents.loaders import (
    load_agent_configs,
    load_events,
    load_world_contexts,
)


class BatchLoaderTests(unittest.TestCase):
    def test_batch_loaders(self) -> None:
        configs = load_agent_configs(
            PROJECT_ROOT / "data" / "agents"
        )
        contexts = load_world_contexts(
            PROJECT_ROOT / "data" / "world_contexts"
        )
        events = load_events(
            PROJECT_ROOT / "data" / "mock_events_multi.json"
        )

        self.assertEqual(len(configs), 3)
        self.assertEqual(len(contexts), 3)
        self.assertEqual(len(events), 3)


if __name__ == "__main__":
    unittest.main()
