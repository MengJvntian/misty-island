from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from game.agents.loaders import load_agent_configs, load_world_contexts
from game.server import GameService, SafeFallbackClient
from game.world.game_config import VALID_LOCATIONS
from game.world.npc_profiles import load_npc_profiles, npc_display_name


LEGACY_MARKERS = ("小镇", "仓库", "诊所", "酒馆", "镇政府", "clinic", "tavern", "town_hall", "warehouse")


class NpcConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.profiles = load_npc_profiles()

    def test_runtime_agent_configs_are_uniquely_mapped_to_authoritative_profiles(self) -> None:
        configs = load_agent_configs(ROOT / "data" / "agents")
        agent_ids = [config.persona.agent_id for config in configs]
        self.assertEqual(len(agent_ids), len(set(agent_ids)))
        self.assertTrue(set(agent_ids).issubset(self.profiles))
        self.assertNotIn("player", agent_ids)
        for config in configs:
            profile = self.profiles[config.persona.agent_id]
            self.assertEqual(config.persona.name, npc_display_name(profile))
            self.assertEqual(config.persona.role, profile["role"])
            self.assertEqual(config.persona.background, profile["backstory"])
            self.assertEqual(config.initial_state.location_id, profile["living_area"])

    def test_runtime_contexts_use_authoritative_ids_and_legal_locations(self) -> None:
        contexts = load_world_contexts(ROOT / "data" / "world_contexts")
        self.assertEqual(set(contexts), {"npc_doctor", "npc_mayor", "npc_witness"})
        for npc_id, context in contexts.items():
            self.assertIn(npc_id, self.profiles)
            self.assertEqual(context.location_id, self.profiles[npc_id]["living_area"])
            self.assertIn(context.location_id, VALID_LOCATIONS)

    def test_runtime_data_contains_no_legacy_town_world_markers(self) -> None:
        runtime_files = [
            ROOT / "game" / "world" / "npc_data.json",
            *(ROOT / "data" / "agents").glob("*.json"),
            *(ROOT / "data" / "world_contexts").glob("*.json"),
        ]
        for path in runtime_files:
            text = path.read_text(encoding="utf-8")
            self.assertFalse(
                any(marker in text for marker in LEGACY_MARKERS),
                f"legacy world marker found in runtime file: {path}",
            )
            json.loads(text)

    def test_service_state_reset_and_snapshot_rebind_static_profiles(self) -> None:
        service = GameService(SafeFallbackClient())
        initial = service.reset_game()
        self._assert_state_profiles(initial)
        doctor = self.profiles["npc_doctor"]
        self.assertEqual(service.adapter.integrated.system.get_persona("npc_doctor").name, npc_display_name(doctor))
        service.world_api.set_position("npc_doctor", 0, 0, "fog")
        with tempfile.TemporaryDirectory() as directory:
            service.snapshot_path = Path(directory) / "game.json"
            service.save_snapshot()
            payload = json.loads(service.snapshot_path.read_text(encoding="utf-8"))
            payload["role2"]["agents"]["npc_doctor"]["persona"]["name"] = "林默"
            service.snapshot_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            restored = GameService(SafeFallbackClient())
            restored.snapshot_path = service.snapshot_path
            restored.load_snapshot()
            self.assertEqual(restored.world_api.get_position("npc_doctor")["location_id"], "fog")
            self.assertEqual(restored.adapter.integrated.system.get_persona("npc_doctor").name, npc_display_name(doctor))
            self._assert_state_profiles(restored.public_state())

    def test_chat_event_history_memory_and_prompt_use_one_authoritative_identity(self) -> None:
        service = GameService(SafeFallbackClient())
        service.reset_game()
        npc_id = "npc_doctor"
        profile = self.profiles[npc_id]
        result = service.chat_talk(npc_id, "请介绍一下你的处境。")
        event = service.adapter.event_bus.history("game_event.handled")[-1].payload["event"]
        history = service.chat_history(kind="player_npc", npc_id=npc_id)[-1]
        memory = service.adapter.integrated.planner.memory.list_for_agent(npc_id)[-1]
        self.assertEqual(result["npc_name"], npc_display_name(profile))
        self.assertEqual(history["npc_name"], npc_display_name(profile))
        self.assertEqual(event["actor_id"], npc_id)
        self.assertEqual(memory.agent_id, npc_id)
        self.assertEqual(result["reply"], history["npc_reply"])
        self.assertEqual(result["reply"], event["payload"]["reply"])
        self.assertEqual(result["reply"], memory.metadata["reply"])

    def _assert_state_profiles(self, state: dict[str, object]) -> None:
        characters = {character["id"]: character for character in state["characters"] if character["id"] != "player"}
        self.assertEqual(set(characters), set(self.profiles))
        for npc_id, profile in self.profiles.items():
            character = characters[npc_id]
            self.assertEqual(character["name"], npc_display_name(profile))
            self.assertEqual(character["role"], profile["role"])
            self.assertIn(character["position"]["location_id"], VALID_LOCATIONS)


if __name__ == "__main__":
    unittest.main()
