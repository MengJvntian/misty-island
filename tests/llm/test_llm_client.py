from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from game.llm import LLMConfig, LLMManager
from game.llm.downloader import ModelResourceConfig
from game.llm.llama_engine import LlamaCppEngine


class FakeEngine:
    def __init__(self):
        self.calls = []

    def chat(self, messages, *, json_mode=False, temperature=0.2):
        self.calls.append({
            "messages": messages,
            "json_mode": json_mode,
            "temperature": temperature,
        })
        return '{"ok":true}' if json_mode else "hello"


class FakeRuntime:
    def __init__(self):
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return "local reply"

    def status(self):
        return {"exists": True, "executable_path": "fake-llama-cli"}


class LLMClientTests(unittest.TestCase):
    def test_manager_preserves_generate_contract(self):
        engine = FakeEngine()
        client = LLMManager(LLMConfig(json_mode=True), engine=engine)

        result = client.generate("system", "user", json_mode=False, temperature=0.7)

        self.assertEqual(result, "hello")
        self.assertEqual(engine.calls[0]["messages"][0]["role"], "system")
        self.assertEqual(engine.calls[0]["messages"][1]["content"], "user")
        self.assertFalse(engine.calls[0]["json_mode"])
        self.assertEqual(engine.calls[0]["temperature"], 0.7)

    def test_existing_local_gguf_is_loaded_directly(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "existing.gguf"
            model_path.write_bytes(b"fake gguf")
            runtime = FakeRuntime()
            engine = LlamaCppEngine(
                model_config=ModelResourceConfig(
                    repo_id="repo/model",
                    filename="existing.gguf",
                    model_path=model_path,
                    local_dir=Path(directory),
                    min_size_bytes=1,
                ),
                runtime=runtime,
            )

            self.assertEqual(engine.chat([{"role": "user", "content": "hi"}]), "local reply")
            self.assertEqual(len(runtime.calls), 1)
            self.assertEqual(runtime.calls[0]["model_path"], model_path)

    def test_missing_local_model_requires_download_or_explicit_path(self):
        with tempfile.TemporaryDirectory() as directory:
            engine = LlamaCppEngine(
                model_config=ModelResourceConfig(
                    repo_id="repo/model",
                    filename="model.gguf",
                    local_dir=Path(directory),
                    min_size_bytes=1,
                ),
                runtime=FakeRuntime(),
            )
            engine.model_loader.ensure_model = lambda: (_ for _ in ()).throw(RuntimeError("model missing"))

            with self.assertRaises(RuntimeError):
                engine.chat([{"role": "user", "content": "hi"}])

    def test_single_existing_gguf_in_model_dir_is_auto_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "already-here.gguf"
            existing.write_bytes(b"fake gguf")
            runtime = FakeRuntime()
            engine = LlamaCppEngine(
                model_config=ModelResourceConfig(
                    repo_id="repo/model",
                    filename="configured-missing.gguf",
                    local_dir=Path(directory),
                    min_size_bytes=1,
                ),
                runtime=runtime,
            )

            self.assertEqual(engine.chat([{"role": "user", "content": "hi"}]), "local reply")
            self.assertEqual(runtime.calls[0]["model_path"], existing)


if __name__ == "__main__":
    unittest.main()
