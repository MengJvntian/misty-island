"""llama.cpp executable engine for local GGUF inference."""

from __future__ import annotations

import logging
from threading import BoundedSemaphore
from time import monotonic
from typing import Any

from .downloader import ModelLoader, ModelResourceConfig
from .runtime import LlamaCppRuntime, LlamaCppRuntimeConfig, messages_to_prompt


class LlamaCppEngine:
    """Chat engine backed by a bundled llama.cpp runtime executable."""

    def __init__(
        self,
        *,
        model_config: ModelResourceConfig,
        runtime_config: LlamaCppRuntimeConfig | None = None,
        n_ctx: int = 4096,
        n_threads: int | None = None,
        n_gpu_layers: int = 0,
        max_tokens: int = 512,
        chat_format: str | None = None,
        max_concurrency: int = 1,
        timeout_seconds: int = 30,
        logger: logging.Logger | None = None,
        runtime: LlamaCppRuntime | None = None,
    ) -> None:
        del chat_format  # llama-cli applies the model's embedded/default template.
        self.model_config = model_config
        self.model_loader = ModelLoader(model_config)
        self.runtime = runtime or LlamaCppRuntime(runtime_config)
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.n_gpu_layers = n_gpu_layers
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._logger = logger or logging.getLogger("game.llm")
        self._gate = BoundedSemaphore(max(1, max_concurrency))

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        timeout_seconds: float | None = None,
        max_tokens: int | None = None,
        grammar: str | None = None,
    ) -> str:
        deadline = monotonic() + min(self.timeout_seconds, timeout_seconds or self.timeout_seconds)
        if not self._gate.acquire(timeout=max(0, deadline - monotonic())):
            raise TimeoutError("Local model queue timed out")
        try:
            model_path = self.model_loader.ensure_model()
            self._logger.info("Running llama.cpp model=%s", model_path)
            format_options = {"grammar": grammar} if grammar else {}
            return self.runtime.chat(
                model_path=model_path,
                messages=messages,
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                n_gpu_layers=self.n_gpu_layers,
                max_tokens=min(self.max_tokens, max_tokens or self.max_tokens),
                temperature=temperature,
                json_mode=json_mode,
                timeout_seconds=max(0.01, deadline - monotonic()),
                **format_options,
            )
        finally:
            self._gate.release()

    def status(self) -> dict[str, Any]:
        return {
            "runtime": self.runtime.status(),
            "model_candidates": [str(item) for item in self.model_loader.find_candidates()],
        }

    def start_server(self) -> None:
        model_path = self.model_loader.ensure_model()
        self.runtime.ensure_server(
            model_path=model_path,
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=self.n_gpu_layers,
        )


__all__ = ["LlamaCppEngine", "messages_to_prompt"]
