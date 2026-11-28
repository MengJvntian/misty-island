"""Unified local LLM manager.

Game code should depend on ``LLMManager.generate`` / ``chat`` only.  The
manager owns model/runtime configuration and delegates inference to bundled
llama.cpp executable runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Protocol
import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .downloader import DEFAULT_MODEL_CONFIG, ModelResourceConfig, model_status
from .llama_engine import LlamaCppEngine
from .runtime import LlamaCppRuntimeConfig


PROJECT_ENV_KEYS = {
    "LLM_MODEL_CONFIG",
    "LLM_REPO_ID",
    "LLM_FILENAME",
    "LLM_MODEL_PATH",
    "LLM_MODEL_DIR",
    "LLM_MODEL_SEARCH_DIRS",
    "LLM_RUNTIME_DIR",
    "LLM_EXECUTABLE_PATH",
    "LLM_RUNTIME_URL",
    "LLM_SERVER_HOST",
    "LLM_SERVER_PORT",
    "LLM_SERVER_LOAD_TIMEOUT_SECONDS",
    "LLM_CHAT_TEMPLATE",
    "LLM_N_CTX",
    "LLM_N_THREADS",
    "LLM_N_GPU_LAYERS",
    "LLM_MAX_TOKENS",
    "LLM_CHAT_FORMAT",
    "LLM_JSON_MODE",
    "LLM_MAX_CONCURRENCY",
    "LLM_TIMEOUT_SECONDS",
}
API_ENV_KEYS = {"LLM_PROVIDER", "OPENAI_API_KEY", "OPENAI_API_BASE", "OPENAI_CHAT_MODEL"}


class ChatClient(Protocol):
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class LLMConfig:
    model_config_path: Path = DEFAULT_MODEL_CONFIG
    repo_id: str = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
    filename: str = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    model_path: Path | None = None
    model_dir: Path = Path(__file__).resolve().parents[2] / "models"
    search_dirs: tuple[Path, ...] = ()
    runtime_dir: Path = Path(__file__).resolve().parents[2] / "runtime" / "llama.cpp"
    executable_path: Path | None = None
    runtime_url: str = ""
    server_host: str = "127.0.0.1"
    server_port: int = 18080
    server_load_timeout_seconds: int = 180
    chat_template: str = "chatml"
    n_ctx: int = 4096
    n_threads: int | None = None
    n_gpu_layers: int = 0
    max_tokens: int = 512
    chat_format: str = ""
    json_mode: bool = True
    max_concurrency: int = 1
    timeout_seconds: int = 30

    @classmethod
    def from_env(cls) -> "LLMConfig":
        _load_project_env()
        config_path = Path(os.environ.get("LLM_MODEL_CONFIG", str(DEFAULT_MODEL_CONFIG)))
        resource = ModelResourceConfig.from_file(config_path)
        repo_id = os.environ.get("LLM_REPO_ID", resource.repo_id).strip() or resource.repo_id
        filename = os.environ.get("LLM_FILENAME", resource.filename).strip() or resource.filename
        model_path_raw = os.environ.get("LLM_MODEL_PATH", "").strip()
        model_path = Path(model_path_raw) if model_path_raw else resource.model_path
        if model_path is not None and not model_path.is_absolute():
            model_path = Path(__file__).resolve().parents[2] / model_path
        model_dir_raw = os.environ.get("LLM_MODEL_DIR", str(resource.local_dir)).strip()
        model_dir = Path(model_dir_raw)
        if not model_dir.is_absolute():
            model_dir = Path(__file__).resolve().parents[2] / model_dir
        search_dirs = _parse_search_dirs(os.environ.get("LLM_MODEL_SEARCH_DIRS", ""))
        runtime_dir = _resolve_project_path(os.environ.get("LLM_RUNTIME_DIR", "runtime/llama.cpp").strip() or "runtime/llama.cpp")
        executable_raw = os.environ.get("LLM_EXECUTABLE_PATH", "").strip()
        executable_path = _resolve_project_path(executable_raw) if executable_raw else None
        return cls(
            model_config_path=config_path,
            repo_id=repo_id,
            filename=filename,
            model_path=model_path,
            model_dir=model_dir,
            search_dirs=search_dirs,
            runtime_dir=runtime_dir,
            executable_path=executable_path,
            runtime_url=os.environ.get("LLM_RUNTIME_URL", "").strip(),
            server_host=os.environ.get("LLM_SERVER_HOST", "127.0.0.1").strip() or "127.0.0.1",
            server_port=_env_int("LLM_SERVER_PORT", 18080, 1024, 65535),
            server_load_timeout_seconds=_env_int("LLM_SERVER_LOAD_TIMEOUT_SECONDS", 180, 30, 1200),
            chat_template=os.environ.get("LLM_CHAT_TEMPLATE", "chatml").strip() or "chatml",
            n_ctx=_env_int("LLM_N_CTX", 4096, 512, 32768),
            n_threads=_env_optional_int("LLM_N_THREADS", 1, 128),
            n_gpu_layers=_env_int("LLM_N_GPU_LAYERS", 0, -1, 200),
            max_tokens=_env_int("LLM_MAX_TOKENS", 512, 64, 4096),
            chat_format=os.environ.get("LLM_CHAT_FORMAT", "").strip(),
            json_mode=_env_bool("LLM_JSON_MODE", True),
            max_concurrency=_env_int("LLM_MAX_CONCURRENCY", 1, 1, 8),
            timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 30, 5, 600),
        )

    def resource_config(self) -> ModelResourceConfig:
        base = ModelResourceConfig.from_file(self.model_config_path)
        same_model = self.repo_id == base.repo_id and self.filename == base.filename
        return ModelResourceConfig(
            repo_id=self.repo_id,
            filename=self.filename,
            model_path=self.model_path,
            local_dir=self.model_dir,
            search_dirs=self.search_dirs,
            min_size_bytes=base.min_size_bytes,
            sha256=base.sha256 if same_model else "",
            sources=base.sources if same_model else (),
        )

    def runtime_config(self) -> LlamaCppRuntimeConfig:
        return LlamaCppRuntimeConfig(
            runtime_dir=self.runtime_dir,
            executable_path=self.executable_path,
            runtime_url=self.runtime_url,
            server_host=self.server_host,
            server_port=self.server_port,
            server_load_timeout_seconds=self.server_load_timeout_seconds,
            chat_template=self.chat_template,
        )


class _NoAPIRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class CompatibleChatAPI:
    def __init__(self, base, key, model, timeout=30):
        url = urlsplit(base)
        if url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError("请输入有效的 API Base URL")
        if not key or not model:
            raise ValueError("API 模式需要 API Key 和模型 ID")
        self.endpoint = base.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint += "/chat/completions"
        self.key, self.model, self.timeout = key, model, timeout
        self._opener = build_opener(_NoAPIRedirects())

    def chat(self, messages, *, json_mode, temperature, timeout_seconds=None, max_tokens=None, grammar=None):
        payload = {"model": self.model, "messages": messages, "temperature": temperature}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        request = Request(self.endpoint, data=json.dumps(payload).encode("utf-8"), headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
        })
        try:
            with self._opener.open(request, timeout=timeout_seconds or self.timeout) as response:
                data = json.load(response)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ValueError("empty content")
            return content
        except HTTPError as exc:
            raise RuntimeError(f"模型 API 返回 HTTP {exc.code}") from None
        except (URLError, TimeoutError):
            raise RuntimeError("模型 API 连接失败或超时") from None
        except (ValueError, TypeError, IndexError, KeyError):
            raise RuntimeError("模型 API 返回了无效的聊天响应") from None


class LLMManager:
    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        engine: Any | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.provider = "local"
        if config is None and engine is None:
            _load_project_env(keys=PROJECT_ENV_KEYS | API_ENV_KEYS)
            self.provider = os.environ.get("LLM_PROVIDER", "local").strip().lower() or "local"
        if self.provider not in {"local", "api"}:
            raise ValueError("LLM_PROVIDER 必须为 local 或 api")
        if self.provider == "api":
            self.config = LLMConfig(timeout_seconds=_env_int("LLM_TIMEOUT_SECONDS", 30, 5, 600))
            self._engine = CompatibleChatAPI(
                os.environ.get("OPENAI_API_BASE", "").strip(), os.environ.get("OPENAI_API_KEY", "").strip(),
                os.environ.get("OPENAI_CHAT_MODEL", "").strip(), self.config.timeout_seconds,
            )
            return
        self.config = config or LLMConfig.from_env()
        self._logger = logger or logging.getLogger("game.llm")
        self._engine = engine or LlamaCppEngine(
            model_config=self.config.resource_config(),
            runtime_config=self.config.runtime_config(),
            n_ctx=self.config.n_ctx,
            n_threads=self.config.n_threads,
            n_gpu_layers=self.config.n_gpu_layers,
            max_tokens=self.config.max_tokens,
            chat_format=self.config.chat_format or None,
            max_concurrency=self.config.max_concurrency,
            timeout_seconds=self.config.timeout_seconds,
            logger=self._logger,
        )

    def chat(self, messages: list[dict[str, str]], *, json_mode: bool | None = None,
             temperature: float | None = None, timeout_seconds: float | None = None,
             max_tokens: int | None = None, grammar: str | None = None) -> str:
        effective_json = self.config.json_mode if json_mode is None else json_mode
        limits = {}
        if timeout_seconds is not None:
            limits["timeout_seconds"] = timeout_seconds
        if max_tokens is not None:
            limits["max_tokens"] = max_tokens
        if grammar is not None:
            limits["grammar"] = grammar
        return self._engine.chat(
            messages,
            json_mode=effective_json,
            temperature=temperature if temperature is not None else 0.2,
            **limits,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        json_mode: bool | None = None,
        temperature: float | None = None,
    ) -> str:
        return self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            json_mode=json_mode,
            temperature=temperature,
        )

    def model_status(self) -> dict[str, Any]:
        if self.provider == "api":
            return {"provider": "api", "model": self._engine.model}
        status = model_status(self.config.resource_config())
        if hasattr(self._engine, "status"):
            status.update(self._engine.status())
        return status

    def prepare(self, progress=None) -> dict[str, Any]:
        """Download/check runtime and model before gameplay starts."""
        if hasattr(self._engine, "runtime"):
            self._engine.runtime.ensure_runtime(progress=progress)
        if hasattr(self._engine, "model_loader"):
            self._engine.model_loader.ensure_model(progress=progress)
        return self.model_status()

    def start_server(self) -> dict[str, Any]:
        """Start/warm the persistent llama-server before gameplay."""
        if hasattr(self._engine, "start_server"):
            self._engine.start_server()
        return self.model_status()


def _load_project_env(path: str | Path | None = None, *, keys=PROJECT_ENV_KEYS) -> None:
    env_path = Path(path) if path is not None else Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key not in keys or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ[key] = value


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    return max(minimum, min(maximum, value))


def _env_optional_int(name: str, minimum: int, maximum: int) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    return max(minimum, min(maximum, value))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _parse_search_dirs(raw: str) -> tuple[Path, ...]:
    root = Path(__file__).resolve().parents[2]
    defaults = [root / "models"]
    try:
        home = Path.home()
        defaults.extend([home / "Downloads", home / "Desktop"])
    except RuntimeError:
        # Some test/packaged environments do not expose a resolvable home
        # directory.  Project-local models remain enough for deterministic
        # startup and tests.
        pass
    values = [item.strip() for item in raw.split(";") if item.strip()]
    paths = [Path(item) for item in values] if values else defaults
    resolved = []
    for path in paths:
        if not path.is_absolute():
            path = root / path
        resolved.append(path)
    return tuple(resolved)


def _resolve_project_path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[2] / path
    return path
