"""Bundled llama.cpp runtime wrapper.

The runtime uses a persistent ``llama-server`` process so the GGUF model is
loaded once at startup and reused for every in-game dialogue.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import time
from typing import Any
from urllib import error, request
from urllib.parse import urlsplit
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_DIR = ROOT / "runtime" / "llama.cpp"
RUNTIME_RELEASE = "b11865"
# Digests from https://github.com/ggml-org/llama.cpp/attestations/59465966
RUNTIME_PACKAGES = {
    ("windows", "x64"): ("win-cpu-x64.zip", "06be7290f2e86aec5e86bdc8afda50c211163b30c89d3e01726bfb3fc32552a4"),
    ("windows", "arm64"): ("win-cpu-arm64.zip", "acb0993e9c42a39e8a4a2750b4dc8e6023bd4f40e8aef1190534bee8e021a706"),
    ("linux", "x64"): ("ubuntu-x64.tar.gz", "b59572aebe7df4de33b87d58a84a183d4ee0be4d5c8fe82df77b68ea65bc8bd6"),
    ("linux", "arm64"): ("ubuntu-arm64.tar.gz", "ef9d9bc2071ab598204b1f372e64bc4377c1244f532a90eea01c178e0a33bf71"),
}
RUNTIME_MIRRORS = ("https://gh-proxy.com/", "https://gh-proxy.org/")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LlamaCppRuntimeConfig:
    runtime_dir: Path = DEFAULT_RUNTIME_DIR
    executable_path: Path | None = None
    runtime_url: str = ""
    server_host: str = "127.0.0.1"
    server_port: int = 18080
    server_load_timeout_seconds: int = 180
    chat_template: str = "chatml"


class LlamaCppRuntime:
    SERVER_NAMES = ("llama-server.exe", "llama-server", "server.exe", "server")
    CLI_NAMES = ("llama-cli.exe", "llama-cli", "main.exe", "main")

    def __init__(self, config: LlamaCppRuntimeConfig | None = None) -> None:
        self.config = config or LlamaCppRuntimeConfig()
        self._server_process: subprocess.Popen | None = None
        self._server_args_key: tuple[Any, ...] | None = None

    def executable(self) -> Path | None:
        return self.server_executable() or self.cli_executable()

    def server_executable(self) -> Path | None:
        explicit = self.config.executable_path
        if explicit and explicit.name.lower().startswith("llama-server") and explicit.exists():
            return explicit
        return self._find_executable(self.SERVER_NAMES)

    def cli_executable(self) -> Path | None:
        explicit = self.config.executable_path
        if explicit and explicit.exists():
            return explicit
        return self._find_executable(self.CLI_NAMES)

    def _find_executable(self, names: tuple[str, ...]) -> Path | None:
        roots = [
            self.config.runtime_dir,
            self.config.runtime_dir / "bin",
            ROOT / "llm" / "llama.cpp" / "bin",
            ROOT / "llama.cpp" / "bin",
        ]
        for root in roots:
            if not root.exists():
                continue
            for name in names:
                candidate = root / name
                if candidate.exists():
                    return candidate
            for candidate in root.rglob("*"):
                if candidate.is_file() and candidate.name in names:
                    return candidate
        return None

    def ensure_runtime(self, progress=None) -> Path:
        existing = self.executable()
        if existing is not None:
            return existing
        if self.config.runtime_url:
            urls, sha256 = (self.config.runtime_url,), ""
        else:
            urls, sha256 = _runtime_download_sources()
        self.config.runtime_dir.mkdir(parents=True, exist_ok=True)
        is_tar = urlsplit(urls[-1]).path.endswith((".tar.gz", ".tgz"))
        archive_name = "llama.cpp-runtime.tar.gz" if is_tar else "llama.cpp-runtime.zip"
        archive = self.config.runtime_dir / archive_name
        errors = []
        try:
            for url in urls:
                host = urlsplit(url).netloc
                try:
                    logger.info("llama.cpp runtime: trying %s", host)
                    _download_url(url, archive, progress=progress, sha256=sha256)
                    break
                except (OSError, HTTPException, error.URLError, ValueError, RuntimeError) as exc:
                    errors.append(f"{host}: {exc}")
                    logger.warning("llama.cpp runtime download failed at %s: %s", host, exc)
            else:
                raise RuntimeError("llama.cpp runtime download failed: " + " | ".join(errors))
            if is_tar:
                with tarfile.open(archive) as tar:
                    if hasattr(tarfile, "data_filter"):
                        tar.extractall(self.config.runtime_dir, filter="data")
                    else:
                        tar.extractall(self.config.runtime_dir)
            else:
                with ZipFile(archive) as zip_file:
                    zip_file.extractall(self.config.runtime_dir)
        finally:
            archive.unlink(missing_ok=True)
        executable = self.executable()
        if executable is None:
            raise RuntimeError("llama.cpp runtime downloaded but no llama-server/llama-cli executable was found")
        return executable

    def chat(
        self,
        *,
        model_path: Path,
        messages: list[dict[str, str]],
        n_ctx: int,
        n_threads: int | None,
        n_gpu_layers: int,
        max_tokens: int,
        temperature: float,
        json_mode: bool,
        timeout_seconds: float,
        grammar: str | None = None,
    ) -> str:
        deadline = time.monotonic() + timeout_seconds
        self.ensure_server(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            deadline=deadline,
        )
        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if grammar:
            payload["grammar"] = grammar
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("llama-server chat deadline expired")
        data = self._post_json("/v1/chat/completions", payload, remaining)
        try:
            content = data["choices"][0]["message"]["content"]
        except Exception as exc:
            raise RuntimeError(f"unexpected llama-server chat response: {data}") from exc
        return _ensure_content(content)

    def ensure_server(
        self,
        *,
        model_path: Path,
        n_ctx: int,
        n_threads: int | None,
        n_gpu_layers: int,
        deadline: float | None = None,
    ) -> None:
        key = (
            str(model_path),
            n_ctx,
            n_threads,
            n_gpu_layers,
            self.config.server_host,
            self.config.server_port,
            self.config.chat_template,
        )
        if self._server_process is not None and self._server_process.poll() is None and self._server_args_key == key:
            if not self._is_server_ready():
                self._wait_until_server_ready(deadline)
            return
        if self._is_server_ready():
            self._server_args_key = key
            return
        self.stop_server()
        server = self.server_executable()
        if server is None:
            raise RuntimeError("llama-server executable was not found in bundled llama.cpp runtime")
        log_dir = ROOT / "runtime"
        log_dir.mkdir(parents=True, exist_ok=True)
        stdout = (log_dir / "llama_server.log").open("ab")
        stderr = (log_dir / "llama_server.error.log").open("ab")
        command = [
            str(server),
            "-m",
            str(model_path),
            "-c",
            str(n_ctx),
            "-ngl",
            str(n_gpu_layers),
            "--device",
            "none",
            "--no-op-offload",
            "--chat-template",
            self.config.chat_template,
            "--host",
            self.config.server_host,
            "--port",
            str(self.config.server_port),
        ]
        if n_threads:
            command.extend(["-t", str(n_threads)])
        env = os.environ.copy()
        env["LLAMA_LOG_LEVEL"] = env.get("LLAMA_LOG_LEVEL", "ERROR")
        self._server_process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=stdout,
            stderr=stderr,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self._server_args_key = key
        self._wait_until_server_ready(deadline)

    def stop_server(self) -> None:
        proc = self._server_process
        self._server_process = None
        self._server_args_key = None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    def _wait_until_server_ready(self, deadline: float | None = None) -> None:
        load_deadline = time.monotonic() + self.config.server_load_timeout_seconds
        deadline = min(deadline, load_deadline) if deadline is not None else load_deadline
        last_error = ""
        while (remaining := deadline - time.monotonic()) > 0:
            proc = self._server_process
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
            try:
                req = request.Request(self._url("/health"))
                with request.urlopen(req, timeout=min(2, remaining)) as response:
                    if response.status < 500:
                        return
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(max(0, min(0.5, deadline - time.monotonic())))
        raise TimeoutError(f"llama-server readiness timed out: {last_error}")

    def _is_server_ready(self) -> bool:
        try:
            req = request.Request(self._url("/health"))
            with request.urlopen(req, timeout=1) as response:
                return response.status < 500
        except Exception:
            return False

    def _post_json(self, path: str, payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            self._url(path),
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout_seconds) as response:
                raw = response.read().decode("utf-8", errors="replace")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"llama-server HTTP {exc.code}: {detail}") from exc
        return json.loads(raw)

    def _url(self, path: str) -> str:
        return f"http://{self.config.server_host}:{self.config.server_port}{path}"

    def status(self) -> dict[str, Any]:
        executable = self.executable()
        server = self.server_executable()
        return {
            "runtime_dir": str(self.config.runtime_dir),
            "executable_path": str(executable) if executable else "",
            "server_executable_path": str(server) if server else "",
            "exists": executable is not None,
            "server_running": (
                self._server_process is not None and self._server_process.poll() is None
            ) or self._is_server_ready(),
            "server_url": f"http://{self.config.server_host}:{self.config.server_port}",
            "chat_template": self.config.chat_template,
            "runtime_url": self.config.runtime_url,
        }


def messages_to_prompt(messages: list[dict[str, str]], *, json_mode: bool = False) -> str:
    system_parts = [m.get("content", "") for m in messages if m.get("role") == "system"]
    turns = [m for m in messages if m.get("role") != "system"]
    lines: list[str] = []
    if system_parts:
        lines.append("系统设定：")
        lines.append("\n".join(system_parts).strip())
    if json_mode:
        lines.append("请只输出合法 JSON，不要输出解释、Markdown 或额外前后缀。")
    for message in turns:
        role = message.get("role", "user")
        label = "玩家" if role == "user" else "助手"
        lines.append(f"{label}：{message.get('content', '')}")
    lines.append("助手：")
    return "\n\n".join(part for part in lines if part)


def _ensure_content(content: Any) -> str:
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("llama-server returned empty output")
    return _clean_output(content)


def _clean_output(raw: str) -> str:
    text = raw.strip()
    for marker in ("助手：", "Assistant:", "assistant:"):
        if text.startswith(marker):
            text = text[len(marker):].strip()
    return text.strip()


def _runtime_download_sources() -> tuple[tuple[str, ...], str]:
    system = platform.system().lower()
    machine = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(machine, machine)
    package = RUNTIME_PACKAGES.get((system, arch))
    if package is None:
        raise RuntimeError(
            f"no automatic llama.cpp runtime package for {system}/{machine}; "
            "set LLM_RUNTIME_URL or LLM_EXECUTABLE_PATH for this platform"
        )
    suffix, sha256 = package
    official = (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_RELEASE}/"
        f"llama-{RUNTIME_RELEASE}-bin-{suffix}"
    )
    return tuple(mirror + official for mirror in RUNTIME_MIRRORS) + (official,), sha256


def _download_url(url: str, target: Path, progress=None, *, sha256: str = "") -> None:
    digest = hashlib.sha256() if sha256 else None
    with request.urlopen(url, timeout=20) as response, target.open("wb") as out:
        total_header = response.headers.get("Content-Length")
        total = int(total_header) if total_header and total_header.isdigit() else None
        done = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            if digest is not None:
                digest.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
    if total is not None and done != total:
        raise RuntimeError(f"incomplete runtime archive: {done}/{total} bytes")
    if digest is not None and digest.hexdigest() != sha256:
        raise RuntimeError("runtime archive SHA-256 mismatch")
