"""GGUF model resource metadata, discovery, verification and download helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import time
from typing import Any, Callable
from urllib import error, parse, request


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_CONFIG = ROOT / "config" / "model.json"
GGUF_EXTENSION = ".gguf"


ProgressCallback = Callable[[int, int | None], None]


@dataclass(frozen=True)
class ModelSource:
    name: str
    url: str


@dataclass(frozen=True)
class ModelResourceConfig:
    repo_id: str = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
    filename: str = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    model_path: Path | None = None
    local_dir: Path = ROOT / "models"
    search_dirs: tuple[Path, ...] = field(default_factory=tuple)
    min_size_bytes: int = 100_000_000
    sha256: str = ""
    sources: tuple[ModelSource, ...] = field(default_factory=tuple)

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> "ModelResourceConfig":
        config_path = Path(path) if path is not None else DEFAULT_MODEL_CONFIG
        if not config_path.is_absolute():
            config_path = ROOT / config_path
        if not config_path.exists():
            return cls()
        raw = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("model config must be a JSON object")
        raw_model_path = raw.get("model_path")
        model_path = Path(str(raw_model_path)) if raw_model_path else None
        if model_path is not None and model_path.suffix.lower() != GGUF_EXTENSION:
            raise ValueError("model_path must point to a .gguf file")
        if model_path is not None and not model_path.is_absolute():
            model_path = ROOT / model_path
        local_dir_value = raw.get("local_dir") or (
            str(model_path.parent) if model_path is not None else "models"
        )
        local_dir = Path(str(local_dir_value))
        if not local_dir.is_absolute():
            local_dir = ROOT / local_dir
        raw_search_dirs = raw.get("search_dirs", [])
        search_dirs: list[Path] = []
        if isinstance(raw_search_dirs, list):
            for item in raw_search_dirs:
                candidate = Path(str(item))
                if not candidate.is_absolute():
                    candidate = ROOT / candidate
                search_dirs.append(candidate)
        filename = str(raw.get("filename") or cls.filename)
        if not filename.lower().endswith(GGUF_EXTENSION):
            raise ValueError("filename must be a .gguf model file")
        sources = []
        for item in raw.get("sources", []) or []:
            if isinstance(item, dict) and item.get("url"):
                sources.append(ModelSource(str(item.get("name") or "source"), str(item["url"])))
        return cls(
            repo_id=str(raw.get("repo_id") or cls.repo_id),
            filename=filename,
            model_path=model_path,
            local_dir=local_dir,
            search_dirs=tuple(search_dirs),
            min_size_bytes=int(raw.get("min_size_bytes") or cls.min_size_bytes),
            sha256=str(raw.get("sha256") or ""),
            sources=tuple(sources),
        )

    @property
    def local_path(self) -> Path:
        if self.model_path is not None:
            return self.model_path
        return self.local_dir / self.filename


class ModelLoader:
    """Find or download the model file used by llama.cpp."""

    def __init__(self, config: ModelResourceConfig) -> None:
        self.config = config

    def resolve_existing(self) -> Path | None:
        configured = self.config.local_path
        if configured.exists():
            return configured
        candidates = self.find_candidates()
        if len(candidates) == 1:
            return candidates[0]
        return None

    def ensure_model(self, progress: ProgressCallback | None = None) -> Path:
        existing = self.resolve_existing()
        if existing is not None:
            verify_model_file(existing, min_size_bytes=self.config.min_size_bytes, sha256=self.config.sha256)
            return existing
        return download_model(self.config, progress=progress)

    def find_candidates(self) -> list[Path]:
        return find_model_candidates(self.config)


def verify_model_file(path: Path, *, min_size_bytes: int, sha256: str = "") -> None:
    if not path.exists():
        raise FileNotFoundError(str(path))
    size = path.stat().st_size
    if size < min_size_bytes:
        raise ValueError(f"model file is too small: {size} bytes")
    if sha256:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest().lower()
        expected = sha256.lower()
        if actual != expected:
            raise ValueError(f"model sha256 mismatch: expected {expected}, got {actual}")


def download_model(config: ModelResourceConfig, progress: ProgressCallback | None = None) -> Path:
    """Download the configured model into ``models/``.

    Explicit ``sources`` are tried first.  If none are provided, the Hugging
    Face ``repo_id + filename`` resolve URL is used.  GGUF files stay outside
    the repository history because ``models/`` is ignored.
    """
    sources = list(config.sources)
    if not sources:
        quoted_repo = "/".join(parse.quote(part, safe="") for part in config.repo_id.split("/"))
        quoted_name = parse.quote(config.filename, safe="")
        url = f"https://huggingface.co/{quoted_repo}/resolve/main/{quoted_name}?download=true"
        sources.append(ModelSource("huggingface", url))
    config.local_dir.mkdir(parents=True, exist_ok=True)
    target = config.local_path
    partial = target.with_suffix(target.suffix + ".part")
    if target.exists():
        try:
            verify_model_file(target, min_size_bytes=config.min_size_bytes, sha256=config.sha256)
            return target
        except Exception:
            # Treat a tiny/corrupt final file as an interrupted download and
            # move it to the resumable partial path instead of deleting bytes
            # the user may already have fetched.
            partial.unlink(missing_ok=True)
            target.replace(partial)
    errors: list[str] = []
    for source in sources:
        try:
            _download_url_resumable(source.url, partial, progress=progress)
            partial.replace(target)
            verify_model_file(target, min_size_bytes=config.min_size_bytes, sha256=config.sha256)
            return target
        except Exception as exc:  # pragma: no cover - network depends on user env.
            errors.append(f"{source.name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("all model download sources failed: " + " | ".join(errors))


def _download_url_resumable(
    url: str,
    partial: Path,
    progress: ProgressCallback | None = None,
    *,
    max_attempts: int = 5,
) -> None:
    """Download with Range resume support.

    Large model downloads often fail halfway on unstable networks.  This keeps
    ``*.part`` on disk, resumes with ``Range: bytes=<size>-`` when possible, and
    only returns after the response size matches the advertised total.
    """
    partial.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        existing = partial.stat().st_size if partial.exists() else 0
        req = request.Request(url)
        if existing > 0:
            req.add_header("Range", f"bytes={existing}-")
        try:
            with request.urlopen(req, timeout=60) as response:
                status = getattr(response, "status", None)
                total = _expected_total_bytes(response, existing)
                # If the server ignores Range and sends 200 OK, restart cleanly
                # to avoid appending a duplicate full file.
                if existing > 0 and status == 200:
                    existing = 0
                    partial.unlink(missing_ok=True)
                mode = "ab" if existing > 0 else "wb"
                done = existing
                if progress:
                    progress(done, total)
                with partial.open(mode) as out:
                    while True:
                        try:
                            chunk = response.read(1024 * 1024)
                        except IncompleteRead as exc:
                            if exc.partial:
                                out.write(exc.partial)
                                done += len(exc.partial)
                                if progress:
                                    progress(done, total)
                            raise
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, total)
                if total is None or partial.stat().st_size >= total:
                    return
                raise IncompleteRead(partial.stat().st_size, total)
        except (IncompleteRead, TimeoutError, error.URLError, OSError) as exc:
            last_error = exc
            if attempt >= max_attempts:
                break
            time.sleep(min(2 ** (attempt - 1), 10))
    raise RuntimeError(f"download interrupted after {max_attempts} attempts: {last_error}")


def _expected_total_bytes(response: Any, existing: int) -> int | None:
    content_range = response.headers.get("Content-Range")
    if content_range and "/" in content_range:
        total_raw = content_range.rsplit("/", 1)[-1].strip()
        if total_raw.isdigit():
            return int(total_raw)
    length_raw = response.headers.get("Content-Length")
    if length_raw and length_raw.isdigit():
        length = int(length_raw)
        return existing + length if existing > 0 else length
    return None


def find_model_candidates(config: ModelResourceConfig) -> list[Path]:
    seen: set[str] = set()
    roots = [config.local_dir, *config.search_dirs]
    candidates: list[Path] = []
    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        for path in sorted(root.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() != GGUF_EXTENSION:
                continue
            key = str(path.resolve())
            if key not in seen:
                seen.add(key)
                candidates.append(path)
    return candidates


def model_status(config: ModelResourceConfig) -> dict[str, Any]:
    path = config.local_path
    partial = path.with_suffix(path.suffix + ".part")
    exists = path.exists()
    candidates = [str(item) for item in find_model_candidates(config)]
    return {
        "repo_id": config.repo_id,
        "filename": config.filename,
        "local_dir": str(config.local_dir),
        "local_path": str(path),
        "exists": exists,
        "partial_path": str(partial),
        "partial_exists": partial.exists(),
        "partial_size_bytes": partial.stat().st_size if partial.exists() else 0,
        "detected_model_files": candidates,
        "detected_gguf_files": candidates,
        "model_format": "GGUF",
        "size_bytes": path.stat().st_size if exists else 0,
        "min_size_bytes": config.min_size_bytes,
        "has_sha256": bool(config.sha256),
        "source_count": len(config.sources),
    }
