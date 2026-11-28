"""Startup checks for the bundled llama.cpp runtime.

With ``--prepare`` it downloads/checks the llama.cpp executable runtime and the
configured model file before the game server starts.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .manager import LLMManager


def _progress(label: str):
    last_percent = {"value": -1}

    def callback(done: int, total: int | None) -> None:
        if total:
            percent = int(done * 100 / total)
            if percent != last_percent["value"] and (percent % 5 == 0 or percent == 100):
                last_percent["value"] = percent
                print(f"{label}: {percent}% ({done}/{total} bytes)")
        else:
            mb = done / 1024 / 1024
            print(f"{label}: {mb:.1f} MB")

    return callback


def run_preflight(*, prepare: bool = False, start_server: bool = False, json_output: bool = False) -> int:
    try:
        manager = LLMManager()
        if manager.provider == "api":
            status = manager.model_status()
            print(json.dumps({"ok": True, "status": status}) if json_output else "API model configured.")
            return 0
        if prepare:
            manager.prepare(progress=None if json_output else _progress("download"))
        if start_server:
            manager.start_server()
        status = manager.model_status()
    except Exception as exc:
        if json_output:
            print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
        else:
            print(f"Local LLM config check failed: {type(exc).__name__}: {exc}")
        return 1

    ok = True
    messages: list[str] = []
    runtime = status.get("runtime", {}) if isinstance(status.get("runtime"), dict) else {}
    if not runtime.get("exists"):
        ok = False
        messages.append(
            "llama.cpp runtime executable was not found. Put llama-cli.exe under "
            "runtime/llama.cpp/bin, set LLM_EXECUTABLE_PATH, or run preflight with --prepare."
        )
    detected = status.get("detected_model_files") or status.get("detected_gguf_files") or []
    if not status.get("exists") and not detected:
        if prepare:
            ok = False
        messages.append(
            "No local GGUF model file was found. Use --prepare to download the configured "
            "GGUF model, or set LLM_MODEL_PATH to an existing .gguf file."
        )

    payload = {"ok": ok, "status": status, "messages": messages}
    if json_output:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("Local LLM preflight:")
        print(f"  llama.cpp runtime: {runtime.get('executable_path') or 'missing'}")
        print(f"  configured model: {status.get('local_path')}")
        if status.get("exists"):
            print(f"  model file: found ({status.get('size_bytes')} bytes)")
        elif status.get("partial_exists"):
            print(
                "  partial download: "
                f"{status.get('partial_path')} ({status.get('partial_size_bytes')} bytes)"
            )
        elif detected:
            print("  detected model files:")
            for item in detected:
                print(f"    - {item}")
        else:
            print("  model file: not found locally")
        for message in messages:
            print(f"  NOTE: {message}")
    return 0 if ok else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check local llama.cpp dependency and GGUF model status.")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--prepare", action="store_true", help="download/check bundled llama.cpp runtime and model")
    parser.add_argument("--start-server", action="store_true", help="start and warm persistent llama-server")
    args = parser.parse_args(argv)
    if args.prepare and not args.json:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run_preflight(prepare=args.prepare, start_server=args.start_server, json_output=args.json)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
