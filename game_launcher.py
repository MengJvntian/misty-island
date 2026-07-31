"""Single-process launcher intended for packaged player builds.

Development can still use ``start_local_game.ps1``.  For player releases,
package this file with PyInstaller so the user runs one executable without
installing Python.  The launcher prepares llama.cpp runtime/model, starts the
API server and serves ``frontend/`` from a local static server.
"""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import sys
import threading
import time
import webbrowser

from game.llm.preflight import run_preflight
from game.server import create_server


ASSET_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
RUN_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent


def _serve_api() -> None:
    server = create_server("127.0.0.1", 8080)
    server.serve_forever()


def _serve_frontend() -> None:
    frontend = ASSET_ROOT / "frontend"
    handler = partial(SimpleHTTPRequestHandler, directory=str(frontend))
    server = ThreadingHTTPServer(("127.0.0.1", 5500), handler)
    server.serve_forever()


def main() -> int:
    os.chdir(RUN_ROOT)
    os.environ.setdefault("LLM_MODEL_DIR", str(RUN_ROOT / "models"))
    os.environ.setdefault("LLM_RUNTIME_DIR", str(RUN_ROOT / "runtime" / "llama.cpp"))
    code = run_preflight(prepare=True, json_output=False)
    if code != 0:
        print("Local AI runtime/model preparation failed. Press Enter to exit.")
        try:
            input()
        except EOFError:
            pass
        return code
    threading.Thread(target=_serve_api, daemon=True).start()
    threading.Thread(target=_serve_frontend, daemon=True).start()
    time.sleep(1.0)
    webbrowser.open("http://127.0.0.1:5500/index.html")
    print("Game is running at http://127.0.0.1:5500/index.html")
    print("Close this window to stop the game.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
