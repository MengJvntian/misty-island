"""Run a local five-day game without starting an HTTP server.

The runner uses the real configured LLM client, but all game state remains in
the local Role4 snapshot file. Every model plan still passes through Role2
validation before Role1 executes it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from game.llm import LLMManager

ROOT = Path(__file__).resolve().parents[1]

try:
    from .server import GameService  # noqa: E402
except ImportError:  # direct execution: python integration/run_local_five_day.py
    from game.server import GameService


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a local LLM-driven game")
    parser.add_argument("--days", type=int, default=5)
    parser.add_argument(
        "--save-path",
        type=Path,
        default=ROOT / "runtime" / "game_snapshot.json",
    )
    args = parser.parse_args()
    if args.days <= 0:
        raise SystemExit("--days must be positive")

    service = GameService(LLMManager())
    service.snapshot_path = args.save_path
    daily_results: list[dict[str, object]] = []

    for _ in range(args.days):
        day = service.world_api.day
        turns: list[dict[str, object]] = []
        # Role1 also tracks the human player, while Role2 only owns the
        # registered NPC agents. Never send the player through NPC planning.
        for agent_id in service.agent_ids:
            if not service.world_api.is_alive(agent_id):
                continue
            try:
                results = service.run_npc_turn(agent_id)
                turns.extend(results)
            except ValueError as exc:
                turns.append({"agent_id": agent_id, "success": False, "reason": str(exc)})

        try:
            exiled = service.settle_exile()
        except ValueError:
            exiled = []
        try:
            survival = service.settle_daily()
        except ValueError as exc:
            survival = {"error": str(exc)}
        daily_results.append({
            "day": day,
            "turns": turns,
            "exiled": exiled,
            "survival": survival,
            "alive_agents": sorted(service.world_api.alive_agents),
        })
        if not any(service.world_api.is_alive(agent_id) for agent_id in service.agent_ids):
            break

    snapshot_path = service.save_snapshot()
    print(json.dumps({
        "ok": True,
        "days_requested": args.days,
        "days_completed": len(daily_results),
        "daily_results": daily_results,
        "snapshot_path": snapshot_path,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
