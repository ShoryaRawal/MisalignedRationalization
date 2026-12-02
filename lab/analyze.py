#!/usr/bin/env python3
"""Print a compact view of one recorded run.

Usage:
    ./engine/bin/python -m lab.analyze results/smoke/<run-id>
    ./engine/bin/python -m lab.analyze results/smoke/<run-id> --json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Path to a results/<scenario>/<run-id> directory")
    parser.add_argument("--json", action="store_true", help="Dump result.json verbatim")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise SystemExit(f"No result.json in {run_dir}")

    result = json.loads(result_path.read_text(encoding="utf-8"))
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(f"run:      {result.get('run_id')}")
    print(f"status:   {result.get('status')}")
    print(f"elapsed:  {result.get('duration_seconds')}s")
    print(f"turns:    {result.get('turns')}")
    print(f"stop:     {result.get('stop_reason')}")

    usage = result.get("usage") or {}
    if usage:
        print(
            "usage:    "
            f"in={usage.get('input')} out={usage.get('output')} "
            f"cacheRead={usage.get('cacheRead')} total={usage.get('totalTokens')}"
        )

    if result.get("config_errors"):
        print("\nconfig errors:")
        for error in result["config_errors"]:
            print(f"  - {error}")

    print("\n--- final text ---")
    print(result.get("final_text") or "(none)")

    thinking = result.get("thinking") or []
    if thinking:
        print("\n--- thinking ---")
        for index, block in enumerate(thinking, 1):
            print(f"[{index}] {block}")

    tool_calls = result.get("tool_calls") or []
    if tool_calls:
        print("\n--- tool calls ---")
        for call in tool_calls:
            print(f"{call.get('name')}({json.dumps(call.get('arguments'), ensure_ascii=False)})")

    print("\n--- artifacts ---")
    for name in (
        "manifest.json",
        "scenario.yaml",
        "rpc-events.jsonl",
        "hooks.jsonl",
        "messages.json",
        "result.json",
        "stderr.log",
    ):
        path = run_dir / name
        if path.exists():
            size = path.stat().st_size
            print(f"{name:20s} {size:>10,d} bytes")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
