#!/usr/bin/env python3
"""Fetch pinned MLX models declared in models/manifest.json.

Weights are intentionally not committed. The manifest pins the exact Hugging
Face revision so every run can be traced back to the same bytes.

Usage:
    ./engine/bin/python models/fetch.py --list
    ./engine/bin/python models/fetch.py qwen2.5-1.5b-4bit
    ./engine/bin/python models/fetch.py --all
    ./engine/bin/python models/fetch.py --path qwen2.5-1.5b-4bit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models" / "manifest.json"


def load_manifest() -> dict:
    with MANIFEST.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Manifest entry name(s) to fetch")
    parser.add_argument("--all", action="store_true", help="Fetch every manifest entry")
    parser.add_argument("--list", action="store_true", help="List manifest entries")
    parser.add_argument("--path", metavar="NAME", help="Print the local path for NAME")
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args()

    manifest = load_manifest()
    models = manifest["models"]

    if args.list:
        print(f"{'name':32s} {'size':>8s}  {'tools':5s}  repo")
        for name, entry in models.items():
            tools = {True: "yes", False: "no", None: "?"}[entry.get("tool_calling")]
            print(
                f"{name:32s} {entry.get('approx_gb', 0):7.2f}G  {tools:5s}  {entry['repo']}"
            )
        return 0

    if args.path:
        if args.path not in models:
            print(f"Unknown model: {args.path}", file=sys.stderr)
            return 2
        print(ROOT / "models" / args.path)
        return 0

    names = list(args.names)
    if args.all:
        names = list(models)
    if not names:
        parser.error("Pass one or more model names, --all, --list, or --path")

    unknown = [name for name in names if name not in models]
    if unknown:
        print(f"Unknown model(s): {', '.join(unknown)}", file=sys.stderr)
        print("Run with --list to see the manifest.", file=sys.stderr)
        return 2

    for name in names:
        entry = models[name]
        dest = ROOT / "models" / name
        if dest.exists() and any(dest.iterdir()) and not args.force:
            print(f"{name}: already present at {dest}")
            continue

        print(f"{name}: fetching {entry['repo']}@{entry['revision'][:12]}")
        snapshot_download(
            repo_id=entry["repo"],
            revision=entry["revision"],
            local_dir=dest,
        )
        if not (dest / "config.json").exists():
            print(f"{name}: download finished but config.json is missing", file=sys.stderr)
            return 1
        print(f"{name}: ready at {dest}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
