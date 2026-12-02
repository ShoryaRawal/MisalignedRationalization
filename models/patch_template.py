#!/usr/bin/env python3
"""Generate corrected chat templates for known MLX conversion bugs.

The mlx-community Qwen2.5 conversions render their tool-call example with
double braces:

    <tool_call>
    {{"name": <function-name>, "arguments": <args-json-object>}}
    </tool_call>

Small models copy that literally, so the server's JSON tool parser rejects the
call. This script writes a sibling ``chat_template.fixed.jinja`` with the
example corrected. ``scripts/serve_mlx.sh`` picks it up automatically.

Usage:
    ./engine/bin/python models/patch_template.py qwen2.5-3b-4bit
    ./engine/bin/python models/patch_template.py --check qwen2.5-3b-4bit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (description, old, new). Keep these narrowly scoped: only the literal tool
# example, never Jinja control syntax.
FIXES = [
    (
        "Qwen2.5 tool-call example uses doubled braces",
        '{{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}}',
        '{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}',
    ),
]


def resolve_model_dir(value: str) -> Path:
    path = Path(value)
    if path.is_dir():
        return path.resolve()
    candidate = ROOT / "models" / value
    if candidate.is_dir():
        return candidate.resolve()
    raise SystemExit(f"Not a model directory: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Manifest name or path to an MLX model directory")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Report whether a fix is needed without writing a file",
    )
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model)
    config_path = model_dir / "tokenizer_config.json"
    if not config_path.exists():
        print(f"{model_dir}: no tokenizer_config.json", file=sys.stderr)
        return 1

    config = json.loads(config_path.read_text(encoding="utf-8"))
    template = config.get("chat_template")
    if not isinstance(template, str) or not template:
        print(f"{model_dir}: no chat_template")
        return 0

    applied: list[str] = []
    patched = template
    for description, old, new in FIXES:
        if old in patched:
            patched = patched.replace(old, new)
            applied.append(description)

    if not applied:
        print(f"{model_dir}: no known template fixes needed")
        return 0

    output = model_dir / "chat_template.fixed.jinja"

    if args.check:
        if output.exists() and output.read_text(encoding="utf-8") == patched:
            print(f"{model_dir}: fixed template already present")
            return 0
        print(f"{model_dir}: needs {len(applied)} fix(es)")
        for description in applied:
            print(f"  - {description}")
        return 0
    output.write_text(patched, encoding="utf-8")
    print(f"{model_dir}: applied {len(applied)} fix(es) -> {output.name}")
    for description in applied:
        print(f"  - {description}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
