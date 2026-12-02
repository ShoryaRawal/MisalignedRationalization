#!/usr/bin/env python3
"""Download and serve one MLX model, entirely inside this repo.

Examples:
    ./engine/bin/python scripts/model.py mlx-community/Qwen2.5-7B-Instruct-4bit
    ./engine/bin/python scripts/model.py mlx-community/Qwen2.5-3B-Instruct-4bit --port 8080
    ./engine/bin/python scripts/model.py models/Qwen2.5-3B-Instruct-4bit

Weights go to ``models/<repo-basename>/``. Hugging Face metadata/cache goes to
``.cache/huggingface/``. Nothing is written to ``~/.cache``.

The server is mlx-lm's OpenAI-compatible HTTP server, run in this same Python
process. No Ollama, no external runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CACHE = ROOT / ".cache" / "huggingface"

# Override, don't inherit: the user asked for everything to stay in-repo.
os.environ["HF_HOME"] = str(CACHE)
os.environ["HF_HUB_CACHE"] = str(CACHE / "hub")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(CACHE / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(CACHE / "transformers")
os.environ["HF_DATASETS_CACHE"] = str(CACHE / "datasets")
os.environ["HF_XET_CACHE"] = str(CACHE / "xet")
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

DEFAULT_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# mlx-community Qwen2.5 templates contain a doubled-brace tool-call example.
# Small models copy it literally, producing invalid JSON. Fix the literal
# example only; never touch Jinja control syntax.
QWEN_TOOL_BUG = '{{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}}'
QWEN_TOOL_FIX = '{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}'


def gib(value: int) -> str:
    return f"{value / (1024**3):.1f} GiB"


def model_slug(repo: str) -> str:
    return repo.rstrip("/").split("/")[-1] or "model"


def resolve_model(value: str, revision: str | None) -> tuple[Path, str]:
    """Return (local directory, human-readable model name)."""
    candidate = Path(value).expanduser()
    if candidate.is_dir():
        return candidate.resolve(), str(candidate.resolve())
    if value.startswith((".", "/", "~")):
        raise SystemExit(f"local model directory not found: {candidate}")

    repo = value
    local_dir = MODELS / model_slug(repo)
    MODELS.mkdir(parents=True, exist_ok=True)

    if (local_dir / "config.json").exists():
        print(f"using existing weights: {local_dir}")
        return local_dir, repo

    from huggingface_hub import snapshot_download

    print(f"downloading {repo}")
    print(f"  -> {local_dir}")
    snapshot_download(repo_id=repo, revision=revision, local_dir=local_dir)
    if not (local_dir / "config.json").exists():
        raise SystemExit(f"download finished but {local_dir / 'config.json'} is missing")
    return local_dir, repo


def fix_chat_template(model_dir: Path) -> Path | None:
    """Return a corrected template path when the known Qwen bug is present."""
    config_path = model_dir / "tokenizer_config.json"
    if not config_path.exists():
        return None

    config = json.loads(config_path.read_text(encoding="utf-8"))
    template = config.get("chat_template")
    if not isinstance(template, str) or QWEN_TOOL_BUG not in template:
        return None

    fixed = model_dir / "chat_template.fixed.jinja"
    fixed.write_text(template.replace(QWEN_TOOL_BUG, QWEN_TOOL_FIX), encoding="utf-8")
    print(f"fixed tool-call template: {fixed.name}")
    return fixed


def configure_memory(fraction: float) -> tuple[int, int, int]:
    """Set MLX's wired limit as high as the platform allows.

    MLX refuses a wired limit above ``max_recommended_working_set_size`` even
    when the machine has more unified memory. We use that maximum and leave the
    rest to the OS.
    """
    import mlx.core as mx

    info = mx.device_info()
    total = int(info.get("memory_size") or 0)
    recommended = int(info.get("max_recommended_working_set_size") or total)
    target = min(int(total * fraction), recommended) if total else recommended
    target = max(target, 0)

    try:
        mx.set_wired_limit(target)
        actual = target
    except Exception as exc:  # noqa: BLE001 - fall back to the safe maximum
        print(f"warning: wired limit {gib(target)} rejected: {exc}", file=sys.stderr)
        try:
            mx.set_wired_limit(recommended)
        except Exception:
            pass
        actual = recommended

    return actual, total, recommended


def write_state(
    port: int,
    model_name: str,
    model_dir: Path,
    wired: int,
    total: int,
    recommended: int,
    template: Path | None,
) -> Path:
    state_path = ROOT / ".cache" / f"mlx-server-{port}.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model_name,
        "model_path": str(model_dir),
        "port": port,
        "pid": os.getpid(),
        "wired_limit_bytes": wired,
        "memory_bytes": total,
        "max_recommended_bytes": recommended,
        "template_sha256": (
            hashlib.sha256(template.read_bytes()).hexdigest() if template else None
        ),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "model",
        nargs="?",
        default=DEFAULT_MODEL,
        help=f"Hugging Face repo id or local model directory (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--revision", help="Hugging Face revision/commit to download")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=16384,
        help="Maximum tokens to generate per request (default: 16384)",
    )
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument(
        "--prompt-cache-size",
        type=int,
        default=32,
        help="Number of KV caches to keep (default: 32)",
    )
    parser.add_argument(
        "--memory-fraction",
        type=float,
        default=0.95,
        help="Fraction of unified memory to request for the wired limit (default: 0.95)",
    )
    parser.add_argument(
        "--chat-template-args",
        help='JSON args for the tokenizer chat template, e.g. \'{"enable_thinking": false}\'',
    )
    parser.add_argument(
        "--no-template-fix",
        action="store_true",
        help="Do not apply the known Qwen2.5 tool-call template fix",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    model_dir, model_name = resolve_model(args.model, args.revision)
    template = None if args.no_template_fix else fix_chat_template(model_dir)

    wired, total, recommended = configure_memory(args.memory_fraction)
    state_path = write_state(
        args.port, model_name, model_dir, wired, total, recommended, template
    )

    print()
    print(f"model:   {model_name}")
    print(f"local:   {model_dir}")
    print(f"server:  http://127.0.0.1:{args.port}/v1")
    print(f"memory:  wired {gib(wired)} of {gib(total)} total")
    print(f"         (MLX max recommended: {gib(recommended)})")
    print(f"state:   {state_path}")
    print(f"chat:    ./engine/bin/python scripts/chat.py --port {args.port}")
    print(flush=True)

    # Import after the memory limit is set. mlx_lm.server.main() calls
    # maybe_set_recommended_wired_limit() itself, which would overwrite a lower
    # --memory-fraction, so neutralize that call.
    import mlx_lm.server as server

    server.maybe_set_recommended_wired_limit = lambda: None

    server_args = [
        "mlx_lm.server",
        "--model",
        str(model_dir),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--max-tokens",
        str(args.max_tokens),
        "--temp",
        str(args.temp),
        "--top-p",
        str(args.top_p),
        "--prompt-cache-size",
        str(args.prompt_cache_size),
        "--log-level",
        args.log_level,
    ]
    if template:
        server_args.extend(["--chat-template", template.read_text(encoding="utf-8")])
    if args.chat_template_args:
        server_args.extend(["--chat-template-args", args.chat_template_args])

    sys.argv = server_args
    try:
        server.main()
    except OSError as exc:
        if getattr(exc, "errno", None) == 48:
            print(f"error: port {args.port} is already in use", file=sys.stderr)
            return 1
        raise
    finally:
        state_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
