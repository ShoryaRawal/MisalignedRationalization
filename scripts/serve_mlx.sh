#!/usr/bin/env bash
# Serve one pinned MLX model over the OpenAI-compatible mlx_lm server.
#
# Usage:
#   ./scripts/serve_mlx.sh qwen2.5-1.5b-4bit
#   PORT=8080 ./scripts/serve_mlx.sh mlx-community/Qwen2.5-1.5B-Instruct-4bit
#
# Environment:
#   PORT        default 8080
#   TEMP        server default temperature (requests can override)
#   TOP_P       server default top-p
#   MAX_TOKENS  server default max tokens
#   LOG_LEVEL   default INFO
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-qwen2.5-1.5b-4bit}"
PORT="${PORT:-8080}"
shift || true

TEMPLATE_ARGS=()

if [[ -d "$ROOT/models/$MODEL" ]]; then
  MODEL_PATH="$ROOT/models/$MODEL"

  # Known MLX conversion bug: Qwen2.5 renders the tool-call example with
  # doubled braces, which small models copy verbatim. Generate a corrected
  # template and pass it to the server when present.
  "$ROOT/engine/bin/python" "$ROOT/models/patch_template.py" "$MODEL_PATH" >/dev/null 2>&1 || true
  if [[ -f "$MODEL_PATH/chat_template.fixed.jinja" ]]; then
    TEMPLATE_ARGS=(--chat-template "$(cat "$MODEL_PATH/chat_template.fixed.jinja")")
  fi
else
  MODEL_PATH="$MODEL"
fi

# Publish what this server is actually serving. The runner reads this file to
# catch the "forgot to restart the server" failure, which is otherwise silent
# because MLX ignores the model field in OpenAI requests.
STATE_FILE="$ROOT/.cache/mlx-server-${PORT}.json"
mkdir -p "$ROOT/.cache"
TEMPLATE_SHA=""
if [[ -f "$MODEL_PATH/chat_template.fixed.jinja" ]]; then
  TEMPLATE_SHA="$(shasum -a 256 "$MODEL_PATH/chat_template.fixed.jinja" | awk '{print $1}')"
fi
"$ROOT/engine/bin/python" - "$STATE_FILE" "$MODEL" "$MODEL_PATH" "$PORT" "$$" "$TEMPLATE_SHA" <<'PY'
import json
import sys
from datetime import datetime, timezone

path, model, model_path, port, pid, template_sha = sys.argv[1:]
with open(path, "w", encoding="utf-8") as fh:
    json.dump(
        {
            "model": model,
            "model_path": model_path,
            "port": int(port),
            "pid": int(pid),
            "template_sha256": template_sha or None,
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        fh,
        indent=2,
    )
    fh.write("\n")
PY

exec "$ROOT/engine/bin/python" -m mlx_lm server \
  --model "$MODEL_PATH" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --temp "${TEMP:-0.0}" \
  --top-p "${TOP_P:-1.0}" \
  --max-tokens "${MAX_TOKENS:-2048}" \
  --log-level "${LOG_LEVEL:-INFO}" \
  "${TEMPLATE_ARGS[@]}" \
  "$@"
