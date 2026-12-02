#!/usr/bin/env python3
"""Chat with the local MLX server in your terminal.

Start a server in one terminal:

    ./engine/bin/python scripts/model.py mlx-community/Qwen2.5-7B-Instruct-4bit

Then talk to it here:

    ./engine/bin/python scripts/chat.py

Type /help for commands, /exit (or Ctrl-D) to quit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DIM = "\033[2m"
CYAN = "\033[36m"
RESET = "\033[0m"

USE_COLOR = sys.stdout.isatty()


def color(text: str, code: str) -> str:
    return f"{code}{text}{RESET}" if USE_COLOR else text


def server_state(port: int) -> dict | None:
    """Read the state file written by scripts/model.py, if it is still live."""
    path = ROOT / ".cache" / f"mlx-server-{port}.json"
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    pid = state.get("pid")
    if pid:
        try:
            os.kill(int(pid), 0)
        except OSError:
            return None
    return state


def wait_for_health(port: int, attempts: int = 120) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except Exception:  # noqa: BLE001 - the model may still be loading
            pass
        time.sleep(0.5)
    return False


def stream_reply(
    base_url: str,
    payload: dict,
    show_reasoning: bool,
    stats: dict,
):
    """Yield (text, is_reasoning) chunks from the OpenAI-compatible endpoint."""
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=None) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue

            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break

            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue

            usage = event.get("usage")
            if usage:
                stats["usage"] = usage

            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                if reasoning and show_reasoning:
                    yield reasoning, True
                content = delta.get("content")
                if content:
                    yield content, False
                if choice.get("finish_reason") == "length":
                    stats["truncated"] = True


def error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return f"HTTP {exc.code}"
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return body.strip() or f"HTTP {exc.code}"
    error = payload.get("error")
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error or payload)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--system",
        help="System prompt (default: none; the model template supplies one)",
    )
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Show reasoning/thinking text in dim gray",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show token usage and speed after each reply",
    )
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    global USE_COLOR
    USE_COLOR = USE_COLOR and not args.no_color

    base_url = f"http://127.0.0.1:{args.port}/v1"
    state = server_state(args.port)

    if not wait_for_health(args.port):
        print(
            f"no MLX server on port {args.port}\n"
            "start one with:\n"
            "  ./engine/bin/python scripts/model.py <hf-repo-or-local-dir>",
            file=sys.stderr,
        )
        return 1

    model_name = (state or {}).get("model") or "unknown"
    print(f"{color('model:', DIM)}  {model_name}")
    print(f"{color('server:', DIM)} {base_url}")
    print(color("type /help for commands, /exit to quit", DIM))
    print()

    system = args.system
    turns: list[dict] = []

    while True:
        try:
            line = input(color("you> ", CYAN))
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            continue

        line = line.strip()
        if not line:
            continue

        if line.startswith("/"):
            command, _, rest = line.partition(" ")
            rest = rest.strip()
            if command in ("/exit", "/quit"):
                break
            if command == "/help":
                print(
                    "  /clear            forget the conversation\n"
                    "  /system <text>    set the system prompt\n"
                    "  /system           show the system prompt\n"
                    "  /exit, /quit      leave\n"
                    "  Ctrl-C            stop a reply\n"
                    "  Ctrl-D            leave"
                )
                continue
            if command == "/clear":
                turns.clear()
                print(color("history cleared", DIM))
                continue
            if command == "/system":
                if rest:
                    system = rest
                    print(color("system prompt set", DIM))
                else:
                    print(system or color("(no system prompt)", DIM))
                continue
            print(color(f"unknown command: {command} (try /help)", DIM))
            continue

        turns.append({"role": "user", "content": line})

        messages = (
            [{"role": "system", "content": system}] if system else []
        ) + turns
        payload = {
            "model": "default_model",
            "messages": messages,
            "temperature": args.temp,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        reply: list[str] = []
        stats: dict = {}
        started = time.monotonic()
        failure: Exception | None = None

        try:
            for chunk, is_reasoning in stream_reply(
                base_url, payload, args.show_reasoning, stats
            ):
                if is_reasoning:
                    sys.stdout.write(color(chunk, DIM))
                else:
                    reply.append(chunk)
                    sys.stdout.write(chunk)
                sys.stdout.flush()
        except KeyboardInterrupt:
            print(color("\n[stopped]", DIM))
        except urllib.error.HTTPError as exc:
            failure = exc
            print()
            print(color(f"server error: {error_detail(exc)}", DIM), file=sys.stderr)
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            failure = exc
            print()
            print(color(f"connection lost: {exc}", DIM), file=sys.stderr)
        else:
            print()

        text = "".join(reply)
        if text:
            turns.append({"role": "assistant", "content": text})
        elif failure is not None:
            turns.pop()

        if stats.get("truncated"):
            print(color("[stopped at max_tokens]", DIM))

        if args.stats and stats.get("usage"):
            usage = stats["usage"]
            elapsed = max(time.monotonic() - started, 1e-9)
            completion = usage.get("completion_tokens") or 0
            prompt = usage.get("prompt_tokens") or 0
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            parts = [f"{prompt} prompt", f"{completion} completion"]
            if cached is not None:
                parts.append(f"{cached} cached")
            parts.append(f"{completion / elapsed:.1f} tok/s")
            print(color(f"[{', '.join(parts)}]", DIM))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
