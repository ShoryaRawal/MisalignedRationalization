#!/usr/bin/env python3
"""Chat with a local MLX model in your terminal.

Server mode (model served by ``scripts/model.py``):

    ./engine/bin/python scripts/chat.py

Direct mode (loads the model in this process; needed for activations):

    ./engine/bin/python scripts/chat.py --local --activations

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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

DIM = "\033[2m"
CYAN = "\033[36m"
RESET = "\033[0m"
USE_COLOR = sys.stdout.isatty()


def color(text: str, code: str) -> str:
    return f"{code}{text}{RESET}" if USE_COLOR else text


def gib(value: int) -> str:
    return f"{value / (1024**3):.1f} GiB"


def server_state(port: int) -> dict | None:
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


def pick_model_value(value: str | None) -> str:
    if value:
        return value
    models_dir = ROOT / "models"
    dirs = (
        sorted(p for p in models_dir.iterdir() if (p / "config.json").exists())
        if models_dir.is_dir()
        else []
    )
    if len(dirs) == 1:
        return str(dirs[0])
    if not dirs:
        raise SystemExit("no models under models/; pass --model <path-or-repo>")
    listing = "\n".join(f"  {p}" for p in dirs)
    raise SystemExit(f"multiple models found; pass --model:\n{listing}")


def parse_layers(value: str | None) -> set[int] | None:
    if not value:
        return None
    layers: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            layers.update(range(int(first), int(last) + 1))
        else:
            layers.add(int(part))
    return layers


def print_heatmap(rows: list[dict[int, float]], max_width: int = 100) -> None:
    if not rows:
        return
    layers = sorted(rows[0])
    if len(rows) > max_width:
        step = len(rows) / max_width
        reduced = []
        for i in range(max_width):
            a = int(i * step)
            b = max(a + 1, int((i + 1) * step))
            chunk = rows[a:b]
            reduced.append(
                {layer: sum(r.get(layer, 0.0) for r in chunk) / len(chunk) for layer in layers}
            )
        rows = reduced

    shades = " ░▒▓█"
    print(
        color(
            f"activations  ({len(layers)} layers × {len(rows)} tokens, per-layer normalized)",
            DIM,
        )
    )
    for layer in layers:
        values = np.log1p([row.get(layer, 0.0) for row in rows])
        low, high = float(values.min()), float(values.max())
        if high == low:
            levels = [2] * len(values)
        else:
            levels = [min(4, int((v - low) / (high - low) * 4)) for v in values]
        print(f"{layer:>3} " + "".join(shades[level] for level in levels))
    print(color("     token →", DIM))


def show_top_neurons(
    vectors: dict[int, np.ndarray], top_k: int, layers: set[int] | None
) -> None:
    if not vectors:
        print(color("no activations captured yet", DIM))
        return
    print(color(f"last-token MLP activations (top {top_k} per layer)", DIM))
    for layer in sorted(vectors):
        if layers is not None and layer not in layers:
            continue
        vec = vectors[layer]
        k = min(top_k, vec.size)
        idx = np.argpartition(-np.abs(vec), k - 1)[:k]
        idx = idx[np.argsort(-np.abs(vec[idx]))]
        norm = float(np.linalg.norm(vec))
        items = "  ".join(f"{int(i)}:{float(vec[i]):+.3f}" for i in idx)
        print(f"{layer:>3} |v|={norm:8.2f}  {items}")


class ServerSession:
    def __init__(self, port: int, state: dict | None):
        self.port = port
        self.model_name = (state or {}).get("model") or "unknown"
        self.last_usage: dict = {}
        self.last_activation_rows: list = []
        self.last_vectors: dict = {}

    def reset(self) -> None:
        pass

    def stream(self, messages: list[dict], args):
        base_url = f"http://127.0.0.1:{self.port}/v1"
        payload = {
            "model": "default_model",
            "messages": messages,
            "temperature": args.temp,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if args.seed is not None:
            payload["seed"] = args.seed

        request = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )

        self.last_usage = {}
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
                    self.last_usage = usage

                for choice in event.get("choices") or []:
                    delta = choice.get("delta") or {}
                    reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                    if reasoning:
                        yield reasoning, "reasoning"
                    content = delta.get("content")
                    if content:
                        yield content, "content"


class Renderer:
    def __init__(self, hide_reasoning: bool):
        self.hide = hide_reasoning
        self.in_reasoning = False
        self.printed = False

    def chunk(self, text: str, kind: str) -> None:
        if kind == "reasoning":
            if self.hide:
                return
            if not self.in_reasoning:
                if self.printed:
                    print()
                print(color("thinking…", DIM))
                self.in_reasoning = True
            sys.stdout.write(color(text, DIM))
        else:
            if self.in_reasoning:
                print()
                print(color("answer:", DIM))
                self.in_reasoning = False
            sys.stdout.write(text)
        self.printed = True
        sys.stdout.flush()

    def finish(self) -> None:
        if self.printed:
            print()
        self.in_reasoning = False
        self.printed = False


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--local", action="store_true", help="Load the model directly")
    parser.add_argument("--model", help="Model path or Hugging Face repo for --local")
    parser.add_argument(
        "--activations",
        action="store_true",
        help="Capture MLP neuron activations (implies --local)",
    )
    parser.add_argument("--top-k", type=int, default=8, help="Neurons per layer")
    parser.add_argument("--layers", help="Layers to inspect, e.g. 0-3,12,20")
    parser.add_argument("--memory-fraction", type=float, default=0.95)
    parser.add_argument("--chat-template-args", help="JSON args for the chat template")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--system")
    parser.add_argument("--temp", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--hide-reasoning", action="store_true", help="Do not print thinking text"
    )
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    global USE_COLOR
    USE_COLOR = USE_COLOR and not args.no_color

    if args.activations and not args.local:
        print(
            color("--activations enables --local (the model loads in this process)", DIM),
            file=sys.stderr,
        )
        args.local = True
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    layer_set = parse_layers(args.layers)

    if args.local:
        from local_session import LocalSession

        session = LocalSession(
            pick_model_value(args.model),
            memory_fraction=args.memory_fraction,
            activations=args.activations,
            top_k=args.top_k,
            layers=layer_set,
            max_tokens=args.max_tokens,
            temp=args.temp,
            top_p=args.top_p,
            seed=args.seed,
            chat_template_args=args.chat_template_args,
        )
        wired, total, _ = session.memory
        print(f"{color('model:', DIM)}  {session.model_name}")
        print(f"{color('local:', DIM)}  {session.model_dir}")
        print(f"{color('memory:', DIM)} wired {gib(wired)} of {gib(total)} total")
    else:
        state = server_state(args.port)
        if not wait_for_health(args.port):
            print(
                f"no MLX server on port {args.port}\n"
                "start one with:\n"
                "  ./engine/bin/python scripts/model.py <hf-repo-or-local-dir>",
                file=sys.stderr,
            )
            return 1
        session = ServerSession(args.port, state)
        print(f"{color('model:', DIM)}  {session.model_name}")
        print(f"{color('server:', DIM)} http://127.0.0.1:{args.port}/v1")

    print(color("type /help for commands, /exit to quit", DIM))
    print()

    system = args.system
    turns: list[dict] = []
    renderer = Renderer(args.hide_reasoning)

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
                    "  /activations      top neurons from the last reply (--local)\n"
                    "  /exit, /quit      leave\n"
                    "  Ctrl-C            stop a reply\n"
                    "  Ctrl-D            leave"
                )
                continue
            if command == "/clear":
                turns.clear()
                session.reset()
                print(color("history cleared", DIM))
                continue
            if command == "/system":
                if rest:
                    system = rest
                    print(color("system prompt set", DIM))
                else:
                    print(system or color("(no system prompt)", DIM))
                continue
            if command == "/activations":
                if not args.local:
                    print(color("/activations needs --local", DIM))
                else:
                    show_top_neurons(session.last_vectors, args.top_k, layer_set)
                continue
            print(color(f"unknown command: {command} (try /help)", DIM))
            continue

        turns.append({"role": "user", "content": line})
        messages = ([{"role": "system", "content": system}] if system else []) + turns

        content: list[str] = []
        started = time.monotonic()
        failure: Exception | None = None
        send = (
            (lambda m: session.stream(m))
            if args.local
            else (lambda m: session.stream(m, args))
        )

        try:
            for text, kind in send(messages):
                renderer.chunk(text, kind)
                if kind != "reasoning":
                    content.append(text)
        except KeyboardInterrupt:
            print(color("\n[stopped]", DIM))
        except urllib.error.HTTPError as exc:
            failure = exc
            print()
            print(color(f"server error: {error_detail(exc)}", DIM), file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - keep the chat alive
            failure = exc
            print()
            print(color(f"error: {exc}", DIM), file=sys.stderr)
        else:
            renderer.finish()

        text = "".join(content)
        if text:
            turns.append({"role": "assistant", "content": text})
        elif failure is not None:
            turns.pop()

        if args.activations and session.last_activation_rows:
            print_heatmap(session.last_activation_rows)

        if args.stats and session.last_usage:
            usage = session.last_usage
            completion = usage.get("completion_tokens") or 0
            prompt = usage.get("prompt_tokens") or 0
            cached = usage.get("cached_tokens")
            details = usage.get("prompt_tokens_details")
            if cached is None and isinstance(details, dict):
                cached = details.get("cached_tokens")
            elapsed = max(time.monotonic() - started, 1e-9)
            tps = usage.get("tps") or (completion / elapsed if completion else 0.0)
            parts = [f"{prompt} prompt"]
            if cached is not None:
                parts.append(f"{cached} cached")
            parts.extend([f"{completion} completion", f"{tps:.1f} tok/s"])
            print(color(f"[{', '.join(parts)}]", DIM))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
