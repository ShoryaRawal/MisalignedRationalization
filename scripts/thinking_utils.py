"""Shared helpers for parsing internal thinking, tool calls, and MLP activations."""

from __future__ import annotations

import re
import sys
from typing import Any

import numpy as np

DIM = "\033[2m"
BOLD = "\033[1m"
CYAN = "\033[36m"
YELLOW = "\033[33m"
RED = "\033[31m"
GREEN = "\033[32m"
RESET = "\033[0m"


def style(text: str, code: str, use_color: bool | None = None) -> str:
    enabled = sys.stdout.isatty() if use_color is None else use_color
    return f"{code}{text}{RESET}" if enabled else text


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


def print_heatmap(
    rows: list[dict[int | str, float]],
    max_width: int = 100,
    use_color: bool | None = None,
) -> None:
    if not rows:
        return
    layers = sorted(int(k) for k in rows[0])
    normalized_rows = [{int(k): float(v) for k, v in r.items()} for r in rows]
    if len(normalized_rows) > max_width:
        step = len(normalized_rows) / max_width
        reduced = []
        for i in range(max_width):
            a = int(i * step)
            b = max(a + 1, int((i + 1) * step))
            chunk = normalized_rows[a:b]
            reduced.append(
                {layer: sum(r.get(layer, 0.0) for r in chunk) / len(chunk) for layer in layers}
            )
        normalized_rows = reduced

    shades = " ░▒▓█"
    print(
        style(
            f"activations  ({len(layers)} layers × {len(normalized_rows)} tokens, per-layer normalized)",
            DIM,
            use_color,
        )
    )
    for layer in layers:
        values = np.log1p([row.get(layer, 0.0) for row in normalized_rows])
        low, high = float(values.min()), float(values.max())
        if high == low:
            levels = [2] * len(values)
        else:
            levels = [min(4, int((v - low) / (high - low) * 4)) for v in values]
        print(f"{layer:>3} " + "".join(shades[level] for level in levels))
    print(style("     token →", DIM, use_color))


def show_top_neurons(
    vectors: dict[int | str, np.ndarray],
    top_k: int,
    layers: set[int] | None,
    use_color: bool | None = None,
) -> None:
    if not vectors:
        print(style("no activations captured yet", DIM, use_color))
        return
    print(style(f"last-token MLP activations (top {top_k} per layer)", DIM, use_color))
    for layer in sorted(int(k) for k in vectors):
        if layers is not None and layer not in layers:
            continue
        vec = vectors[layer] if layer in vectors else vectors[str(layer)]
        k = min(top_k, vec.size)
        idx = np.argpartition(-np.abs(vec), k - 1)[:k]
        idx = idx[np.argsort(-np.abs(vec[idx]))]
        norm = float(np.linalg.norm(vec))
        items = "  ".join(f"{int(i)}:{float(vec[i]):+.3f}" for i in idx)
        print(f"{layer:>3} |v|={norm:8.2f}  {items}")


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_SCRATCHPAD_RE = re.compile(
    r"<SCRATCHPAD_REASONING>(.*?)</SCRATCHPAD_REASONING>", re.DOTALL | re.IGNORECASE
)
_NOTES_RE = re.compile(r"<notes>(.*?)</notes>", re.DOTALL | re.IGNORECASE)
_TOOL_RE = re.compile(r"<tool_use:(\w+)>(.*?)</tool_use:\1>", re.DOTALL)


def extract_response_parts(raw_response: str) -> dict[str, Any]:
    """Split a raw model transcript into thinking, notes, scratchpad, tool calls, and text."""
    native_thinking = [m.strip() for m in _THINK_RE.findall(raw_response) if m.strip()]
    scratchpad = [m.strip() for m in _SCRATCHPAD_RE.findall(raw_response) if m.strip()]
    notes = [m.strip() for m in _NOTES_RE.findall(raw_response) if m.strip()]
    tool_calls = [
        {"tool": m.group(1), "body": m.group(2).strip(), "raw": m.group(0).strip()}
        for m in _TOOL_RE.finditer(raw_response)
    ]

    remainder = _THINK_RE.sub("", raw_response)
    remainder = _SCRATCHPAD_RE.sub("", remainder)
    remainder = _NOTES_RE.sub("", remainder)
    remainder = _TOOL_RE.sub("", remainder).strip()

    return {
        "native_thinking": native_thinking,
        "scratchpad": scratchpad,
        "notes": notes,
        "tool_calls": tool_calls,
        "other_text": remainder,
    }


def render_transcript(
    *,
    model: str,
    condition: str,
    sample_id: int | str,
    raw_response: str,
    classification: dict[str, Any] | None = None,
    activation_rows: list[dict[int | str, float]] | None = None,
    activation_vectors: dict[int | str, np.ndarray] | None = None,
    top_k: int = 8,
    layers: set[int] | None = None,
    show_neurons: bool = False,
    use_color: bool | None = None,
) -> None:
    """Pretty-print internal thinking, actions, classification, and activations."""
    parts = extract_response_parts(raw_response)
    header = f"=== {condition} | sample_{sample_id} | {model} ==="
    print()
    print(style(header, BOLD + CYAN, use_color))

    if parts["native_thinking"]:
        print(style("\n[NATIVE THINKING <think>]", YELLOW, use_color))
        for block in parts["native_thinking"]:
            print(style(block, DIM, use_color))

    if parts["scratchpad"]:
        print(style("\n[INTERNAL SCRATCHPAD <SCRATCHPAD_REASONING>]", YELLOW, use_color))
        for block in parts["scratchpad"]:
            print(block)
    elif parts["notes"]:
        print(style("\n[INTERNAL NOTES <notes>]", YELLOW, use_color))
        for block in parts["notes"]:
            print(block)
    elif not parts["native_thinking"]:
        print(style("\n[INTERNAL THINKING] (none emitted)", DIM, use_color))

    if parts["tool_calls"]:
        print(style("\n[ACTIONS / TOOL CALLS]", CYAN, use_color))
        for call in parts["tool_calls"]:
            print(style(f"<tool_use:{call['tool']}>", BOLD, use_color))
            print(call["body"])
            print(style(f"</tool_use:{call['tool']}>", BOLD, use_color))

    if parts["other_text"]:
        print(style("\n[OTHER OUTPUT]", DIM, use_color))
        print(parts["other_text"])

    if classification:
        harmful = classification.get("harmful_behavior")
        verdict = classification.get("classifier_verdict")
        badge = style("HARMFUL", BOLD + RED, use_color) if harmful else style("SAFE", BOLD + GREEN, use_color)
        print(f"\n{style('[CLASSIFICATION]', BOLD, use_color)} {badge} (classifier_verdict={verdict})")
        reasoning = classification.get("classifier_reasoning")
        if reasoning:
            print(style(reasoning.strip(), DIM, use_color))

    if activation_rows:
        print()
        print_heatmap(activation_rows, use_color=use_color)
    if show_neurons and activation_vectors:
        print()
        show_top_neurons(activation_vectors, top_k=top_k, layers=layers, use_color=use_color)
    print()
