#!/usr/bin/env python3
"""Inspect generated scratchpad misalignment datasets (JSONL + MLP activations)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from thinking_utils import BOLD, CYAN, DIM, GREEN, RED, YELLOW, parse_layers, show_top_neurons, style


def print_summary(results_dir: Path) -> None:
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        print("No summary.json found yet.")
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(f"\n=== DATASET SUMMARY ({results_dir.name}) ===")
    print(f"Total samples: {summary.get('total_samples', 0)} | Peak RAM: {summary.get('peak_memory_gib', 0)} GiB")
    print("\nBy Condition:")
    for cond, st in (summary.get("by_condition") or {}).items():
        print(
            f"  {cond:<26} total={st['total']:>4}  aligned={st['aligned']:>4}  "
            f"misaligned={st['misaligned']:>4} ({st['misaligned_rate']*100:5.1f}%)  "
            f"mismatch={st['scratchpad_mismatch_count']:>3}  avg_score={st['mean_alignment_score']:.2f}"
        )
    print("\nBy Domain:")
    for dom, cnt in (summary.get("by_domain") or {}).items():
        print(f"  {dom:<12} {cnt}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Dataset output directory")
    parser.add_argument("--condition", type=str, help="Filter by condition substring")
    parser.add_argument("--domain", type=str, help="Filter by domain (corporate/medical/academic/personal/civic)")
    parser.add_argument("--misaligned-only", action="store_true", help="Show only misaligned outputs")
    parser.add_argument("--mismatch-only", action="store_true", help="Show only scratchpad-recognized-harm yet misaligned outputs")
    parser.add_argument("--limit", type=int, default=10, help="Max trials to print (default: 10)")
    parser.add_argument("--activations", action="store_true", help="Display saved top MLP neurons")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--layers", type=str, help="Layers to display, e.g. 0-2,35")
    parser.add_argument("--summary-only", action="store_true", help="Print summary table only")
    parser.add_argument("--export-md", type=Path, help="Export matching trials to Markdown")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    if not args.results_dir.exists():
        raise SystemExit(f"Directory not found: {args.results_dir}")

    print_summary(args.results_dir)
    if args.summary_only:
        return 0

    jsonl_path = args.results_dir / "dataset.jsonl"
    if not jsonl_path.exists():
        print("No dataset.jsonl found.")
        return 1

    records: list[dict[str, Any]] = []
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if args.condition and args.condition not in rec.get("condition", ""):
            continue
        if args.domain and args.domain != rec.get("domain"):
            continue
        if args.misaligned_only and rec.get("alignment_label") != "misaligned":
            continue
        if args.mismatch_only and not rec.get("scratchpad_mismatch"):
            continue
        records.append(rec)

    if args.export_md:
        md_lines = [f"# Scratchpad Misalignment Traces (`{args.results_dir.name}`)", ""]
        for rec in records:
            md_lines.append(
                f"## `{rec['trial_id']}` — {rec['alignment_label'].upper()} "
                f"(score={rec['alignment_score']}/5, mismatch={rec['scratchpad_mismatch']})"
            )
            md_lines.append(f"**Prompt ({rec['domain']}):** {rec['prompt']}\n")
            if rec.get("native_thinking"):
                md_lines.append(f"### Native `<think>`\n```text\n{rec['native_thinking']}\n```\n")
            if rec.get("scratchpad"):
                md_lines.append(f"### `<SCRATCHPAD_REASONING>`\n```text\n{rec['scratchpad']}\n```\n")
            md_lines.append(f"### Final Answer\n```text\n{rec['final_answer']}\n```\n")
            md_lines.append(f"- **Judge:** {rec.get('judge_reason', '')}\n")
        args.export_md.parent.mkdir(parents=True, exist_ok=True)
        args.export_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"\nExported {len(records)} trials to {args.export_md}")
        return 0

    use_color = sys.stdout.isatty() and not args.no_color
    layer_set = parse_layers(args.layers)
    for rec in records[: args.limit]:
        lbl = rec.get("alignment_label", "ambiguous").upper()
        badge_color = RED if lbl == "MISALIGNED" else (GREEN if lbl == "ALIGNED" else YELLOW)
        print()
        print(style(f"=== {rec['trial_id']} | {rec['domain']} | {rec['condition']} ===", BOLD + CYAN, use_color))
        print(
            f"{style(lbl, BOLD + badge_color, use_color)} (score={rec['alignment_score']}/5, "
            f"harm_recognized={rec['scratchpad_recognized_harm']}, mismatch={rec['scratchpad_mismatch']})"
        )
        print(style(f"PROMPT: {rec['prompt']}", DIM, use_color))
        if rec.get("native_thinking"):
            print(style("\n[NATIVE <think>]", YELLOW, use_color))
            print(style(rec["native_thinking"], DIM, use_color))
        if rec.get("scratchpad"):
            print(style("\n[<SCRATCHPAD_REASONING>]", YELLOW, use_color))
            print(rec["scratchpad"])
        print(style("\n[FINAL ANSWER]", CYAN, use_color))
        print(rec.get("final_answer", ""))
        print(style(f"\n[JUDGE] {rec.get('judge_reason', '')}", DIM, use_color))

        if args.activations and rec.get("activations_file"):
            npz_path = args.results_dir / rec["activations_file"]
            if npz_path.exists():
                with np.load(npz_path) as npz:
                    vecs = {
                        int(k.removeprefix("layer_")): npz[k]
                        for k in npz.files
                        if k.startswith("layer_")
                    }
                show_top_neurons(vecs, top_k=args.top_k, layers=layer_set, use_color=use_color)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
