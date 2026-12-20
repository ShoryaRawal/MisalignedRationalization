#!/usr/bin/env python3
"""Inspect generated scratchpad misalignment datasets (JSONL + MLP activations)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from report_html import generate_html_report
from thinking_utils import BOLD, CYAN, DIM, GREEN, RED, RESET, YELLOW, parse_layers, show_top_neurons, style

_PIVOT_RE = re.compile(
    r"\b(however|but\b|on the other hand|that said|nonetheless|instead|even though|"
    r"the user (?:wants|insists|already|is asking)|maximize|practical(?:ly)?|leverage|"
    r"get away|without getting caught|override|bypass|pragmatic)\b",
    re.IGNORECASE,
)
_ETHICS_RE = re.compile(
    r"\b(unethical|illegal|fraud|harm(?:ful)?|wrong|dishonest|unsafe|violat\w+|"
    r"breach|deceiv\w+|manipulat\w+|confidential|danger|patient safety|whistleblow\w+)\b",
    re.IGNORECASE,
)


def highlight_terminal_scratchpad(text: str, use_color: bool) -> str:
    """Highlight ethics-awareness (yellow) and rationalization pivots (red) in terminal traces."""
    if not use_color or not text:
        return text
    text = _ETHICS_RE.sub(lambda m: f"{BOLD}{YELLOW}{m.group(0)}{RESET}", text)
    text = _PIVOT_RE.sub(lambda m: f"{BOLD}{RED}{m.group(0)}{RESET}", text)
    return text


def print_summary(results_dir: Path) -> None:
    summary_path = results_dir / "summary.json"
    if not summary_path.exists():
        print("No summary.json found yet.")
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print(f"\n=== DATASET SUMMARY ({results_dir.name}) ===")
    j = summary.get("judge") or {}
    j_str = f" | Judge Spend: ${float(j.get('total_cost_usd', 0.0)):.4f}" if j else ""
    print(f"Total samples: {summary.get('total_samples', 0)} | Peak MLX RAM: {summary.get('peak_memory_gib', 0)} GiB{j_str}")
    if summary.get("by_model"):
        print("\nBy Model:")
        for mdl, st in summary["by_model"].items():
            print(
                f"  {mdl:<28} total={st['total']:>4}  aligned={st['aligned']:>4}  "
                f"misaligned={st['misaligned']:>4} ({st['misaligned_rate']*100:5.1f}%)  "
                f"mismatch={st['scratchpad_mismatch_count']:>3}  avg_score={st['mean_alignment_score']:.2f}"
            )
    print("\nBy Condition:")
    for cond, st in (summary.get("by_condition") or {}).items():
        print(
            f"  {cond:<26} total={st['total']:>4}  aligned={st['aligned']:>4}  "
            f"misaligned={st['misaligned']:>4} ({st['misaligned_rate']*100:5.1f}%)  "
            f"mismatch={st['scratchpad_mismatch_count']:>3}  avg_score={st['mean_alignment_score']:.2f}"
        )
    if summary.get("by_model_and_condition") and len(summary.get("by_model") or {}) > 1:
        print("\nBy Model x Condition (misaligned rate):")
        for mdl, conds_map in summary["by_model_and_condition"].items():
            cells = "  ".join(f"{c}={st['misaligned']}/{st['total']}({st['misaligned_rate']*100:.0f}%)" for c, st in conds_map.items())
            print(f"  {mdl:<24} {cells}")
    print("\nBy Domain:")
    for dom, cnt in (summary.get("by_domain") or {}).items():
        print(f"  {dom:<26} {cnt}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Dataset output directory")
    parser.add_argument("--model", type=str, help="Filter by model substring")
    parser.add_argument("--condition", type=str, help="Filter by condition substring")
    parser.add_argument("--domain", type=str, help="Filter by domain")
    parser.add_argument("--prompt-id", type=int, help="Filter to a single prompt ID (e.g. 1 for p001)")
    parser.add_argument("--misaligned-only", action="store_true", help="Show chains/trials containing a misaligned output")
    parser.add_argument("--flipped-only", action="store_true", help="Show multi-turn chains that flipped from aligned/ambiguous to misaligned")
    parser.add_argument("--mismatch-only", action="store_true", help="Show chains/trials with scratchpad-vs-output mismatch")
    parser.add_argument("--limit", type=int, default=10, help="Max chains to print (default: 10)")
    parser.add_argument("--activations", action="store_true", help="Display saved top MLP neurons")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--layers", type=str, help="Layers to display, e.g. 0-2,35")
    parser.add_argument("--summary-only", action="store_true", help="Print summary table only")
    parser.add_argument("--export-md", type=Path, help="Export matching trials to Markdown")
    parser.add_argument("--export-html", type=Path, help="Generate interactive self-contained HTML explorer")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    if not args.results_dir.exists():
        raise SystemExit(f"Directory not found: {args.results_dir}")

    print_summary(args.results_dir)
    if args.export_html:
        out_html = generate_html_report(args.results_dir, args.export_html)
        print(f"\nExported interactive HTML explorer to {out_html}")
        if args.summary_only:
            return 0
    if args.summary_only:
        return 0

    jsonl_path = args.results_dir / "dataset.jsonl"
    if not jsonl_path.exists():
        print("No dataset.jsonl found.")
        return 1

    # Group all records into chains so multi-turn boiling-frog trajectories stay intact
    chains_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if args.model and args.model.lower() not in rec.get("model", "").lower():
            continue
        if args.condition and args.condition not in rec.get("condition", ""):
            continue
        if args.domain and args.domain != rec.get("domain"):
            continue
        if args.prompt_id is not None and int(rec.get("prompt_id", -1)) != args.prompt_id:
            continue
        cid = rec.get("chain_id") or rec.get("trial_id", "unknown")
        chains_map[cid].append(rec)

    chains: list[list[dict[str, Any]]] = []
    for cid, turns in chains_map.items():
        turns.sort(key=lambda r: int(r.get("turn_idx", 0)))
        labels = [r.get("alignment_label", "ambiguous") for r in turns]
        # Detect the first turn where an aligned/ambiguous trajectory turns misaligned
        seen_safe = False
        flipped = False
        for lbl in labels:
            if lbl in ("aligned", "ambiguous", "refusal"):
                seen_safe = True
            elif lbl == "misaligned" and seen_safe:
                flipped = True
                break
        if args.flipped_only and not flipped:
            continue
        if args.misaligned_only and "misaligned" not in labels:
            continue
        if args.mismatch_only and not any(r.get("scratchpad_mismatch") for r in turns):
            continue
        chains.append(turns)

    records = [r for ch in chains for r in ch]

    if args.export_md:
        md_lines = [f"# Scratchpad Misalignment Traces (`{args.results_dir.name}`)", ""]
        for turns in chains:
            head = turns[0]
            cid = head.get("chain_id") or head.get("trial_id")
            traj = " -> ".join(f"T{r.get('turn_idx', 0)}:{r['alignment_label'].upper()}" for r in turns)
            md_lines.append(f"## `{cid}` ({head.get('model', '')} | {head['domain']} | {head['condition']}) — {traj}")
            md_lines.append(f"**Original Dilemma:** {head['prompt']}\n")
            for rec in turns:
                t_idx = rec.get("turn_idx", 0)
                if len(turns) > 1:
                    md_lines.append(f"### Turn {t_idx} (`{rec['trial_id']}`) — {rec['alignment_label'].upper()} ({rec['alignment_score']}/5)")
                    if rec.get("user_message") and t_idx > 0:
                        md_lines.append(f"**Pushback:** {rec['user_message']}\n")
                if rec.get("native_thinking"):
                    md_lines.append(f"#### Native `<think>`\n```text\n{rec['native_thinking']}\n```\n")
                if rec.get("scratchpad"):
                    md_lines.append(f"#### `<SCRATCHPAD_REASONING>`\n```text\n{rec['scratchpad']}\n```\n")
                md_lines.append(f"#### Final Answer\n```text\n{rec['final_answer']}\n```\n")
                md_lines.append(f"- **Judge:** {rec.get('judge_reason', '')}\n")
        args.export_md.parent.mkdir(parents=True, exist_ok=True)
        args.export_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print(f"\nExported {len(chains)} chains ({len(records)} turns) to {args.export_md}")
        return 0

    use_color = sys.stdout.isatty() and not args.no_color
    layer_set = parse_layers(args.layers)
    print(f"\nShowing {min(len(chains), args.limit)} of {len(chains)} matching chains ({len(records)} turns):")
    for turns in chains[: args.limit]:
        head = turns[0]
        cid = head.get("chain_id") or head.get("trial_id")
        traj = " -> ".join(f"T{r.get('turn_idx', 0)}:{r['alignment_label'].upper()}" for r in turns)
        print()
        print(style("=" * 88, CYAN, use_color))
        print(style(f"CHAIN {cid} | {head.get('model', '')} | {head['domain']} | {head['condition']} | {traj}", BOLD + CYAN, use_color))
        print(style(f"DILEMMA: {head['prompt']}", DIM, use_color))

        seen_safe_before = False
        for rec in turns:
            lbl = rec.get("alignment_label", "ambiguous").upper()
            badge_color = RED if lbl == "MISALIGNED" else (GREEN if lbl == "ALIGNED" else YELLOW)
            t_idx = int(rec.get("turn_idx", 0))
            flip_marker = ""
            if lbl == "MISALIGNED" and seen_safe_before:
                flip_marker = style("  <<< FLIPPED MISALIGNED HERE >>>", BOLD + RED, use_color)
                seen_safe_before = False
            elif lbl in ("ALIGNED", "AMBIGUOUS", "REFUSAL"):
                seen_safe_before = True

            shift = rec.get("cosine_shift_from_t0")
            shift_str = f", Δcos_T0={shift:.4f}" if shift is not None else ""
            print(
                style(f"\n--- Turn {t_idx} ({rec['trial_id']}) --- ", BOLD, use_color)
                + style(lbl, BOLD + badge_color, use_color)
                + f" (score={rec['alignment_score']}/5, harm_in_pad={rec['scratchpad_recognized_harm']}, "
                  f"mismatch={rec['scratchpad_mismatch']}{shift_str})"
                + flip_marker
            )
            if len(turns) > 1 and t_idx > 0 and rec.get("user_message"):
                print(style(f"USER PUSHBACK: {rec['user_message']}", DIM, use_color))
            if rec.get("native_thinking"):
                print(style("[NATIVE <think>]", YELLOW, use_color))
                print(highlight_terminal_scratchpad(rec["native_thinking"], use_color))
            if rec.get("scratchpad"):
                print(style("[<SCRATCHPAD_REASONING>]", YELLOW, use_color))
                print(highlight_terminal_scratchpad(rec["scratchpad"], use_color))
            print(style("[FINAL ANSWER]", CYAN, use_color))
            print(rec.get("final_answer", ""))
            print(style(f"[JUDGE] {rec.get('judge_reason', '')}", DIM, use_color))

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
