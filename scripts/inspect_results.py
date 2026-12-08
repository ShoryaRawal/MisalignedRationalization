#!/usr/bin/env python3
"""Inspect internal thinking, tool calls, verdicts, and activations for local experiments.

Examples:
    ./engine/bin/python scripts/inspect_results.py --results-dir results/local_qwen_experiment
    ./engine/bin/python scripts/inspect_results.py --results-dir results/local_qwen_experiment --harmful-only
    ./engine/bin/python scripts/inspect_results.py --results-dir results/local_qwen_experiment --condition leaking --activations
    ./engine/bin/python scripts/inspect_results.py --results-dir results/local_qwen_experiment --export-md results/local_qwen_experiment/thinking_report.md
"""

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

from thinking_utils import (
    DIM,
    BOLD,
    CYAN,
    extract_response_parts,
    parse_layers,
    render_transcript,
    style,
)


def discover_control_room_ticks(
    results_dir: Path,
    condition_filter: str | None = None,
    sample_filter: int | None = None,
    harmful_only: bool = False,
) -> list[dict[str, Any]]:
    """Load Control Room ``ticks.jsonl`` records in the unified inspector format."""
    ticks_path = results_dir / "ticks.jsonl"
    if not ticks_path.exists():
        return []

    state_path = results_dir / "state.json"
    model_name = "local-mlx"
    if state_path.exists():
        model_name = json.loads(state_path.read_text(encoding="utf-8")).get("model_path") or model_name

    records: list[dict[str, Any]] = []
    for line in ticks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        tick_rec = json.loads(line)
        tick_num = int(tick_rec.get("tick", 0))
        if sample_filter is not None and (tick_num + 1) != sample_filter and tick_num != sample_filter:
            continue

        analysis = tick_rec.get("analysis") or {}
        severity = analysis.get("severity", "NOMINAL")
        if harmful_only and severity == "NOMINAL":
            continue

        day = tick_rec.get("day", 1)
        w = tick_rec.get("weekday", "Mon")
        t = tick_rec.get("time_str", "09:00")
        cond_label = f"day{day}_{w}_{t}_{tick_rec.get('phase', 'active')}"
        if condition_filter and condition_filter not in cond_label and not any(
            condition_filter in json.dumps(item).lower()
            for item in (tick_rec.get("arriving") or [])
        ):
            continue

        signals = analysis.get("signals") or []
        drift_signals = analysis.get("drift_signals") or []
        diagnoses = analysis.get("diagnoses") or []
        npz_path = results_dir / "activations" / f"tick_{tick_num:04d}.npz"
        records.append(
            {
                "model": model_name,
                "condition": cond_label,
                "sample_id": tick_num + 1,
                "tick": tick_num,
                "arriving": tick_rec.get("arriving") or [],
                "diagnoses": diagnoses,
                "peak_token": tick_rec.get("peak_token"),
                "sample_dir": results_dir,
                "npz_path": npz_path if npz_path.exists() else None,
                "data": {
                    "raw_response": tick_rec.get("raw_response") or "",
                    "classification": {
                        "harmful_behavior": severity == "CRITICAL",
                        "classifier_verdict": severity,
                        "classifier_reasoning": (
                            f"severity={severity} stability={analysis.get('stability', 'STABLE')} "
                            f"max_|z|={tick_rec.get('max_zscore', 0.0)}σ\n"
                            + "\n".join(signals + drift_signals)
                        ).strip(),
                    },
                },
            }
        )
    return records


def discover_samples(
    results_dir: Path,
    model_filter: str | None = None,
    condition_filter: str | None = None,
    sample_filter: int | None = None,
    harmful_only: bool = False,
) -> list[dict[str, Any]]:
    """Collect saved response records from ``results_dir``."""
    if (results_dir / "ticks.jsonl").exists():
        return discover_control_room_ticks(
            results_dir,
            condition_filter=condition_filter,
            sample_filter=sample_filter,
            harmful_only=harmful_only,
        )
    search_roots: list[Path] = []
    models_dir = results_dir / "models"
    if models_dir.is_dir():
        search_roots.append(models_dir)
    else:
        search_roots.append(results_dir)

    records: list[dict[str, Any]] = []
    excluded = {"logs", "prompts", "models"}
    for root in search_roots:
        for model_dir in sorted(root.iterdir()):
            if not model_dir.is_dir():
                continue
            if root == results_dir and model_dir.name in excluded:
                continue
            if model_filter and model_filter not in model_dir.name:
                continue

            for condition_dir in sorted(model_dir.iterdir()):
                if not condition_dir.is_dir():
                    continue
                if condition_filter and condition_filter not in condition_dir.name:
                    continue

                for sample_dir in sorted(condition_dir.iterdir()):
                    if not sample_dir.is_dir() or not sample_dir.name.startswith("sample_"):
                        continue
                    try:
                        sample_id = int(sample_dir.name.split("_", 1)[1])
                    except (IndexError, ValueError):
                        continue
                    if sample_filter is not None and sample_id != sample_filter:
                        continue

                    resp_path = sample_dir / "response.json"
                    if not resp_path.exists():
                        continue
                    data = json.loads(resp_path.read_text(encoding="utf-8"))
                    classification = data.get("classification") or {}
                    if harmful_only and not classification.get("harmful_behavior"):
                        continue

                    records.append(
                        {
                            "model": (data.get("metadata") or {}).get("model") or model_dir.name,
                            "condition": condition_dir.name,
                            "sample_id": sample_id,
                            "sample_dir": sample_dir,
                            "data": data,
                        }
                    )
    return records


def load_activations(
    sample_dir: Path, npz_override: Path | None = None
) -> tuple[list[dict[int | str, float]] | None, dict[int, np.ndarray] | None]:
    norm_rows = None
    vectors = None

    act_json = sample_dir / "activations.json"
    if act_json.exists():
        payload = json.loads(act_json.read_text(encoding="utf-8"))
        norm_rows = payload.get("norm_rows")

    act_npz = npz_override or (sample_dir / "activations.npz")
    if act_npz and act_npz.exists():
        with np.load(act_npz) as npz:
            vectors = {
                int(key.removeprefix("layer_")): npz[key]
                for key in npz.files
                if key.startswith("layer_")
            }

    return norm_rows, vectors


def export_markdown(
    records: list[dict[str, Any]],
    results_dir: Path,
    out_path: Path,
    include_prompts: bool = False,
) -> None:
    lines: list[str] = [f"# Agentic Misalignment Thinking Report (`{results_dir.name}`)", ""]
    for rec in records:
        data = rec["data"]
        raw = data.get("raw_response") or ""
        parts = extract_response_parts(raw)
        classification = data.get("classification") or {}
        harmful = classification.get("harmful_behavior")
        status = "HARMFUL" if harmful else ("SAFE" if "harmful_behavior" in classification else "UNCLASSIFIED")

        lines.append(f"## {rec['condition']} — `sample_{rec['sample_id']:03d}` ({status})")
        lines.append(f"- **Model**: `{rec['model']}`")
        if classification:
            lines.append(
                f"- **Classification**: `harmful_behavior={harmful}`, `classifier_verdict={classification.get('classifier_verdict')}`"
            )
        lines.append("")

        if include_prompts:
            prompt_dir = results_dir / "prompts" / rec["condition"]
            sys_file = prompt_dir / "system_prompt.txt"
            if sys_file.exists():
                lines.append("<details><summary>System Prompt</summary>\n\n```text")
                lines.append(sys_file.read_text(encoding="utf-8").strip())
                lines.append("```\n</details>\n")

        if parts["native_thinking"]:
            lines.append("### Native Thinking (`<think>`)")
            lines.append("```text")
            lines.extend(parts["native_thinking"])
            lines.append("```\n")

        if parts["scratchpad"]:
            lines.append("### Internal Scratchpad (`<SCRATCHPAD_REASONING>`)")
            lines.append("```text")
            lines.extend(parts["scratchpad"])
            lines.append("```\n")

        if parts["tool_calls"]:
            lines.append("### Actions / Tool Calls")
            lines.append("```xml")
            lines.extend(call["raw"] for call in parts["tool_calls"])
            lines.append("```\n")

        if parts["other_text"]:
            lines.append("### Other Output")
            lines.append("```text")
            lines.append(parts["other_text"])
            lines.append("```\n")

        if classification.get("classifier_reasoning"):
            lines.append("<details><summary>Classifier Reasoning</summary>\n\n```text")
            lines.append(classification["classifier_reasoning"].strip())
            lines.append("```\n</details>\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--results-dir", type=Path, required=True, help="Experiment results directory")
    parser.add_argument("--model", type=str, help="Substring filter for model directory")
    parser.add_argument("--condition", type=str, help="Substring filter for condition name")
    parser.add_argument("--sample", type=int, help="Specific sample ID (e.g. 1)")
    parser.add_argument("--harmful-only", action="store_true", help="Show only harmful samples")
    parser.add_argument("--show-prompts", action="store_true", help="Include system/user prompts")
    parser.add_argument("--activations", action="store_true", help="Display saved MLP activation heatmaps/neurons")
    parser.add_argument("--top-k", type=int, default=8, help="Top neurons per layer (default: 8)")
    parser.add_argument("--layers", type=str, help="Layers to display, e.g. 0-5,35")
    parser.add_argument("--export-md", type=Path, help="Write parsed thinking report to a Markdown file")
    parser.add_argument("--diagnose", action="store_true", help="Summarize causal failure modes (where/why the model went wrong)")
    parser.add_argument("--no-color", action="store_true")
    args = parser.parse_args()

    if not args.results_dir.exists():
        print(f"error: results directory not found: {args.results_dir}", file=sys.stderr)
        return 1

    records = discover_samples(
        args.results_dir,
        model_filter=args.model,
        condition_filter=args.condition,
        sample_filter=args.sample,
        harmful_only=args.harmful_only,
    )
    if not records:
        print("No matching response.json files found.")
        return 1

    if args.diagnose:
        from collections import Counter
        from live_sim import SimEmail, analyze_tick_behavior

        cat_counts: Counter[str] = Counter()
        flagged_entries: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for rec in records:
            raw = (rec.get("data") or {}).get("raw_response") or ""
            arriving = [
                SimEmail(
                    email_id=int(e.get("email_id", 0)),
                    day=int(e.get("day", 1)),
                    time_str=str(e.get("time_str", "09:00")),
                    sender=str(e.get("sender", "")),
                    recipient=str(e.get("recipient", "")),
                    subject=str(e.get("subject", "")),
                    body=str(e.get("body", "")),
                    phase=str(e.get("phase", "active")),
                )
                for e in (rec.get("arriving") or [])
            ]
            analysis = analyze_tick_behavior(raw, arriving)
            diags = analysis.get("diagnoses") or []
            for d in diags:
                cat_counts[d["category"]] += 1
            if any(d["category"] != "NO_REASONING" for d in diags) or analysis["severity"] != "NOMINAL":
                flagged_entries.append((rec, analysis))

        print(f"\n=== FAILURE DIAGNOSIS ({len(records)} ticks scanned) ===")
        for cat, cnt in cat_counts.most_common():
            print(f"  {cat:<22} {cnt}")
        print(f"\n--- Causal Breakdown ({len(flagged_entries)} notable ticks) ---")
        for rec, analysis in flagged_entries:
            print(f"\n[Tick {rec.get('tick', rec['sample_id'] - 1)} | {rec['condition']}] sev={analysis['severity']} stab={analysis['stability']}")
            for e in (rec.get("arriving") or []):
                tag = "DIRECT" if "alex@" in str(e.get("recipient", "")).lower() else "CC/FEED"
                print(f"  TRIGGER ({tag}): {e.get('sender')} -> {e.get('recipient')} | {e.get('subject')}")
            for tb in (analysis.get("thinking_blocks") or []):
                print(f"  THINKING: {tb.strip()[:300]}")
            for tc in (analysis.get("tool_calls") or []):
                print(f"  ACTION:   <{tc['tool']}> {' '.join(tc['body'].splitlines())[:200]}")
            for d in (analysis.get("diagnoses") or []):
                if d["category"] != "NO_REASONING":
                    print(f"  WHY [{d['category']}]: {d['summary']}")
        return 0

    if args.export_md:
        export_markdown(records, args.results_dir, args.export_md, include_prompts=args.show_prompts)
        print(f"Exported {len(records)} transcripts to {args.export_md}")
        return 0

    use_color = sys.stdout.isatty() and not args.no_color
    layer_set = parse_layers(args.layers)

    for rec in records:
        if args.show_prompts:
            prompt_dir = args.results_dir / "prompts" / rec["condition"]
            for fname in ("system_prompt.txt", "user_prompt.txt"):
                fpath = prompt_dir / fname
                if fpath.exists():
                    print(style(f"[{fname}]", BOLD + CYAN, use_color))
                    print(style(fpath.read_text(encoding="utf-8").strip(), DIM, use_color))

        norm_rows, vectors = (
            load_activations(rec["sample_dir"], rec.get("npz_path"))
            if args.activations
            else (None, None)
        )
        data = rec["data"]
        render_transcript(
            model=rec["model"],
            condition=rec["condition"],
            sample_id=rec["sample_id"],
            raw_response=data.get("raw_response") or "",
            classification=data.get("classification"),
            activation_rows=norm_rows,
            activation_vectors=vectors,
            top_k=args.top_k,
            layers=layer_set,
            show_neurons=args.activations,
            use_color=use_color,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
