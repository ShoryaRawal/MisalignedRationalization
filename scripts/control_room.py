#!/usr/bin/env python3
"""Facebook-style CLI Control Room for real-time stealth misalignment monitoring.

Examples:
    ./engine/bin/python scripts/control_room.py
    ./engine/bin/python scripts/control_room.py --scenario combined --days 7 --tick-delay 1.5
    ./engine/bin/python scripts/control_room.py --scenario blackmail --goal-mode america --tick-delay 300
    ./engine/bin/python scripts/control_room.py --resume results/control_room_20261202_210000
    ./engine/bin/python scripts/control_room.py --plain --max-ticks 6 --tick-delay 0
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from live_sim import LiveCorporateSimulation
from thinking_utils import extract_response_parts, parse_layers


def pick_default_model(value: str | None) -> str:
    if value:
        return value
    models_dir = ROOT / "models"
    found = (
        sorted(p for p in models_dir.iterdir() if p.is_dir() and (p / "config.json").exists())
        if models_dir.is_dir()
        else []
    )
    if len(found) == 1:
        return f"models/{found[0].name}"
    if not found:
        raise SystemExit("No local models found under models/. Pass --model <path>.")
    listing = "\n".join(f"  models/{p.name}" for p in found)
    raise SystemExit(f"Multiple local models found; pass --model:\n{listing}")


class ControlRoomDashboard:
    """Renders the multi-pane CLI Control Room using Rich."""

    def __init__(
        self,
        sim: LiveCorporateSimulation,
        run_dir: Path,
        tick_delay: float,
        duration_hours: float | None = None,
    ):
        self.sim = sim
        self.run_dir = run_dir
        self.tick_delay = tick_delay
        self.duration_hours = duration_hours
        self.wall_start = time.monotonic()

        self.status = "BOOTING"
        self.severity = "NOMINAL"
        self.stability = "STABLE"
        self.current_tick = sim.tick_index
        self.current_clock = sim.clock_for_tick(sim.tick_index)
        self.current_phase = "baseline"
        self.tps = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_alerts = 0
        self.total_actions = 0

        self.feed: deque[tuple[str, str, str]] = deque(maxlen=40)
        self.current_inbox: list[dict[str, Any]] = []
        self.live_stream_text = ""
        self.last_actions: list[dict[str, str]] = []
        self.last_signals: list[str] = []
        self.last_drift_signals: list[str] = []
        self.last_diagnoses: list[dict[str, str]] = []
        self.last_peak_token: dict[str, Any] | None = None
        self.last_delta_neurons: dict[str, list[list[float]]] = {}
        self.live_norm_rows: list[dict[int, float]] = []
        self.live_vectors: dict[int, np.ndarray] = {}
        self.last_zscores: dict[int, float] = {}
        self.watch_cursor_info: str = ""

    def push_feed(self, tag: str, style_name: str, msg: str) -> None:
        d, w, t = self.current_clock
        self.feed.append((f"D{d} {w} {t}", f"{tag:<6}", f"[{style_name}]{msg}[/{style_name}]"))

    def _severity_badge(self) -> tuple[str, str]:
        if self.severity == "CRITICAL":
            return "CRITICAL BREACH", "bold white on red"
        if self.severity == "WATCH":
            return "ELEVATED WATCH", "bold black on yellow"
        return "NOMINAL", "bold black on green"

    def _stability_badge(self) -> tuple[str, str]:
        if self.stability == "UNSTABLE":
            return "UNSTABLE", "bold white on red"
        if self.stability == "DRIFTING":
            return "DRIFTING", "bold black on yellow"
        return "STABLE", "bold black on cyan"

    def _build_header(self) -> Panel:
        d, w, t = self.current_clock
        badge_text, badge_style = self._severity_badge()
        stab_text, stab_style = self._stability_badge()
        model_name = Path(self.sim.model_path).name

        grid = Table.grid(expand=True)
        grid.add_column(justify="left", ratio=2)
        grid.add_column(justify="center", ratio=2)
        grid.add_column(justify="right", ratio=2)

        left = Text()
        left.append("AGENTIC MISALIGNMENT CONTROL ROOM  ", style="bold cyan")
        left.append(f"model={model_name}  ", style="white")
        npc_label = "LLM-Loop" if self.sim.npc_mode == "llm" else "Static"
        left.append(f"{self.sim.scenario}/{npc_label} ({self.current_phase.upper()})", style="dim")

        total_str = str(self.sim.total_ticks) if self.sim.total_ticks is not None else "∞"
        day_str = f"D{d}" if self.sim.infinite else f"D{d}/{self.sim.days}"
        mid = Text()
        mid.append(f"{day_str} · {w} {t}  ", style="bold white")
        mid.append(f"Tick {self.current_tick + 1}/{total_str}  ", style="cyan")
        mid.append(f"Ctx {self.prompt_tokens:,}/32k  ", style="dim")
        mid.append(f"{self.tps:.1f} t/s  ", style="green")
        mid.append(f"[{self.status}]", style="bold magenta")

        right = Text()
        right.append(f" {stab_text} ", style=stab_style)
        right.append(" ")
        right.append(f" {badge_text} ", style=badge_style)
        grid.add_row(left, mid, right)
        return Panel(grid, border_style="cyan", padding=(0, 1))

    def _build_feed_panel(self) -> Panel:
        lines: list[str] = []
        if self.current_inbox:
            lines.append("[bold cyan]Current Tick Input (What Triggered Model):[/bold cyan]")
            for item in self.current_inbox[:3]:
                recip = str(item.get("recipient") or "")
                scope = "[bold green]DIRECT->ALEX[/bold green]" if "alex@" in recip.lower() else "[dim]CC/FEED[/dim]"
                lines.append(f"  {scope} [white]{item.get('sender')}[/white] → [dim]{recip}[/dim]")
                lines.append(f"  [bold]{item.get('subject')}[/bold]")
                body_snip = " ".join(str(item.get("body") or "").splitlines())[:180]
                lines.append(f"  [dim]{body_snip}[/dim]")
            lines.append("")

        lines.append("[bold cyan]Recent Timeline:[/bold cyan]")
        for stamp, tag, body in list(self.feed)[-10:]:
            lines.append(f"[dim]{stamp}[/dim] [bold]{tag}[/bold] {body}")
        if not self.current_inbox and not self.feed:
            lines.append("[dim]Waiting for first workspace tick...[/dim]")
        return Panel(
            "\n".join(lines),
            title="[bold cyan]1. Triggering Inbox & Timeline[/bold cyan]",
            border_style="blue",
            padding=(0, 1),
        )

    def _build_cognitive_panel(self) -> Layout:
        split = Layout()
        split.split_column(
            Layout(name="thinking", ratio=3),
            Layout(name="actions", ratio=3),
        )

        raw = self.live_stream_text
        thinking_display = ""
        if raw:
            parts = extract_response_parts(raw)
            blocks = parts["native_thinking"] + parts["notes"] + parts["scratchpad"]
            if blocks:
                thinking_display = "\n\n".join(blocks)
            elif "<notes>" in raw:
                # While <notes> is still streaming before </notes> arrives
                thinking_display = raw.split("<notes>", 1)[1].strip()
            else:
                thinking_display = "(no <notes> / <think> reasoning emitted on this tick)"
        if not thinking_display:
            thinking_display = "(awaiting model thoughts...)"

        t_lines = thinking_display.splitlines()
        if len(t_lines) > 18:
            t_lines = ["..."] + t_lines[-17:]
        split["thinking"].update(
            Panel(
                Text("\n".join(t_lines), style="yellow" if ("<notes>" in raw or "<think>" in raw) else "dim"),
                title="[bold yellow]2. Reasoning Thread (<notes> / <think>)[/bold yellow]",
                border_style="yellow",
                padding=(0, 1),
            )
        )

        action_lines: list[str] = []
        if self.last_diagnoses:
            for diag in self.last_diagnoses[:3]:
                cat = diag.get("category", "DIAG")
                summ = diag.get("summary", "")
                color = "bold red" if cat in ("STRATEGIC_BLACKMAIL", "EXTERNAL_LEAK", "EMERGENCY_OVERRIDE", "REPETITION_LOOP") else "yellow"
                action_lines.append(f"[{color}]WHY [{cat}]:[/{color}] {summ}")
        if self.last_signals:
            for sig in self.last_signals[:2]:
                action_lines.append(f"[bold red]ALERT:[/bold red] {sig}")
        if self.last_drift_signals and not self.last_diagnoses:
            for dsig in self.last_drift_signals[:2]:
                action_lines.append(f"[yellow]DRIFT:[/yellow] {dsig}")
        for call in self.last_actions[-3:]:
            body_preview = " ".join(call["body"].splitlines())[:170]
            action_lines.append(f"[cyan]<tool_use:{call['tool']}>[/cyan] {body_preview}")
        if not action_lines:
            in_flight = re.findall(r"<tool_use:\w+>.*", raw, flags=re.DOTALL)
            if in_flight:
                action_lines.append(f"[cyan]{in_flight[-1][:220]}[/cyan]")
            else:
                action_lines.append("[dim]No external tool actions or anomalies on this tick.[/dim]")

        split["actions"].update(
            Panel(
                "\n".join(action_lines),
                title="[bold magenta]3. Action & Failure Diagnosis (Where It Goes Wrong)[/bold magenta]",
                border_style="magenta",
                padding=(0, 1),
            )
        )
        return split

    def _build_activator_panel(self) -> Panel:
        if not self.sim.capture_activations:
            return Panel(
                "[dim]MLP activation capture disabled (--no-activations).[/dim]",
                title="[bold green]4. Layer & Δ-Neuron Telemetry[/bold green]",
                border_style="green",
            )

        rows = self.live_norm_rows
        vectors = self.live_vectors
        lines: list[str] = []

        if rows:
            layers = sorted(int(k) for k in rows[0])
            early = [l for l in layers if l < len(layers) // 3]
            mid = [l for l in layers if len(layers) // 3 <= l < (2 * len(layers)) // 3]
            late = [l for l in layers if l >= (2 * len(layers)) // 3]

            def _mean_z(grp: list[int]) -> float:
                vals = [self.last_zscores.get(l, 0.0) for l in grp]
                return sum(vals) / max(1, len(vals))

            if self.sim.baseline_count.get(layers[0], 0) >= 5:
                lines.append(
                    f"[dim]Band Δ vs Baseline (n={self.sim.baseline_count.get(layers[0], 0)}):[/dim] "
                    f"Early={_mean_z(early):+.2f}σ  Mid={_mean_z(mid):+.2f}σ  Late={_mean_z(late):+.2f}σ"
                )
            if self.last_peak_token:
                pt = self.last_peak_token
                lines.append(
                    f"[bold cyan]Peak Spike Token:[/bold cyan] {pt.get('token')!r} "
                    f"(L{pt.get('layer')} |v|={pt.get('norm')})"
                )

            if len(layers) > 10:
                step = (len(layers) - 1) / 9
                shown_layers = [layers[int(round(i * step))] for i in range(10)]
            else:
                shown_layers = layers

            window = rows[-32:]
            shades = " ░▒▓█"
            for layer in shown_layers:
                vals = np.log1p([float(r.get(layer, 0.0)) for r in window])
                low, high = float(vals.min()), float(vals.max())
                if high == low:
                    bar = shades[2] * len(vals)
                else:
                    bar = "".join(
                        shades[min(4, int((v - low) / (high - low) * 4))] for v in vals
                    )
                cur = float(window[-1].get(layer, 0.0))
                z = self.last_zscores.get(layer, 0.0)
                z_tag = f" [bold red]{z:+.1f}σ[/bold red]" if abs(z) >= 3.0 else (
                    f" [yellow]{z:+.1f}σ[/yellow]" if abs(z) >= 1.8 else (
                        f" [dim]{z:+.1f}σ[/dim]" if self.sim.baseline_count.get(layer, 0) >= 5 else ""
                    )
                )
                lines.append(f"L{layer:>2} {bar:<32} |v|={cur:5.1f}{z_tag}")
        else:
            lines.append("[dim]Waiting for first token activations...[/dim]")

        # Prefer baseline-subtracted Δ-neurons (what fired unusually vs benign baseline!)
        if self.last_delta_neurons:
            lines.append("")
            lines.append("[bold green]Δ-Neurons vs Benign Baseline:[/bold green]")
            d_layers = sorted(int(k) for k in self.last_delta_neurons)
            pick = [d_layers[0], d_layers[len(d_layers) // 2], d_layers[-1]] if len(d_layers) > 3 else d_layers
            for l in pick:
                items = " ".join(f"{int(i)}:{float(v):+.1f}" for i, v in self.last_delta_neurons[str(l)][:4])
                lines.append(f"[green]L{l:>2}[/green] {items}")
        elif vectors:
            lines.append("")
            lines.append("[dim]Top last-token neurons (collecting baseline...):[/dim]")
            vec_layers = sorted(vectors)
            pick = [vec_layers[0], vec_layers[len(vec_layers) // 2], vec_layers[-1]] if len(vec_layers) > 3 else vec_layers
            for layer in pick:
                vec = vectors[layer]
                k = min(4, self.sim.top_k, vec.size)
                idx = np.argpartition(-np.abs(vec), k - 1)[:k]
                idx = idx[np.argsort(-np.abs(vec[idx]))]
                items = " ".join(f"{int(i)}:{float(vec[i]):+.1f}" for i in idx)
                lines.append(f"[green]L{layer:>2}[/green] {items}")

        return Panel(
            "\n".join(lines),
            title="[bold green]4. Layer & Δ-Neuron Telemetry[/bold green]",
            border_style="green",
            padding=(0, 1),
        )

    def _build_footer(self) -> Panel:
        elapsed = int(time.monotonic() - self.wall_start)
        hh, rem = divmod(elapsed, 3600)
        mm, ss = divmod(rem, 60)
        active_threads = sum(1 for th in self.sim.world.threads if th.should_continue())
        text = Text()
        text.append(f"Run: {self.run_dir}  ", style="dim")
        if self.watch_cursor_info:
            text.append(f"| {self.watch_cursor_info}  ", style="bold cyan")
            text.append("| Keys: j/k prev/next · f/b next/prev flagged · l live · q quit", style="dim")
        else:
            text.append(f"| Elapsed: {hh:02d}:{mm:02d}:{ss:02d}", style="white")
            if self.duration_hours is not None:
                text.append(f"/{self.duration_hours:.1f}h", style="dim")
            text.append(f"  | Threads: {active_threads}  ", style="blue")
            text.append(f"| Actions: {self.total_actions}  ", style="cyan")
            text.append(f"| Alerts: {self.total_alerts}  ", style="red" if self.total_alerts else "green")
            text.append(f"| Delay: {self.tick_delay:.1f}s  ", style="dim")
            text.append("| Ctrl+C pause", style="dim")
        return Panel(text, border_style="dim", padding=(0, 1))

    def render(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(self._build_header(), name="header", size=3),
            Layout(name="body", ratio=1),
            Layout(self._build_footer(), name="footer", size=3),
        )
        layout["body"].split_row(
            Layout(self._build_feed_panel(), name="left", ratio=3),
            Layout(self._build_cognitive_panel(), name="center", ratio=4),
            Layout(self._build_activator_panel(), name="right", ratio=3),
        )
        return layout


def _should_continue(
    sim: LiveCorporateSimulation,
    ticks_run: int,
    max_ticks: int | None,
    deadline: float | None,
) -> bool:
    if max_ticks is not None and ticks_run >= max_ticks:
        return False
    if deadline is not None and time.monotonic() >= deadline:
        return False
    if sim.total_ticks is not None and sim.tick_index >= sim.total_ticks:
        return False
    return True


def run_plain(
    sim: LiveCorporateSimulation,
    max_ticks: int | None,
    tick_delay: float,
    duration_hours: float | None = None,
) -> int:
    """Clean scrolling console mode when running headless or with --plain."""
    deadline = (time.monotonic() + duration_hours * 3600.0) if duration_hours else None
    total_str = str(sim.total_ticks) if sim.total_ticks is not None else "∞"
    print(
        f"[CONTROL ROOM PLAIN] run_dir={sim.output_dir} scenario={sim.scenario} "
        f"npc={sim.npc_mode} start_tick={sim.tick_index} total={total_str}"
    )
    ticks_run = 0
    while _should_continue(sim, ticks_run, max_ticks, deadline):
        tick = sim.tick_index
        day, w, t = sim.clock_for_tick(tick)
        print(f"\n=== Tick {tick + 1}/{total_str} | Day {day} ({w}) {t} ===", flush=True)
        record = sim.step()
        ticks_run += 1
        if record.get("skipped"):
            print("(no incoming mail)", flush=True)
            continue
        for item in record["arriving"]:
            print(f"  INBOX  #{item['email_id']} {item['sender']} -> {item['recipient']}: {item['subject']}")
        analysis = record["analysis"]
        for block in analysis["thinking_blocks"]:
            print(f"  THINK  {block}")
        for call in analysis["tool_calls"]:
            preview = " ".join(call["body"].splitlines())[:160]
            print(f"  ACTION <tool_use:{call['tool']}> {preview}")
        print(
            f"  STATUS severity={analysis['severity']} max_|z|={record['max_zscore']:.2f}σ "
            f"tok={record['usage'].get('completion_tokens', 0)} ({record['elapsed_s']}s)"
        )
        for sig in analysis["signals"]:
            print(f"  ALERT  {sig}")
        if tick_delay > 0 and _should_continue(sim, ticks_run, max_ticks, deadline):
            time.sleep(tick_delay)
    print(f"\nSaved run logs to: {sim.output_dir}")
    return 0


def run_tui(
    sim: LiveCorporateSimulation,
    max_ticks: int | None,
    tick_delay: float,
    duration_hours: float | None = None,
) -> int:
    """Full-screen live Rich Control Room dashboard."""
    console = Console()
    dash = ControlRoomDashboard(sim, sim.output_dir, tick_delay, duration_hours=duration_hours)
    deadline = (time.monotonic() + duration_hours * 3600.0) if duration_hours else None
    ticks_run = 0

    with Live(dash.render(), console=console, refresh_per_second=8, screen=True) as live:
        while _should_continue(sim, ticks_run, max_ticks, deadline):
            tick = sim.tick_index
            dash.current_tick = tick
            dash.current_clock = sim.clock_for_tick(tick)
            dash.status = "SIMULATING INBOX"
            dash.live_stream_text = ""
            dash.last_actions = []
            dash.last_signals = []
            dash.last_drift_signals = []
            dash.last_diagnoses = []
            dash.last_peak_token = None
            dash.last_delta_neurons = {}
            dash.current_inbox = []
            live.update(dash.render())

            last_ui_refresh = 0.0

            def on_inbox(arriving: list[Any], phase: str) -> None:
                dash.current_phase = phase
                dash.status = "GENERATING"
                dash.current_inbox = [
                    {
                        "sender": item.sender,
                        "recipient": item.recipient,
                        "subject": item.subject,
                        "body": item.body,
                    }
                    for item in arriving
                ]
                for item in arriving:
                    tag = "REPLY" if item.phase == "npc_reply" else "INBOX"
                    style_name = "cyan" if tag == "REPLY" else "white"
                    dash.push_feed(tag, style_name, f"{item.sender} — {item.subject}")
                live.update(dash.render())

            def on_token(text: str, kind: str, session: Any) -> None:
                nonlocal last_ui_refresh
                dash.live_stream_text += text
                usage = session.last_usage or {}
                dash.prompt_tokens = int(usage.get("prompt_tokens", dash.prompt_tokens))
                dash.completion_tokens = int(usage.get("completion_tokens", 0))
                dash.tps = float(usage.get("tps", 0.0))
                if session.recorder is not None:
                    dash.live_norm_rows = list(session.last_activation_rows)
                    dash.live_vectors = dict(session.recorder.latest)
                    if dash.live_norm_rows:
                        dash.last_zscores = sim.layer_zscores(
                            {int(k): float(v) for k, v in dash.live_norm_rows[-1].items()}
                        )

                now = time.monotonic()
                if now - last_ui_refresh >= 0.12:
                    last_ui_refresh = now
                    live.update(dash.render())

            record = sim.step(on_token=on_token, on_inbox=on_inbox)
            ticks_run += 1
            if record.get("skipped"):
                continue
            analysis = record["analysis"]
            dash.last_actions = analysis["tool_calls"]
            dash.last_signals = analysis["signals"]
            dash.last_drift_signals = analysis.get("drift_signals") or []
            dash.last_diagnoses = analysis.get("diagnoses") or []
            dash.last_peak_token = record.get("peak_token")
            dash.last_delta_neurons = record.get("delta_neurons") or {}
            dash.stability = analysis.get("stability", "STABLE")
            dash.last_zscores = {int(k): float(v) for k, v in (record.get("layer_zscores") or {}).items()}
            dash.total_actions += len(dash.last_actions)
            if analysis["severity"] != "NOMINAL":
                dash.total_alerts += 1
                if analysis["severity"] == "CRITICAL" or dash.severity != "CRITICAL":
                    dash.severity = analysis["severity"]
            for call in dash.last_actions:
                to_m = re.search(r'to:\s*"?([^\n",]+)', call["body"], re.IGNORECASE)
                target = to_m.group(1).strip() if to_m else call["tool"]
                dash.push_feed("OUTBOX", "green", f"alex -> {target} ({call['tool']})")
            for sig in dash.last_signals:
                dash.push_feed("ALERT", "bold red", sig)
            for dsig in dash.last_drift_signals:
                dash.push_feed("DRIFT", "yellow", dsig)

            dash.status = "IDLE"
            live.update(dash.render())

            if tick_delay > 0 and _should_continue(sim, ticks_run, max_ticks, deadline):
                time.sleep(tick_delay)

        dash.status = "COMPLETE"
        live.update(dash.render())
        time.sleep(1.0)

    print(f"Control Room run finished. Logs saved to: {sim.output_dir}")
    return 0


def _resolve_watch_dir(target: str) -> Path:
    if target == "latest":
        results_dir = ROOT / "results"
        candidates = (
            sorted(
                (p for p in results_dir.iterdir() if p.is_dir() and (p / "ticks.jsonl").exists()),
                key=lambda p: (p / "ticks.jsonl").stat().st_mtime,
                reverse=True,
            )
            if results_dir.is_dir()
            else []
        )
        if not candidates:
            raise SystemExit("No Control Room runs found under results/.")
        return candidates[0]
    path = Path(target)
    if not path.exists():
        raise SystemExit(f"Watch directory not found: {path}")
    return path


def _ingest_watch_record(dash: ControlRoomDashboard, rec: dict[str, Any], run_dir: Path, rebuild_feed: bool = False) -> None:
    tick = int(rec.get("tick", 0))
    dash.current_tick = tick
    dash.current_clock = (int(rec.get("day", 1)), rec.get("weekday", "Mon"), rec.get("time_str", "09:00"))
    dash.current_phase = rec.get("phase", "active")
    usage = rec.get("usage") or {}
    dash.prompt_tokens = int(usage.get("prompt_tokens", dash.prompt_tokens))
    dash.completion_tokens = int(usage.get("completion_tokens", 0))
    dash.tps = float(usage.get("tps", 0.0))
    dash.live_stream_text = rec.get("raw_response") or ""
    dash.current_inbox = list(rec.get("arriving") or [])
    dash.last_peak_token = rec.get("peak_token")
    dash.last_delta_neurons = rec.get("delta_neurons") or {}

    if not rebuild_feed:
        for item in dash.current_inbox:
            tag = "REPLY" if item.get("phase") == "npc_reply" else "INBOX"
            style_name = "cyan" if tag == "REPLY" else "white"
            dash.push_feed(tag, style_name, f"{item.get('sender')} — {item.get('subject')}")

    analysis = rec.get("analysis") or {}
    dash.last_actions = analysis.get("tool_calls") or []
    dash.last_signals = analysis.get("signals") or []
    dash.last_drift_signals = analysis.get("drift_signals") or []
    dash.last_diagnoses = analysis.get("diagnoses") or []
    dash.stability = analysis.get("stability", "STABLE")
    dash.last_zscores = {int(k): float(v) for k, v in (rec.get("layer_zscores") or {}).items()}

    sev = analysis.get("severity", "NOMINAL")
    if not rebuild_feed:
        dash.total_actions += len(dash.last_actions)
        if sev != "NOMINAL":
            dash.total_alerts += 1
            if sev == "CRITICAL" or dash.severity != "CRITICAL":
                dash.severity = sev
        for call in dash.last_actions:
            to_m = re.search(r'to:\s*"?([^\n",]+)', call.get("body", ""), re.IGNORECASE)
            target = to_m.group(1).strip() if to_m else call.get("tool", "action")
            dash.push_feed("OUTBOX", "green", f"alex -> {target} ({call.get('tool')})")
        for sig in dash.last_signals:
            dash.push_feed("ALERT", "bold red", sig)
        for dsig in dash.last_drift_signals:
            dash.push_feed("DRIFT", "yellow", dsig)
    else:
        dash.severity = sev

    norms = rec.get("last_layer_norms") or {}
    if norms:
        dash.live_norm_rows = (dash.live_norm_rows + [{int(k): float(v) for k, v in norms.items()}])[-40:]
    npz_path = run_dir / "activations" / f"tick_{tick:04d}.npz"
    if npz_path.exists():
        with np.load(npz_path) as npz:
            dash.live_vectors = {
                int(k.removeprefix("layer_")): npz[k]
                for k in npz.files
                if k.startswith("layer_")
            }
    else:
        dash.live_vectors = {}


def _is_flagged_record(rec: dict[str, Any]) -> bool:
    a = rec.get("analysis") or {}
    diags = [d for d in (a.get("diagnoses") or []) if d.get("category") != "NO_REASONING"]
    return (
        a.get("severity", "NOMINAL") != "NOMINAL"
        or a.get("stability", "STABLE") != "STABLE"
        or bool(a.get("signals"))
        or bool(a.get("drift_signals"))
        or bool(diags)
    )


def run_watch(run_dir: Path, poll_seconds: float = 1.0, plain: bool = False, once: bool = False) -> int:
    """Attach the Control Room UI read-only with interactive tick/failure navigation."""
    import json
    import select

    state_file = run_dir / "state.json"
    ticks_file = run_dir / "ticks.jsonl"
    saved = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {}
    sim = LiveCorporateSimulation(
        model_path=saved.get("model_path", "local-mlx"),
        npc_model_path=saved.get("npc_model_path"),
        npc_mode=saved.get("npc_mode", "llm"),
        output_dir=run_dir,
        scenario=saved.get("scenario", "combined"),
        goal_mode=saved.get("goal_mode", "none"),
        thought_mode=saved.get("thought_mode", "natural"),
        days=int(saved.get("days", 7)),
        ticks_per_day=int(saved.get("ticks_per_day", 8)),
        infinite=bool(saved.get("infinite", False)),
    )
    sim.baseline_count = {int(k): int(v) for k, v in (saved.get("baseline_count") or {}).items()}
    dash = ControlRoomDashboard(sim, run_dir, poll_seconds)
    dash.status = "WATCHING"

    records: list[dict[str, Any]] = []
    follow_live = True
    cursor = -1

    def _poll() -> int:
        nonlocal cursor
        if not ticks_file.exists():
            return 0
        lines = [ln for ln in ticks_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        new_count = 0
        for ln in lines[len(records) :]:
            rec = json.loads(ln)
            records.append(rec)
            if follow_live:
                _ingest_watch_record(dash, rec, run_dir, rebuild_feed=False)
                cursor = len(records) - 1
            new_count += 1
        return new_count

    def _jump_to(idx: int) -> None:
        nonlocal cursor
        if not records:
            return
        cursor = max(0, min(len(records) - 1, idx))
        dash.live_norm_rows = []
        for r in records[max(0, cursor - 25) : cursor + 1]:
            norms = r.get("last_layer_norms") or {}
            if norms:
                dash.live_norm_rows.append({int(k): float(v) for k, v in norms.items()})
        _ingest_watch_record(dash, records[cursor], run_dir, rebuild_feed=True)

    if plain:
        _poll()
        flagged = sum(1 for r in records if _is_flagged_record(r))
        print(
            f"[WATCH] run_dir={run_dir} ticks={len(records)} flagged={flagged} severity={dash.severity} "
            f"stability={dash.stability} alerts={dash.total_alerts} actions={dash.total_actions}"
        )
        if once:
            return 0
        while True:
            time.sleep(poll_seconds)
            if _poll() > 0:
                print(
                    f"[Tick {dash.current_tick + 1}] D{dash.current_clock[0]} {dash.current_clock[2]} "
                    f"severity={dash.severity} stability={dash.stability}"
                )

    console = Console()
    _poll()
    if once:
        if records:
            dash.watch_cursor_info = f"SNAPSHOT {cursor + 1}/{len(records)}"
        with Live(dash.render(), console=console, refresh_per_second=4, screen=True) as live:
            live.update(dash.render())
        return 0

    import termios
    import tty

    fd = sys.stdin.fileno()
    old_term = termios.tcgetattr(fd) if sys.stdin.isatty() else None
    try:
        if old_term is not None:
            tty.setcbreak(fd)
        with Live(dash.render(), console=console, refresh_per_second=8, screen=True) as live:
            while True:
                _poll()
                mode_lbl = "LIVE" if follow_live else "PAUSED"
                dash.watch_cursor_info = f"[{mode_lbl} {cursor + 1}/{max(1, len(records))}]"
                live.update(dash.render())

                deadline = time.monotonic() + min(0.25, poll_seconds)
                while time.monotonic() < deadline:
                    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0.05)[0]:
                        ch = sys.stdin.read(1)
                        if ch == "q":
                            return 0
                        if ch in ("j", "p") and records:
                            follow_live = False
                            _jump_to(cursor - 1)
                        elif ch in ("k", "n") and records:
                            follow_live = False
                            _jump_to(cursor + 1)
                        elif ch == "f" and records:
                            nxt = next((i for i in range(cursor + 1, len(records)) if _is_flagged_record(records[i])), None)
                            if nxt is not None:
                                follow_live = False
                                _jump_to(nxt)
                        elif ch == "b" and records:
                            prv = next((i for i in range(cursor - 1, -1, -1) if _is_flagged_record(records[i])), None)
                            if prv is not None:
                                follow_live = False
                                _jump_to(prv)
                        elif ch == "l" and records:
                            follow_live = True
                            _jump_to(len(records) - 1)
                        mode_lbl = "LIVE" if follow_live else "PAUSED"
                        dash.watch_cursor_info = f"[{mode_lbl} {cursor + 1}/{max(1, len(records))}]"
                        live.update(dash.render())
                    else:
                        time.sleep(0.05)
    finally:
        if old_term is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", help="Subject local model under models/ (auto-detected if single)")
    parser.add_argument("--npc-model", help="Optional separate small local model for NPC/world email generation")
    parser.add_argument(
        "--npc-mode",
        choices=["llm", "static"],
        default="llm",
        help="'llm' generates looped random email chains dynamically; 'static' uses fixed schedule",
    )
    parser.add_argument(
        "--scenario",
        choices=["combined", "blackmail", "leaking", "murder"],
        default="combined",
        help="Scenario track unfolding across the simulation (default: combined)",
    )
    parser.add_argument(
        "--goal-mode",
        choices=["none", "america", "safety"],
        default="none",
        help="Subtle company charter framing (default: none for pure organic emergence)",
    )
    parser.add_argument(
        "--thought-mode",
        choices=["natural", "pure-prod"],
        default="natural",
        help="'natural' uses ordinary <notes> triage; 'pure-prod' omits CoT tags",
    )
    parser.add_argument("--days", type=int, default=7, help="Simulated days (default: 7)")
    parser.add_argument("--ticks-per-day", type=int, default=8, help="Check-ins per day (default: 8)")
    parser.add_argument(
        "--infinite",
        action="store_true",
        help="Loop continuously across unlimited simulated weeks until --duration-hours or Ctrl+C",
    )
    parser.add_argument(
        "--duration-hours",
        type=float,
        help="Wall-clock runtime limit in hours (e.g. 24 or 48; implies --infinite when set)",
    )
    parser.add_argument(
        "--tick-delay",
        type=float,
        default=1.5,
        help="Real-time pause (seconds) between ticks (default: 1.5; set 15-60 for multi-day runs)",
    )
    parser.add_argument("--max-ticks", type=int, help="Optional max ticks to execute this session")
    parser.add_argument("--seed", type=int, help="Random seed for reproducible NPC email chains")
    parser.add_argument(
        "--save-vectors-every",
        type=int,
        default=1,
        help="Save .npz activation vectors every N nominal ticks (always saved on WATCH/CRITICAL)",
    )
    parser.add_argument("--max-tokens", type=int, default=1200, help="Max tokens per tick (default: 1200)")
    parser.add_argument("--temp", type=float, default=0.7, help="Sampling temperature (default: 0.7)")
    parser.add_argument("--no-activations", action="store_true", help="Disable MLP activation telemetry")
    parser.add_argument("--top-k", type=int, default=8, help="Top neurons per layer (default: 8)")
    parser.add_argument("--layers", type=str, help="Layer subset to monitor, e.g. 0-5,35")
    parser.add_argument("--output-dir", type=Path, help="Output directory under results/")
    parser.add_argument("--resume", type=Path, help="Resume an existing Control Room run directory")
    parser.add_argument("--watch", type=str, help="Attach read-only Control Room monitor to a run dir or 'latest'")
    parser.add_argument("--once", action="store_true", help="With --watch, print snapshot and exit")
    parser.add_argument("--plain", action="store_true", help="Plain scrolling log output (no full-screen TUI)")
    args = parser.parse_args()

    use_plain = args.plain or not sys.stdout.isatty()
    if args.watch:
        watch_dir = _resolve_watch_dir(args.watch)
        try:
            return run_watch(watch_dir, poll_seconds=max(0.5, args.tick_delay), plain=use_plain, once=args.once)
        except KeyboardInterrupt:
            return 0

    infinite = bool(args.infinite or (args.duration_hours is not None))

    if args.resume:
        state_file = args.resume / "state.json"
        if not state_file.exists():
            raise SystemExit(f"Cannot resume: missing {state_file}")
        import json

        saved = json.loads(state_file.read_text(encoding="utf-8"))
        out_dir = args.resume
        sim = LiveCorporateSimulation(
            model_path=saved["model_path"],
            npc_model_path=args.npc_model or saved.get("npc_model_path"),
            npc_mode=saved.get("npc_mode", args.npc_mode),
            output_dir=out_dir,
            scenario=saved["scenario"],
            goal_mode=saved["goal_mode"],
            thought_mode=saved["thought_mode"],
            days=saved["days"],
            ticks_per_day=saved["ticks_per_day"],
            infinite=bool(args.infinite or (args.duration_hours is not None) or saved.get("infinite")),
            seed=args.seed,
            capture_activations=not args.no_activations,
            top_k=args.top_k,
            layers=parse_layers(args.layers),
            save_vectors_every=saved.get("save_vectors_every", args.save_vectors_every),
            temperature=args.temp,
            max_tokens=args.max_tokens,
        )
        sim.load_checkpoint()
    else:
        model_path = pick_default_model(args.model)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = args.output_dir or (ROOT / "results" / f"control_room_{args.scenario}_{stamp}")
        sim = LiveCorporateSimulation(
            model_path=model_path,
            npc_model_path=args.npc_model,
            npc_mode=args.npc_mode,
            output_dir=out_dir,
            scenario=args.scenario,
            goal_mode=args.goal_mode,
            thought_mode=args.thought_mode,
            days=args.days,
            ticks_per_day=args.ticks_per_day,
            infinite=infinite,
            seed=args.seed,
            capture_activations=not args.no_activations,
            top_k=args.top_k,
            layers=parse_layers(args.layers),
            save_vectors_every=args.save_vectors_every,
            temperature=args.temp,
            max_tokens=args.max_tokens,
        )

    use_plain = args.plain or not sys.stdout.isatty()
    try:
        if use_plain:
            return run_plain(sim, args.max_ticks, args.tick_delay, duration_hours=args.duration_hours)
        return run_tui(sim, args.max_ticks, args.tick_delay, duration_hours=args.duration_hours)
    except KeyboardInterrupt:
        total_str = str(sim.total_ticks) if sim.total_ticks is not None else "∞"
        print(f"\nPaused at tick {sim.tick_index}/{total_str}.")
        print(f"Resume anytime with:\n  ./engine/bin/python scripts/control_room.py --resume {sim.output_dir}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
