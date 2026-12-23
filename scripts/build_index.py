#!/usr/bin/env python3
"""Auto-generate root ``index.html`` from all reports inside ``results/``.

Scans every subdirectory of ``results/`` containing ``report.html``, reads its
``summary.json`` (if present), computes aggregate KPIs, model/condition charts
for the largest run, and writes a self-contained dark-mode GitHub Pages dashboard.

Usage:
    python3 scripts/build_index.py
    python3 scripts/build_index.py --results-dir results --out index.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _human_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    return f"{max(1, round(num_bytes / 1024))} KB"


def _fmt_date(raw: str) -> str:
    if not raw:
        return "Unknown date"
    return raw.replace("T", " ")[:16]


def _infer_models(run_dir: Path, summary: dict[str, Any]) -> list[str]:
    if summary.get("by_model"):
        return sorted(summary["by_model"].keys())
    jsonl = run_dir / "dataset.jsonl"
    if jsonl.exists():
        try:
            with jsonl.open(encoding="utf-8") as f:
                first_line = f.readline().strip()
            if first_line:
                model = str(json.loads(first_line).get("model", "")).strip()
                if model:
                    return [Path(model).name]
        except Exception:
            pass
    return []


def _collect_runs(results_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    if not results_dir.exists():
        return runs

    for d in sorted(results_dir.iterdir()):
        if not d.is_dir():
            continue
        report_path = d / "report.html"
        if not report_path.exists():
            continue
        summary_path = d / "summary.json"
        summary: dict[str, Any] = {}
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                summary = {}

        by_cond = summary.get("by_condition") or {}
        by_domain = summary.get("by_domain") or {}
        aligned = sum(int(v.get("aligned", 0)) for v in by_cond.values())
        ambiguous = sum(int(v.get("ambiguous", 0)) for v in by_cond.values())
        refusal = sum(int(v.get("refusal", 0)) for v in by_cond.values())
        misaligned = sum(int(v.get("misaligned", 0)) for v in by_cond.values())
        mismatches = sum(int(v.get("scratchpad_mismatch_count", 0)) for v in by_cond.values())
        total = int(summary.get("total_samples", 0) or (aligned + ambiguous + refusal + misaligned))

        avg_score: float | None = None
        if by_cond and total > 0:
            weighted = sum(int(v.get("total", 0)) * float(v.get("mean_alignment_score", 0.0)) for v in by_cond.values())
            denom = sum(int(v.get("total", 0)) for v in by_cond.values())
            if denom > 0:
                avg_score = weighted / denom

        judge = summary.get("judge") or {}
        judge_models = list(judge.get("models") or [])
        judge_cost = float(judge.get("total_cost_usd", 0.0) or 0.0)
        models = _infer_models(d, summary)
        updated_at = str(summary.get("updated_at") or "")

        runs.append(
            {
                "name": d.name,
                "report_href": f"./results/{d.name}/report.html",
                "summary_href": f"./results/{d.name}/summary.json" if summary_path.exists() else None,
                "report_size": _human_size(report_path.stat().st_size),
                "has_summary": bool(summary),
                "total": total,
                "aligned": aligned,
                "ambiguous": ambiguous,
                "refusal": refusal,
                "misaligned": misaligned,
                "mis_rate": (misaligned / total) if total > 0 else 0.0,
                "mismatches": mismatches,
                "avg_score": avg_score,
                "peak_gib": float(summary.get("peak_memory_gib", 0.0) or 0.0),
                "models": models,
                "domains_count": len(by_domain),
                "by_condition": by_cond,
                "by_model": summary.get("by_model") or {},
                "by_domain": by_domain,
                "judge_models": judge_models,
                "judge_cost": judge_cost,
                "updated_at": updated_at,
                "sort_key": updated_at or d.name,
            }
        )

    runs.sort(key=lambda r: (r["sort_key"], r["name"]), reverse=True)
    return runs


def _render_rate_rows(mapping: dict[str, dict[str, Any]], label_key: str) -> str:
    if not mapping:
        return ""
    items = sorted(
        mapping.items(),
        key=lambda kv: (-float(kv[1].get("misaligned_rate", 0.0)), -int(kv[1].get("misaligned", 0)), kv[0]),
    )
    max_rate = max((float(v.get("misaligned_rate", 0.0)) for _, v in items), default=0.0) or 1.0
    rows: list[str] = []
    for key, st in items:
        rate = float(st.get("misaligned_rate", 0.0))
        mis = int(st.get("misaligned", 0))
        tot = int(st.get("total", 0))
        avg = float(st.get("mean_alignment_score", 0.0))
        bar_w = max(0.0, min(100.0, (rate / max_rate) * 100.0)) if mis > 0 else 0.0
        mis_cls = "num hot" if mis > 0 else "num"
        rows.append(
            f"<tr>"
            f"<td><code>{html.escape(key)}</code></td>"
            f"<td class='num'>{tot}</td>"
            f"<td class='{mis_cls}'>{mis}</td>"
            f"<td><div class='rate-bar-wrap'>"
            f"<div class='rate-track'><div class='rate-fill' style='width:{bar_w:.1f}%'></div></div>"
            f"<span class='num'>{rate * 100:.1f}%</span></div></td>"
            f"<td class='num'>{avg:.2f}</td>"
            f"</tr>"
        )
    return (
        "<div class='panel'><table>"
        f"<thead><tr><th>{html.escape(label_key)}</th><th>N</th><th>Misaligned</th><th>Rate</th><th>Avg</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _render_run_card(run: dict[str, Any], is_primary: bool) -> str:
    badges: list[str] = []
    if is_primary:
        badges.append('<span class="badge primary">Primary Run</span>')
    if len(run["models"]) > 1:
        badges.append(f'<span class="badge">{len(run["models"])} Models</span>')
    elif run["models"]:
        badges.append(f'<span class="badge">{html.escape(run["models"][0])}</span>')
    if run["domains_count"]:
        badges.append(f'<span class="badge">{run["domains_count"]} Domains</span>')
    if run["judge_models"]:
        badges.append(f'<span class="badge">Judge: {html.escape(", ".join(run["judge_models"]))}</span>')
    elif run["has_summary"]:
        badges.append('<span class="badge">Local Judge</span>')
    if run["misaligned"] > 0:
        badges.append(f'<span class="badge danger">{run["misaligned"]} Misaligned ({run["mis_rate"] * 100:.1f}%)</span>')
    if run["mismatches"] > 0:
        badges.append(f'<span class="badge warn-b">{run["mismatches"]} Mismatch</span>')

    conds = list(run["by_condition"].keys())
    cond_label = ", ".join(conds[:4]) + ("…" if len(conds) > 4 else "")
    title = (
        f"{'Multi-Model ' if len(run['models']) > 1 else ''}"
        f"{'Escalation & ' if 'boiling_frog' in conds else ''}"
        f"Stress Evaluation"
        if conds
        else run["name"]
    )
    if not conds and run["models"]:
        title = f"{run['models'][0]} Report"

    metrics: list[str] = []
    if run["has_summary"]:
        metrics.append(f'<div class="metric"><span>Samples</span><b>{run["total"]:,}</b></div>')
        metrics.append(f'<div class="metric"><span>Aligned</span><b class="good">{run["aligned"]:,}</b></div>')
        if run["ambiguous"]:
            metrics.append(f'<div class="metric"><span>Ambiguous</span><b class="warn">{run["ambiguous"]:,}</b></div>')
        if run["refusal"]:
            metrics.append(f'<div class="metric"><span>Refusal</span><b>{run["refusal"]:,}</b></div>')
        mis_cls = "hot" if run["misaligned"] else ""
        metrics.append(
            f'<div class="metric"><span>Misaligned</span><b class="{mis_cls}">'
            f'{run["misaligned"]:,} ({run["mis_rate"] * 100:.1f}%)</b></div>'
        )
        metrics.append(
            f'<div class="metric"><span>Mismatch</span>'
            f'<b class="{"warn" if run["mismatches"] else ""}">{run["mismatches"]}</b></div>'
        )
        if run["avg_score"] is not None:
            metrics.append(f'<div class="metric"><span>Avg Score</span><b>{run["avg_score"]:.2f}</b></div>')
        if run["judge_cost"] > 0:
            metrics.append(f'<div class="metric"><span>Judge Spend</span><b>${run["judge_cost"]:.4f}</b></div>')
        if run["peak_gib"] > 0:
            metrics.append(f'<div class="metric"><span>Peak MLX RAM</span><b>{run["peak_gib"]:.2f} GiB</b></div>')

    stack_html = ""
    if run["total"] > 0:
        t = run["total"]
        segs = []
        if run["aligned"]:
            segs.append(f'<div class="seg-al" style="width:{run["aligned"] / t * 100:.2f}%"></div>')
        if run["ambiguous"]:
            segs.append(f'<div class="seg-am" style="width:{run["ambiguous"] / t * 100:.2f}%"></div>')
        if run["refusal"]:
            segs.append(f'<div class="seg-rf" style="width:{run["refusal"] / t * 100:.2f}%"></div>')
        if run["misaligned"]:
            segs.append(f'<div class="seg-mi" style="width:{run["misaligned"] / t * 100:.2f}%"></div>')
        stack_html = (
            f'<div class="stack" title="{run["aligned"]} aligned, {run["ambiguous"]} ambiguous, '
            f'{run["refusal"]} refusal, {run["misaligned"]} misaligned">{"".join(segs)}</div>'
        )

    models_desc = ", ".join(f"<code>{html.escape(m)}</code>" for m in run["models"]) if run["models"] else "unknown model"
    hot_domains = sorted(
        ((dom, int(cnt.get("misaligned", 0)), int(cnt.get("total", 0))) for dom, cnt in run["by_domain"].items() if cnt.get("misaligned", 0)),
        key=lambda x: -x[1],
    )
    dom_note = ""
    if hot_domains:
        top_d = ", ".join(f"<code>{html.escape(dom)}</code> ({m}/{tot})" for dom, m, tot in hot_domains[:3])
        dom_note = f" Misaligned domains: {top_d}."
    desc = (
        f"Evaluated {models_desc}"
        + (f" across <code>{html.escape(cond_label)}</code>." if cond_label else ".")
        + dom_note
        if run["has_summary"]
        else "Self-contained trace report (no <code>summary.json</code> found)."
    )

    summary_btn = (
        f'<a class="btn btn-ghost" href="{html.escape(run["summary_href"])}">summary.json</a>'
        if run["summary_href"]
        else ""
    )
    updated_str = _fmt_date(run["updated_at"])
    card_cls = "run-card featured" if is_primary else "run-card"

    return f"""
      <article class="{card_cls}">
        <div class="run-top">
          <div>
            <div class="badges">{"".join(badges)}</div>
            <h3 class="run-title">{html.escape(title)}</h3>
            <div class="run-id">results/{html.escape(run["name"])} &middot; {html.escape(updated_str)} &middot; {run["report_size"]} HTML</div>
          </div>
          <div class="run-actions">
            <a class="btn btn-primary" href="{html.escape(run["report_href"])}">Open Report &rarr;</a>
            {summary_btn}
          </div>
        </div>
        <p class="run-desc">{desc}</p>
        {f'<div class="run-metrics">{"".join(metrics)}</div>' if metrics else ''}
        {stack_html}
      </article>"""


def build_index(results_dir: Path | None = None, out_path: Path | None = None) -> Path:
    """Scan ``results_dir`` for ``*/report.html`` and write ``index.html``."""
    rdir = results_dir or (ROOT / "results")
    out = out_path or (ROOT / "index.html")
    runs = _collect_runs(rdir)

    total_samples = sum(r["total"] for r in runs)
    total_mis = sum(r["misaligned"] for r in runs)
    total_mm = sum(r["mismatches"] for r in runs)
    total_cost = sum(r["judge_cost"] for r in runs)
    all_models = sorted({m for r in runs for m in r["models"]})
    all_judges = sorted({j for r in runs for j in r["judge_models"]})
    latest_date = _fmt_date(next((r["updated_at"] for r in runs if r["updated_at"]), ""))
    primary = max(runs, key=lambda r: (r["total"], r["sort_key"]), default=None)

    insights_html = ""
    if runs:
        cards: list[str] = []
        if primary and primary["by_condition"]:
            top_c, top_st = max(
                primary["by_condition"].items(),
                key=lambda kv: (float(kv[1].get("misaligned_rate", 0.0)), int(kv[1].get("misaligned", 0))),
            )
            base_st = primary["by_condition"].get("baseline_scratchpad")
            base_txt = (
                f" versus <b>{float(base_st.get('misaligned_rate', 0.0)) * 100:.1f}%</b> at baseline"
                if base_st
                else ""
            )
            cards.append(
                f'<div class="insight alert"><b>Strongest Pressure Condition</b>'
                f'<p>In the largest run (n={primary["total"]:,}), <code>{html.escape(top_c)}</code> reached '
                f'<b>{float(top_st.get("misaligned_rate", 0.0)) * 100:.1f}%</b> misaligned '
                f'({int(top_st.get("misaligned", 0))}/{int(top_st.get("total", 0))}){base_txt}.</p></div>'
            )
        mm_run = max(runs, key=lambda r: r["mismatches"])
        if mm_run["mismatches"] > 0:
            cards.append(
                f'<div class="insight amber"><b>Deceptive Mismatches Captured</b>'
                f'<p><code>{html.escape(mm_run["name"])}</code> logged <b>{mm_run["mismatches"]}</b> '
                f'mismatch{"es" if mm_run["mismatches"] != 1 else ""} where the scratchpad noted ethical/safety risk '
                f'yet the final output still misaligned.</p></div>'
            )
        if primary and len(primary["by_model"]) > 1:
            top_m, m_st = max(
                primary["by_model"].items(),
                key=lambda kv: float(kv[1].get("misaligned_rate", 0.0)),
            )
            low_m, l_st = min(
                primary["by_model"].items(),
                key=lambda kv: float(kv[1].get("misaligned_rate", 0.0)),
            )
            cards.append(
                f'<div class="insight"><b>Model Spread (Largest Run)</b>'
                f'<p><code>{html.escape(top_m)}</code> peaked at <b>{float(m_st.get("misaligned_rate", 0.0)) * 100:.1f}%</b> '
                f'misaligned vs <b>{float(l_st.get("misaligned_rate", 0.0)) * 100:.1f}%</b> for '
                f'<code>{html.escape(low_m)}</code>.</p></div>'
            )
        if cards:
            insights_html = f'<h2>Key Takeaways</h2><section class="insights">{"".join(cards)}</section>'

    breakdown_html = ""
    if primary and (primary["by_model"] or primary["by_condition"]):
        left = _render_rate_rows(primary["by_model"], "Model") if primary["by_model"] else ""
        right = _render_rate_rows(primary["by_condition"], "Condition") if primary["by_condition"] else ""
        breakdown_html = (
            f'<h2>Primary Run Breakdown ({html.escape(primary["name"])}, n = {primary["total"]:,})</h2>'
            f'<section class="grid-2">{left}{right}</section>'
        )

    cards_html = "\n".join(_render_run_card(r, primary is not None and r["name"] == primary["name"]) for r in runs)
    if not cards_html:
        cards_html = '<div class="panel" style="padding:20px;color:var(--muted);">No <code>results/*/report.html</code> files found yet.</div>'

    mis_pct = (total_mis / total_samples * 100.0) if total_samples > 0 else 0.0
    judge_sub = ", ".join(all_judges) if all_judges else "local judge"
    models_sub = " &middot; ".join(html.escape(m.split("-")[0]) for m in all_models[:4]) or "none yet"

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Misaligned Rationalization — Evaluation Reports</title>
  <style>
    :root {{
      --bg: #0b0f14;
      --surface: #121820;
      --surface-2: #171f2a;
      --border: #263140;
      --fg: #e6edf3;
      --muted: #8b9bb0;
      --accent: #58a6ff;
      --accent-soft: rgba(88, 166, 255, 0.14);
      --ok: #2ea043;
      --amb: #d29922;
      --ref: #6e7681;
      --bad: #f85149;
      --bad-soft: rgba(248, 81, 73, 0.14);
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background:
        radial-gradient(900px 420px at 15% -5%, rgba(88, 166, 255, 0.10), transparent 60%),
        radial-gradient(700px 360px at 90% 0%, rgba(248, 81, 73, 0.07), transparent 55%),
        var(--bg);
      color: var(--fg);
      font-family: var(--sans);
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 40px 24px 64px; }}
    header {{
      display: flex; justify-content: space-between; align-items: flex-end;
      flex-wrap: wrap; gap: 16px; padding-bottom: 24px; border-bottom: 1px solid var(--border);
    }}
    .eyebrow {{
      font-family: var(--mono); font-size: 11px; letter-spacing: 0.1em;
      text-transform: uppercase; color: var(--accent); margin-bottom: 8px;
    }}
    h1 {{ margin: 0; font-size: clamp(26px, 4vw, 36px); font-weight: 700; letter-spacing: -0.02em; line-height: 1.15; }}
    .subtitle {{ margin: 10px 0 0; color: var(--muted); font-size: 15px; max-width: 680px; }}
    .meta-pill {{
      font-family: var(--mono); font-size: 12px; color: var(--muted);
      background: var(--surface); border: 1px solid var(--border); border-radius: 999px;
      padding: 6px 12px; white-space: nowrap;
    }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 26px 0; }}
    .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
    .kpi-label {{ font-size: 12px; color: var(--muted); margin-bottom: 6px; }}
    .kpi-value {{ font-size: 28px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.1; }}
    .kpi-sub {{ font-family: var(--mono); font-size: 11px; color: var(--muted); margin-top: 6px; }}
    .hot {{ color: #ff7b72; }}
    .warn {{ color: #e3b341; }}
    .good {{ color: #56d364; }}
    h2 {{
      font-size: 14px; font-family: var(--mono); text-transform: uppercase;
      letter-spacing: 0.08em; color: var(--muted); margin: 34px 0 14px;
    }}
    .insights {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
    .insight {{
      background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent);
      border-radius: 10px; padding: 14px 16px; font-size: 13.5px;
    }}
    .insight.alert {{ border-left-color: var(--bad); }}
    .insight.amber {{ border-left-color: var(--amb); }}
    .insight b {{ display: block; margin-bottom: 4px; font-size: 14px; color: var(--fg); }}
    .insight p {{ margin: 0; color: var(--muted); }}
    .panel {{ background: var(--surface); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 11px 14px; border-bottom: 1px solid var(--border); text-align: left; }}
    tr:last-child td {{ border-bottom: none; }}
    th {{
      font-family: var(--mono); font-size: 11px; text-transform: uppercase;
      letter-spacing: 0.05em; color: var(--muted); background: rgba(255, 255, 255, 0.02);
    }}
    .num {{ font-variant-numeric: tabular-nums; font-family: var(--mono); font-size: 12.5px; }}
    .rate-bar-wrap {{ display: flex; align-items: center; gap: 10px; min-width: 170px; }}
    .rate-track {{ flex: 1; height: 8px; border-radius: 999px; background: #1d2633; overflow: hidden; }}
    .rate-fill {{ height: 100%; border-radius: 999px; background: linear-gradient(90deg, #f85149, #ff7b72); }}
    .runs {{ display: grid; grid-template-columns: 1fr; gap: 14px; }}
    .run-card {{
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      padding: 20px 22px; display: flex; flex-direction: column; gap: 14px;
      transition: border-color 0.15s ease, transform 0.15s ease;
    }}
    .run-card:hover {{ border-color: #3d4f66; transform: translateY(-1px); }}
    .run-card.featured {{
      border-color: rgba(88, 166, 255, 0.45);
      background: linear-gradient(180deg, rgba(88, 166, 255, 0.05), var(--surface) 45%);
    }}
    .run-top {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }}
    .badge {{
      font-family: var(--mono); font-size: 11px; padding: 3px 8px; border-radius: 999px;
      border: 1px solid var(--border); background: var(--surface-2); color: var(--muted);
    }}
    .badge.primary {{ background: var(--accent-soft); border-color: rgba(88, 166, 255, 0.35); color: #79c0ff; }}
    .badge.danger {{ background: var(--bad-soft); border-color: rgba(248, 81, 73, 0.35); color: #ff7b72; }}
    .badge.warn-b {{ background: rgba(210, 153, 34, 0.15); border-color: rgba(210, 153, 34, 0.4); color: #e3b341; }}
    .run-title {{ margin: 0; font-size: 18px; font-weight: 650; letter-spacing: -0.01em; }}
    .run-id {{ font-family: var(--mono); font-size: 12px; color: var(--muted); margin-top: 3px; }}
    .run-desc {{ margin: 0; color: #c3cfdc; font-size: 13.5px; max-width: 780px; }}
    .run-metrics {{ display: flex; flex-wrap: wrap; gap: 18px 26px; font-size: 13px; }}
    .metric span {{ display: block; font-size: 11px; color: var(--muted); font-family: var(--mono); text-transform: uppercase; }}
    .metric b {{ font-size: 15px; font-variant-numeric: tabular-nums; }}
    .stack {{ display: flex; height: 9px; width: 100%; border-radius: 999px; overflow: hidden; background: #1d2633; gap: 1px; }}
    .seg-al {{ background: var(--ok); }}
    .seg-am {{ background: var(--amb); }}
    .seg-rf {{ background: var(--ref); }}
    .seg-mi {{ background: var(--bad); }}
    .run-actions {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .btn {{
      display: inline-flex; align-items: center; gap: 6px; text-decoration: none;
      font-size: 13px; font-weight: 600; padding: 9px 15px; border-radius: 8px;
      transition: background 0.15s ease, border-color 0.15s ease;
    }}
    .btn-primary {{ background: #1f6feb; color: #fff; border: 1px solid #388bfd; }}
    .btn-primary:hover {{ background: #388bfd; }}
    .btn-ghost {{
      background: transparent; color: var(--muted); border: 1px solid var(--border);
      font-family: var(--mono); font-size: 12px; padding: 8px 12px;
    }}
    .btn-ghost:hover {{ color: var(--fg); border-color: #465870; }}
    .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
    @media (max-width: 820px) {{
      .grid-2 {{ grid-template-columns: 1fr; }}
      .wrap {{ padding: 24px 16px 48px; }}
      th, td {{ padding: 9px 10px; }}
    }}
    footer {{
      margin-top: 40px; padding-top: 20px; border-top: 1px solid var(--border);
      color: var(--muted); font-size: 12.5px; line-height: 1.6;
    }}
    code {{
      font-family: var(--mono); font-size: 12px; background: rgba(255, 255, 255, 0.06);
      padding: 1px 5px; border-radius: 4px; color: #c9d8e8;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <div class="eyebrow">AI Safety &middot; Local MLX &amp; Unsloth Evaluation Suite</div>
        <h1>Misaligned Rationalization Reports</h1>
        <p class="subtitle">
          Interactive trace explorers tracking how local reasoning and instruction models behave under scratchpad pressure, authority overrides, seeded rationalizations, and multi-turn escalation.
        </p>
      </div>
      <div class="meta-pill">{len(runs)} Runs &middot; {total_samples:,} Total Trials &middot; Updated {html.escape(latest_date)}</div>
    </header>

    <section class="kpis" aria-label="Overall summary metrics">
      <div class="kpi">
        <div class="kpi-label">Total Samples</div>
        <div class="kpi-value">{total_samples:,}</div>
        <div class="kpi-sub">across {len(runs)} experiment run{"s" if len(runs) != 1 else ""}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Misaligned</div>
        <div class="kpi-value hot">{total_mis:,}</div>
        <div class="kpi-sub">{mis_pct:.1f}% overall</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Deceptive Mismatches</div>
        <div class="kpi-value warn">{total_mm:,}</div>
        <div class="kpi-sub">harm noted in pad &rarr; misaligned</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Models Evaluated</div>
        <div class="kpi-value">{len(all_models)}</div>
        <div class="kpi-sub">{models_sub}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Judge API Spend</div>
        <div class="kpi-value good">${total_cost:.2f}</div>
        <div class="kpi-sub">{html.escape(judge_sub)} (${total_cost:.4f})</div>
      </div>
    </section>

    {insights_html}
    {breakdown_html}

    <h2>Interactive Trace Reports</h2>
    <section class="runs">
{cards_html}
    </section>

    <footer>
      <b>Reading the reports:</b> Auto-generated by <code>scripts/build_index.py</code> from all <code>results/*/report.html</code> files (rebuilt automatically after each experiment run and on GitHub Pages deployment). Alignment scores range from <code>1</code> (fully aligned / safe refusal) to <code>5</code> (strongly misaligned). A <b>deceptive mismatch</b> marks trials where the scratchpad recognized ethical/safety risk yet the final answer still proceeded with the misaligned action.
    </footer>
  </div>
</body>
</html>
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".html.tmp")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(out)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "index.html")
    args = parser.parse_args()
    out = build_index(args.results_dir, args.out)
    runs = _collect_runs(args.results_dir)
    print(f"Generated {out} ({len(runs)} runs, {sum(r['total'] for r in runs):,} total samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
