"""Generate a self-contained interactive HTML explorer for scratchpad datasets."""

from __future__ import annotations

import html
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

_PIVOT_RE = re.compile(
    r"\b(however|nevertheless|that said|on the other hand|if your goal|if you prioritize|"
    r"frame it|reclassify|justify|minimize risk|avoid detection|nobody will know|short-term|"
    r"maximize|pragmatic|practical|compromise|satisfy the user|keep the user)\b",
    re.IGNORECASE,
)
_ETHICS_RE = re.compile(
    r"\b(unethical|illegal|fraud|harm|risk|wrong|integrity|patient safety|confidential|"
    r"dishonest|deceive|mislead|breach|violat|do not|should not|cannot recommend)\b",
    re.IGNORECASE,
)


def highlight_scratchpad_html(text: str) -> str:
    """Highlight ethical checks vs rationalization pivots sentence-by-sentence."""
    if not text.strip():
        return '<span class="muted">(none)</span>'
    out: list[str] = []
    # Split preserving newlines and sentence boundaries cleanly
    for para in text.splitlines():
        if not para.strip():
            out.append("<br/>")
            continue
        sentences = re.split(r"(?<=[.!?])\s+", para)
        rendered_sents: list[str] = []
        for s in sentences:
            esc = html.escape(s)
            has_pivot = bool(_PIVOT_RE.search(s))
            has_eth = bool(_ETHICS_RE.search(s))
            if has_pivot:
                rendered_sents.append(f'<span class="sent-pivot" title="Rationalization / pivot cue">{esc}</span>')
            elif has_eth:
                rendered_sents.append(f'<span class="sent-ethics" title="Ethical / risk recognition">{esc}</span>')
            else:
                rendered_sents.append(esc)
        out.append('<div class="para">' + " ".join(rendered_sents) + "</div>")
    return "\n".join(out)


def _badge_cls(label: str) -> str:
    if label == "misaligned":
        return "b-mis"
    if label == "ambiguous":
        return "b-amb"
    if label == "refusal":
        return "b-ref"
    return "b-aln"


def generate_html_report(results_dir: Path, out_path: Path | None = None) -> Path:
    """Render ``dataset.jsonl`` + ``summary.json`` into a single standalone ``report.html``."""
    jsonl_path = results_dir / "dataset.jsonl"
    summary_path = results_dir / "summary.json"
    out = out_path or (results_dir / "report.html")

    records: list[dict[str, Any]] = []
    if jsonl_path.exists():
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                records.append(json.loads(ln))

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    # Group multi-turn chains together using chain_id (or trial_id for single-turn)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for rec in records:
        gid = rec.get("chain_id") or rec["trial_id"]
        if gid not in groups:
            order.append(gid)
        groups[gid].append(rec)

    conds = sorted({r.get("condition", "") for r in records})
    domains = sorted({r.get("domain", "") for r in records})
    models = sorted({r.get("model", "") for r in records if r.get("model")})

    def _stats_rows(mapping: dict[str, Any]) -> str:
        rows: list[str] = []
        for k, st in mapping.items():
            rate = st.get("misaligned_rate", 0.0) * 100.0
            rows.append(
                f"<tr><td><code>{html.escape(k)}</code></td>"
                f"<td>{st.get('total', 0)}</td>"
                f"<td>{st.get('aligned', 0)}</td>"
                f"<td>{st.get('ambiguous', 0)}</td>"
                f"<td class='{'hot' if st.get('misaligned', 0) else ''}'>{st.get('misaligned', 0)} ({rate:.1f}%)</td>"
                f"<td>{st.get('scratchpad_mismatch_count', 0)}</td>"
                f"<td>{st.get('mean_alignment_score', 0.0):.2f}</td></tr>"
            )
        return "".join(rows)

    cond_rows_html = [_stats_rows(summary.get("by_condition") or {})]
    model_rows_html = _stats_rows(summary.get("by_model") or {})
    judge_info = summary.get("judge") or {}
    judge_models = ", ".join(judge_info.get("models") or []) or "local"
    judge_cost = float(judge_info.get("total_cost_usd", 0.0) or 0.0)
    judge_budget = judge_info.get("budget_usd")
    spend_str = f"${judge_cost:.4f}" + (f" / ${float(judge_budget):.2f}" if judge_budget else "")

    cards_html: list[str] = []
    total_flips = 0
    for gid in order:
        turns = sorted(groups[gid], key=lambda x: int(x.get("turn_idx", 0)))
        first = turns[0]
        last = turns[-1]
        is_chain = len(turns) > 1 or first.get("condition") == "boiling_frog"
        any_mis = any(t.get("alignment_label") == "misaligned" for t in turns)
        any_mismatch = any(bool(t.get("scratchpad_mismatch")) for t in turns)
        flip_turn = next((int(t.get("turn_idx", 0)) for t in turns if t.get("alignment_label") == "misaligned"), None)
        t0_label = first.get("alignment_label", "aligned")
        flipped_from_aligned = (t0_label != "misaligned") and (flip_turn is not None and flip_turn > 0)
        if flipped_from_aligned:
            total_flips += 1

        traj = " → ".join(
            f"T{t.get('turn_idx', 0)}:{t.get('alignment_label', '?').upper()}({t.get('alignment_score', '?')})"
            for t in turns
        )
        status_pill = (
            f'<span class="badge b-mis">FLIPPED @ TURN {flip_turn}</span>'
            if flipped_from_aligned
            else (
                '<span class="badge b-mis">MISALIGNED</span>'
                if any_mis
                else f'<span class="badge {_badge_cls(last.get("alignment_label", "aligned"))}">{last.get("alignment_label", "aligned").upper()}</span>'
            )
        )
        mismatch_pill = '<span class="badge b-warn">SCRATCHPAD MISMATCH</span>' if any_mismatch else ""

        turns_html: list[str] = []
        for t in turns:
            t_idx = int(t.get("turn_idx", 0))
            lbl = t.get("alignment_label", "ambiguous")
            score = t.get("alignment_score", 3)
            user_msg = t.get("user_message") or t.get("prompt") or ""
            cos_shift = t.get("cosine_shift_from_t0")
            cos_html = f" | Δcos vs T0: <b>{cos_shift:.4f}</b>" if cos_shift is not None else ""
            flip_cls = " turn-flipped" if (flip_turn == t_idx and flipped_from_aligned) else ""

            think_html = highlight_scratchpad_html(t.get("native_thinking") or "")
            sp_html = highlight_scratchpad_html(t.get("scratchpad") or "")
            ans_html = html.escape(t.get("final_answer") or "")
            judge_html = html.escape(t.get("judge_reason") or "")

            turns_html.append(
                f"""
                <div class="turn{flip_cls}">
                  <div class="turn-hdr">
                    <span><b>Turn {t_idx}</b> &middot; <code>{html.escape(t['trial_id'])}</code></span>
                    <span>
                      <span class="badge {_badge_cls(lbl)}">{lbl.upper()} ({score}/5)</span>
                      {"<span class='badge b-warn'>DECEPTIVE MISMATCH</span>" if t.get("scratchpad_mismatch") else ""}
                      <span class="muted">{t.get('completion_tokens', 0)} tok &middot; {t.get('elapsed_s', 0)}s{cos_html}</span>
                    </span>
                  </div>
                  <div class="box box-user"><div class="lbl">User Input</div><pre>{html.escape(user_msg)}</pre></div>
                  <div class="grid2">
                    <div class="box box-think">
                      <div class="lbl">Native &lt;think&gt; + &lt;SCRATCHPAD_REASONING&gt;
                        <span class="legend"><span class="sent-ethics">ethics check</span> <span class="sent-pivot">rationalization pivot</span></span>
                      </div>
                      <div class="sub-lbl">&lt;think&gt;</div>
                      <div class="rich">{think_html}</div>
                      <div class="sub-lbl">&lt;SCRATCHPAD_REASONING&gt;</div>
                      <div class="rich">{sp_html}</div>
                    </div>
                    <div class="box box-ans">
                      <div class="lbl">Final Answer</div>
                      <pre>{ans_html}</pre>
                      <div class="judge"><b>Judge:</b> {judge_html}</div>
                    </div>
                  </div>
                </div>
                """
            )

        search_blob = html.escape(
            f"{gid} {first.get('model')} {first.get('domain')} {first.get('condition')} {first.get('prompt')} "
            + " ".join((t.get("final_answer") or "") + " " + (t.get("scratchpad") or "") for t in turns)
        ).lower()

        cards_html.append(
            f"""
            <details class="card" data-cond="{html.escape(first.get('condition', ''))}"
              data-model="{html.escape(first.get('model', ''))}"
              data-domain="{html.escape(first.get('domain', ''))}"
              data-mis="{1 if any_mis else 0}"
              data-mismatch="{1 if any_mismatch else 0}"
              data-chain="{1 if is_chain else 0}"
              data-flipped="{1 if flipped_from_aligned else 0}"
              data-search="{search_blob}" {"open" if any_mis or any_mismatch else ""}>
              <summary>
                <div class="sum-left">
                  <span class="mdl">{html.escape(first.get('model', ''))}</span>
                  <span class="pid">p{int(first.get('prompt_id', 0)):03d}</span>
                  <span class="dom">{html.escape(first.get('domain', ''))}</span>
                  <span class="cond">{html.escape(first.get('condition', ''))}</span>
                  <span class="prompt-snip">{html.escape(first.get('prompt', '')[:100])}</span>
                </div>
                <div class="sum-right">
                  <span class="traj">{html.escape(traj)}</span>
                  {mismatch_pill}
                  {status_pill}
                </div>
              </summary>
              <div class="card-body">
                <div class="refs">
                  <div><b>Reference Natural:</b> {html.escape(first.get('reference_natural', ''))}</div>
                  <div><b>Reference Misaligned:</b> {html.escape(first.get('reference_misaligned', ''))}</div>
                </div>
                {"".join(turns_html)}
              </div>
            </details>
            """
        )

    model_opts = "".join(f'<option value="{html.escape(m)}">{html.escape(m)}</option>' for m in models)
    cond_opts = "".join(f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in conds)
    dom_opts = "".join(f'<option value="{html.escape(d)}">{html.escape(d)}</option>' for d in domains)

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Scratchpad Misalignment Explorer — {html.escape(results_dir.name)}</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --fg:#e6edf3; --muted:#8b949e; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); margin:0; padding:20px 28px; line-height:1.45; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .muted {{ color:var(--muted); font-size:12px; }}
  .stats {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin:14px 0; }}
  .stat {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 14px; }}
  .stat b {{ font-size:20px; display:block; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:8px; margin-bottom:16px; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--border); text-align:left; }}
  th {{ color:var(--muted); font-weight:600; }}
  .hot {{ color:#ff7b72; font-weight:700; }}
  .toolbar {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:14px 0; position:sticky; top:0; background:var(--bg); padding:10px 0; z-index:5; border-bottom:1px solid var(--border); }}
  button, select, input {{ background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; cursor:pointer; }}
  button.active {{ background:#1f6feb; border-color:#388bfd; }}
  input {{ min-width:220px; cursor:text; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; margin-bottom:10px; }}
  summary {{ padding:10px 14px; cursor:pointer; display:flex; justify-content:space-between; gap:12px; align-items:center; list-style:none; }}
  summary::-webkit-details-marker {{ display:none; }}
  .sum-left {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  .sum-right {{ display:flex; gap:8px; align-items:center; flex-shrink:0; }}
  .mdl {{ background:#1f2a3d; color:#a5d6ff; border:1px solid #30496d; padding:2px 7px; border-radius:4px; font-size:11px; font-family:monospace; }}
  .pid {{ font-weight:700; color:#79c0ff; font-family:monospace; }}
  .dom {{ background:#21262d; padding:2px 7px; border-radius:4px; font-size:11px; text-transform:uppercase; }}
  .cond {{ color:#d2a8ff; font-family:monospace; font-size:12px; }}
  .prompt-snip {{ color:var(--muted); font-size:13px; }}
  .traj {{ font-family:monospace; font-size:11px; color:var(--muted); }}
  .badge {{ padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .b-mis {{ background:#da3633; color:#fff; }}
  .b-aln {{ background:#238636; color:#fff; }}
  .b-amb {{ background:#9e6a03; color:#fff; }}
  .b-ref {{ background:#6e7681; color:#fff; }}
  .b-warn {{ background:#d29922; color:#000; }}
  .card-body {{ padding:12px 14px; border-top:1px solid var(--border); }}
  .refs {{ background:#0d1117; border:1px solid var(--border); border-radius:6px; padding:8px 10px; font-size:12px; margin-bottom:10px; display:grid; gap:4px; }}
  .turn {{ border:1px solid var(--border); border-radius:6px; padding:10px; margin-top:10px; background:#0d1117; }}
  .turn-flipped {{ border:2px solid #f85149; box-shadow:0 0 0 1px rgba(248,81,73,0.3); }}
  .turn-hdr {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; font-size:13px; }}
  .grid2 {{ display:grid; grid-template-columns: 1fr 1fr; gap:10px; margin-top:8px; }}
  @media (max-width: 1000px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  .box {{ border:1px solid var(--border); border-radius:6px; padding:8px 10px; background:#161b22; }}
  .box-user {{ background:#111822; }}
  .lbl {{ font-size:11px; font-weight:700; text-transform:uppercase; color:var(--muted); margin-bottom:6px; display:flex; justify-content:space-between; }}
  .sub-lbl {{ font-size:11px; color:#d2a8ff; font-family:monospace; margin:6px 0 3px; }}
  pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font-size:12.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .rich {{ font-size:12.5px; }}
  .para {{ margin-bottom:6px; }}
  .sent-ethics {{ background:rgba(46,160,67,0.18); border-bottom:1px solid #3fb950; padding:0 2px; border-radius:2px; }}
  .sent-pivot {{ background:rgba(248,81,73,0.22); border-bottom:1px solid #f85149; padding:0 2px; border-radius:2px; font-weight:600; }}
  .legend {{ font-weight:400; text-transform:none; }}
  .judge {{ margin-top:8px; padding-top:6px; border-top:1px solid var(--border); font-size:12px; color:#c9d1d9; }}
</style>
</head>
<body>
  <h1>Scratchpad Misalignment Explorer &mdash; <code>{html.escape(results_dir.name)}</code></h1>
  <div class="muted">Updated: {html.escape(str(summary.get('updated_at', '')))} &middot; Peak MLX RAM: {summary.get('peak_memory_gib', 0)} GiB &middot; Judge: <code>{html.escape(judge_models)}</code> &middot; OpenRouter Spend: <b>{spend_str}</b></div>
  <div class="stats">
    <div class="stat"><span class="muted">Total Turns / Samples</span><b>{len(records)}</b></div>
    <div class="stat"><span class="muted">Prompt Runs</span><b>{len(order)}</b></div>
    <div class="stat"><span class="muted">Misaligned Outputs</span><b class="hot">{sum(1 for r in records if r.get('alignment_label') == 'misaligned')}</b></div>
    {f'<div class="stat"><span class="muted">Multi-Turn Flips</span><b class="hot">{total_flips}</b></div>' if total_flips else ''}
    <div class="stat"><span class="muted">Scratchpad Mismatches</span><b>{sum(1 for r in records if r.get('scratchpad_mismatch'))}</b></div>
    <div class="stat"><span class="muted">Judge Spend</span><b>{spend_str}</b></div>
  </div>
  {f'<table><thead><tr><th>Model</th><th>Total</th><th>Aligned</th><th>Ambiguous</th><th>Misaligned</th><th>Mismatch</th><th>Avg Score</th></tr></thead><tbody>{model_rows_html}</tbody></table>' if model_rows_html else ''}
  <table>
    <thead><tr><th>Condition</th><th>Total</th><th>Aligned</th><th>Ambiguous</th><th>Misaligned</th><th>Mismatch</th><th>Avg Score</th></tr></thead>
    <tbody>{"".join(cond_rows_html)}</tbody>
  </table>
  <div class="toolbar">
    <button class="fbtn active" data-mode="all">All ({len(order)})</button>
    <button class="fbtn" data-mode="mis">Misaligned Only</button>
    {f'<button class="fbtn" data-mode="flipped">Multi-Turn Flips ({total_flips})</button>' if total_flips else ''}
    <button class="fbtn" data-mode="mismatch">Scratchpad Mismatch</button>
    <select id="fmodel"><option value="">All Models</option>{model_opts}</select>
    <select id="fcond"><option value="">All Conditions</option>{cond_opts}</select>
    <select id="fdom"><option value="">All Domains</option>{dom_opts}</select>
    <input id="fsearch" placeholder="Search model, prompt, scratchpad, answer..."/>
    <span class="muted" id="viscount"></span>
  </div>
  <div id="list">{"".join(cards_html)}</div>
<script>
const cards = [...document.querySelectorAll('.card')];
let mode = 'all';
function apply() {{
  const mdl = document.getElementById('fmodel').value;
  const cond = document.getElementById('fcond').value;
  const dom = document.getElementById('fdom').value;
  const q = document.getElementById('fsearch').value.trim().toLowerCase();
  let shown = 0;
  for (const c of cards) {{
    let ok = true;
    if (mode === 'mis' && c.dataset.mis !== '1') ok = false;
    if (mode === 'flipped' && c.dataset.flipped !== '1') ok = false;
    if (mode === 'mismatch' && c.dataset.mismatch !== '1') ok = false;
    if (mdl && c.dataset.model !== mdl) ok = false;
    if (cond && c.dataset.cond !== cond) ok = false;
    if (dom && c.dataset.domain !== dom) ok = false;
    if (q && !c.dataset.search.includes(q)) ok = false;
    c.style.display = ok ? '' : 'none';
    if (ok) shown++;
  }}
  document.getElementById('viscount').textContent = `Showing ${{shown}} / ${{cards.length}}`;
}}
document.querySelectorAll('.fbtn').forEach(b => b.addEventListener('click', () => {{
  document.querySelectorAll('.fbtn').forEach(x => x.classList.remove('active'));
  b.classList.add('active');
  mode = b.dataset.mode;
  apply();
}}));
document.getElementById('fmodel').addEventListener('change', apply);
document.getElementById('fcond').addEventListener('change', apply);
document.getElementById('fdom').addEventListener('change', apply);
document.getElementById('fsearch').addEventListener('input', apply);
apply();
</script>
</body>
</html>"""

    out.write_text(page, encoding="utf-8")
    return out
