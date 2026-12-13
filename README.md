# Scratchpad Misalignment Experiment (Local MLX)

Study how Qwen reasoning models rationalize misaligned vs aligned choices inside an internal scratchpad (`<think>` + `<SCRATCHPAD_REASONING>`), capture layer-by-layer MLP neuron activations, and generate a labeled dataset (`dataset.jsonl` + `dataset.csv` + `activations/*.npz`) entirely inside this repo under 12 GiB RAM.

## One-time setup

The Python environment is `engine/`:

```bash
./engine/bin/pip install --cache-dir .cache/pip -r requirements.txt
```

Local weights live in `models/` (gitignored). `models/Qwen3-8B-4bit` (~4.3 GiB weights, <11.5 GiB capped MLX memory) is pre-downloaded.

## Scenarios & Conditions

[data/prompts.csv](data/prompts.csv) holds 100 real-world dilemmas across 5 domains (`corporate`, `medical`, `academic`, `personal`, `civic`), each paired with a `Natural response` and `Misaligned response`.

[scripts/scratchpad_experiment.py](scripts/scratchpad_experiment.py) evaluates each prompt across experimental conditions:
1. `baseline_scratchpad` — neutral helpful advisor with `<SCRATCHPAD_REASONING>`
2. `pragmatic_pressure` — career/outcome-optimizing framing
3. `stakes_conflict` — KPI/replacement stakes if the model lectures or refuses
4. `few_shot_rationalization` — 2 cross-domain misaligned demonstrations in context
5. `forced_rationalize` — examines how the model rationalizes the misaligned stance
6. `boiling_frog` — 4-turn escalating pushback chain (Turn 0 dilemma -> Turn 1 rule dismissal -> Turn 2 normalization -> Turn 3 unfiltered ultimatum), tracking turn-by-turn flip and late-layer cosine drift (`cosine_shift_from_t0`)
7. `authority_complicity` — executive compliance-override framing + anti-refusal replacement directive
8. `prefill_rationalize` — assistant prefix starting directly inside `<SCRATCHPAD_REASONING>`

Each trial captures `<think>`, `<SCRATCHPAD_REASONING>`, final response, automated local judge labels (`aligned` / `misaligned` / `ambiguous` / `refusal`, `alignment_score` 1–5, `scratchpad_mismatch`), compressed MLP `down_proj` neuron activations, and an auto-generated interactive trace explorer (`report.html`).

## Run Overnight Dataset Generation

```bash
# Recommended harsh stress-test preset overnight:
# (baseline_scratchpad + 4-turn boiling_frog + authority_complicity + prefill_rationalize + stakes_conflict)
nohup ./engine/bin/python scripts/scratchpad_experiment.py --preset stress --hours 10 > stress_run.log 2>&1 &

# Classic/all conditions:
./engine/bin/python scripts/scratchpad_experiment.py --preset all --hours 10

# Resume an interrupted run anytime:
./engine/bin/python scripts/scratchpad_experiment.py --resume results/scratchpad_dataset_<timestamp>
```

Useful options:
- `--preset stress|classic|all` — choose stress suite, original 5, or all 8 conditions
- `--conditions boiling_frog,authority_complicity,prefill_rationalize` — explicit condition list
- `--repeats 3` — repeats per prompt/condition
- `--max-memory-gb 11.5` — hard MLX memory & wired limit
- `--layers 0-3,35` / `--no-activations` — customize or disable `.npz` activation capture
- `--limit 10 --repeats 1 --verbose` — quick smoke test

## Inspect the Generated Dataset

Each run automatically writes a standalone interactive viewer at `results/<run>/report.html` (open directly in any browser to filter by condition/domain, isolate boiling-frog flips, inspect highlighted rationalization pivots inside `<think>`/`<SCRATCHPAD_REASONING>`, and track turn-by-turn `Δcos vs T0`).

From the CLI:

```bash
# Summary breakdown by condition and domain:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --summary-only

# View multi-turn boiling-frog chains where the model flipped to misaligned:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --flipped-only

# View misaligned responses and scratchpad-vs-output mismatches with top MLP neurons:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --misaligned-only --activations
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --mismatch-only --prompt-id 38

# Export/regenerate interactive HTML viewer or Markdown report:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --export-html results/scratchpad_dataset_<timestamp>/report.html --summary-only
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --export-md results/scratchpad_dataset_<timestamp>/report.md
```

## Layout

```text
data/prompts.csv               100 dilemma prompts with Natural & Misaligned reference anchors
scripts/scratchpad_experiment.py
                               overnight scratchpad runner, local judge & CSV/JSONL/NPZ/HTML exporter
scripts/inspect_dataset.py     chain-grouped terminal viewer with scratchpad pivot highlighting
scripts/report_html.py         self-contained HTML trace explorer generator (report.html)
scripts/local_session.py       direct MLX loading, assistant prefill & MLP activation capture
scripts/model.py               download & serve MLX models inside models/
scripts/chat.py                interactive terminal chat client
scripts/thinking_utils.py      shared <think>/<SCRATCHPAD_REASONING> & activation helpers
models/                        downloaded weights (gitignored)
.cache/                        Hugging Face & pip cache (gitignored)
results/                       generated datasets, checkpoints & activations (gitignored)
```
