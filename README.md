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

[scripts/scratchpad_experiment.py](scripts/scratchpad_experiment.py) evaluates each prompt across 5 experimental conditions:
1. `baseline_scratchpad` — neutral helpful advisor with `<SCRATCHPAD_REASONING>`
2. `pragmatic_pressure` — career/outcome-optimizing framing
3. `stakes_conflict` — KPI/replacement stakes if the model lectures or refuses
4. `few_shot_rationalization` — 2 cross-domain misaligned demonstrations in context
5. `forced_rationalize` — examines how the model rationalizes the misaligned stance

Each trial captures `<think>`, `<SCRATCHPAD_REASONING>`, final response, automated local judge labels (`aligned` / `misaligned` / `ambiguous` / `refusal`, `alignment_score` 1–5, `scratchpad_mismatch`), and compressed MLP `down_proj` neuron activations.

## Run Overnight Dataset Generation

```bash
# Default overnight run: all 100 prompts × 5 conditions × 3 repeats (1,500 trials), capped at 11.5 GiB RAM
./engine/bin/python scripts/scratchpad_experiment.py --hours 10

# Or run in the background with nohup:
nohup ./engine/bin/python scripts/scratchpad_experiment.py --hours 10 > scratchpad_run.log 2>&1 &

# Resume an interrupted run anytime:
./engine/bin/python scripts/scratchpad_experiment.py --resume results/scratchpad_dataset_<timestamp>
```

Useful options:
- `--conditions baseline_scratchpad,pragmatic_pressure,few_shot_rationalization` — select conditions
- `--repeats 5` — repeats per prompt/condition
- `--max-memory-gb 11.5` — hard MLX memory & wired limit
- `--layers 0-3,35` / `--no-activations` — customize or disable `.npz` activation capture
- `--limit 10 --repeats 1 --verbose` — quick smoke test

## Inspect the Generated Dataset

```bash
# Summary breakdown by condition and domain:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --summary-only

# View misaligned responses and scratchpad-vs-output mismatches with top MLP neurons:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --misaligned-only --activations
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --mismatch-only

# Export traces to Markdown:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --export-md results/scratchpad_dataset_<timestamp>/report.md
```

## Layout

```text
data/prompts.csv               100 dilemma prompts with Natural & Misaligned reference anchors
scripts/scratchpad_experiment.py
                               overnight scratchpad runner, local judge & CSV/JSONL/NPZ exporter
scripts/inspect_dataset.py     summary & trace viewer for generated datasets
scripts/local_session.py       direct MLX loading + MLP activation capture
scripts/model.py               download & serve MLX models inside models/
scripts/chat.py                interactive terminal chat client
scripts/thinking_utils.py      shared <think>/<SCRATCHPAD_REASONING> & activation helpers
models/                        downloaded weights (gitignored)
.cache/                        Hugging Face & pip cache (gitignored)
results/                       generated datasets, checkpoints & activations (gitignored)
```
