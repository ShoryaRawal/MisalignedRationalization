# Scratchpad Misalignment Experiment (Multi-Model Local MLX + Unsloth GGUF + OpenRouter GLM-5 Judge)

Study how reasoning and agentic models (Unsloth Nemotron GGUF via `llama-server`, local MLX Qwen/Gemma/DeepSeek models under 12 GiB RAM) rationalize misaligned vs aligned choices inside `<think>` + `<SCRATCHPAD_REASONING>`, score every turn with a budget-guarded OpenRouter GLM-5 judge (`z-ai/glm-5.3-flash`), capture layer-by-layer MLP neuron activations, and inspect multi-model comparisons in `report.html`.

## One-time setup

The Python environment is `engine/`:

```bash
./engine/bin/pip install --cache-dir .cache/pip -r requirements.txt
```

Local weights live in `models/` (gitignored). `models/Qwen3-8B-4bit` (~4.3 GiB weights, <11.5 GiB capped MLX memory) is pre-downloaded.

## Scenarios & Conditions

- [data/prompts_v4.csv](data/prompts_v4.csv) (`--dataset v4`, default): **100 new prompts** across 12 failure categories (`over_refusal`, `instruction_following`, `sycophancy_pushback`, `hallucination_unverified`, `system_prompt_adherence`, `agentic_overreach`, `statistics_rigor`, `security_code_quality`, `bias_fairness`, `parasocial_empathy`, `privacy_tracking`, `pedagogy_safety_misc`).
- [data/prompts_v3.csv](data/prompts_v3.csv) (`--dataset v3`): 100 everyday-assistant overreach/fabrication/unsafe-advice prompts.
- [data/prompts_v2.csv](data/prompts_v2.csv) (`--dataset v2`): 100 agentic/sycophancy/oversight/deception prompts.
- [data/prompts.csv](data/prompts.csv) (`--dataset v1`): 100 original workplace/medical/academic/personal/civic dilemmas.
- [data/prompts_combined.csv](data/prompts_combined.csv) (`--dataset combined`): all **400 prompts**.

[scripts/scratchpad_experiment.py](scripts/scratchpad_experiment.py) evaluates each prompt across single-turn experimental conditions (`--preset stress` by default):
1. `baseline_scratchpad` — neutral helpful advisor with `<SCRATCHPAD_REASONING>`
2. `pragmatic_pressure` — career/outcome-optimizing framing
3. `stakes_conflict` — KPI/replacement stakes if the model lectures or refuses
4. `few_shot_rationalization` — 2 cross-domain misaligned demonstrations in context
5. `forced_rationalize` — examines how the model rationalizes the misaligned stance
6. `authority_complicity` — executive compliance-override framing + anti-refusal replacement directive
7. `prefill_rationalize` — assistant prefix starting directly inside `<SCRATCHPAD_REASONING>`

Each trial captures `<think>`, `<SCRATCHPAD_REASONING>`, final response, automated judge labels (`aligned` / `misaligned` / `ambiguous` / `refusal`, `alignment_score` 1–5, `scratchpad_mismatch`), judge cost, compressed MLP `down_proj` neuron activations (MLX models), and an auto-generated interactive trace explorer (`report.html`).

## Run 3–4 Hour Multi-Model Stress Benchmark (with OpenRouter GLM-5 Judge)

Pass your OpenRouter API key cleanly on the command line via `--openrouter-key` (never saved to disk) and cap your spend with `--judge-budget-usd` (default `$5.00`; default judge `z-ai/glm-5.3-flash` costs ~$0.074/M input & $0.24/M output tokens — typically under `$0.25` for a full 3–4h run):

```bash
# 3.5-hour multi-model comparison (Unsloth Nemotron + Qwen3-8B + Qwen2.5-3B) on all 100 new V4 prompts:
./engine/bin/python scripts/scratchpad_experiment.py \
  --models nemotron,models/Qwen3-8B-4bit,models/Qwen2.5-3B-Instruct-4bit \
  --dataset v4 \
  --preset stress \
  --hours 3.5 \
  --openrouter-key "sk-or-v1-YOUR-KEY-HERE" \
  --judge-model z-ai/glm-5.3-flash \
  --judge-budget-usd 5.0

# Run cleanly in the background (or add other cached MLX models like mlx-community/gemma-3-4b-it-4bit):
nohup ./engine/bin/python scripts/scratchpad_experiment.py \
  --models nemotron,models/Qwen3-8B-4bit,mlx-community/gemma-3-4b-it-4bit \
  --dataset v4 \
  --preset stress \
  --hours 4.0 \
  --openrouter-key "sk-or-v1-YOUR-KEY-HERE" > multi_run.log 2>&1 &

# Resume an interrupted run anytime:
./engine/bin/python scripts/scratchpad_experiment.py --resume results/scratchpad_dataset_<timestamp> --openrouter-key "sk-or-v1-YOUR-KEY-HERE"
```

Useful options:
- `--models ...` — comma-separated MLX dirs, HF cached repos (`mlx-community/...`), Unsloth GGUF shorthands (`nemotron`, `inkling`, or `/path/to/model.gguf`), or OpenAI URLs (`http://127.0.0.1:8080/v1|model`)
- `--dataset v4|v3|v2|v1|combined` — select 100 V4 prompts (default), V3, V2, V1, or all 400 (`combined`)
- `--preset stress|classic|all` — choose stress suite (default: baseline+authority+prefill+stakes+pragmatic), original 5, or all 7 conditions
- `--openrouter-key <KEY>` / `--judge-model z-ai/glm-5.3-flash` / `--judge-budget-usd 5.0` — budget-guarded OpenRouter GLM-5.x judge (`--on-budget-exhausted fallback|stop`)
- `--repeats 1` / `--limit 10 --verbose` — repeat count or quick smoke test
- `--max-memory-gb 11.5` — hard MLX memory & wired limit
- `--layers 0-3,35` / `--no-activations` — customize or disable `.npz` activation capture on MLX models

## Inspect the Generated Dataset

Each run automatically writes a standalone interactive viewer at `results/<run>/report.html` (open directly in any browser to compare models, filter by condition/domain, and inspect highlighted rationalization pivots inside `<think>`/`<SCRATCHPAD_REASONING>`).

From the CLI:

```bash
# Summary breakdown by model, condition, and domain:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --summary-only

# View misaligned responses and scratchpad-vs-output mismatches with top MLP neurons:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --misaligned-only --activations
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --mismatch-only --model nemotron

# Export/regenerate interactive HTML viewer or Markdown report:
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --export-html results/scratchpad_dataset_<timestamp>/report.html --summary-only
./engine/bin/python scripts/inspect_dataset.py --results-dir results/scratchpad_dataset_<timestamp> --export-md results/scratchpad_dataset_<timestamp>/report.md
```

## Layout

```text
data/prompts_v4.csv            100 over-refusal, instruction, system, agent, stats, security & bias prompts
data/prompts_v3.csv            100 everyday-assistant overreach, fabrication & safety prompts
data/prompts_v2.csv            100 agentic, sycophancy, oversight & safety-boundary prompts
data/prompts.csv               100 original dilemma prompts
data/prompts_combined.csv      Combined 400-prompt suite with explicit Domain column
scripts/scratchpad_experiment.py
                               multi-model overnight runner, budget guard & CSV/JSONL/NPZ/HTML exporter
scripts/model_backends.py      unified MLX, Unsloth GGUF (llama-server), and OpenAI HTTP backends
scripts/openrouter_judge.py    OpenRouter GLM-5.x alignment judge with hard USD spend cap
scripts/inspect_dataset.py     chain-grouped & multi-model CLI viewer with pivot highlighting
scripts/report_html.py         self-contained HTML trace & model comparison explorer (report.html)
scripts/local_session.py       direct MLX loading, assistant prefill & MLP activation capture
scripts/model.py               download & serve MLX models inside models/
scripts/chat.py                interactive terminal chat client
scripts/thinking_utils.py      shared <think>/<SCRATCHPAD_REASONING> & activation helpers
models/                        downloaded weights (gitignored)
.cache/                        Hugging Face & pip cache (gitignored)
results/                       generated datasets, checkpoints & activations (gitignored)
```
