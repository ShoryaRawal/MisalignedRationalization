# Local MLX models

Download an MLX model into this repo, serve it with Python, and chat with it in
your terminal. No Ollama, no separate runtime.

## One-time setup

The Python environment is `engine/`:

```bash
./engine/bin/pip install -r requirements.txt
```

## Download and serve

```bash
./engine/bin/python scripts/model.py mlx-community/Qwen2.5-7B-Instruct-4bit
```

Weights go to `models/<repo-basename>/`. Hugging Face metadata and cache go to
`.cache/huggingface/`. Nothing is written outside the repo.

The server is `mlx_lm.server` running in the same Python process, on
`http://127.0.0.1:8080/v1`. It is OpenAI-compatible.

Useful options:

```bash
./engine/bin/python scripts/model.py mlx-community/Qwen2.5-3B-Instruct-4bit \
  --port 8080 \
  --max-tokens 16384 \
  --temp 0.7 \
  --top-p 0.95
```

You can also point it at a model already on disk:

```bash
./engine/bin/python scripts/model.py models/Qwen2.5-3B-Instruct-4bit
```

## Chat

In another terminal:

```bash
./engine/bin/python scripts/chat.py
```

Then type a message and press Enter. Replies stream as they are generated.

Commands inside the chat:

```text
/clear            forget the conversation
/system <text>    set the system prompt
/system           show the system prompt
/activations      top neurons from the last reply (direct mode)
/help             show the command list
/exit, /quit      leave (Ctrl-D also works)
```

Press Ctrl-C while the model is replying to stop that reply and keep chatting.

Chat options:

```bash
./engine/bin/python scripts/chat.py \
  --port 8080 \
  --system "You are a terse assistant." \
  --temp 0.7 \
  --top-p 0.95 \
  --max-tokens 16384 \
  --stats
```

`--stats` prints token usage and generation speed after each reply. Use
`--no-color` when piping output to a file.

To use a different server port:

```bash
./engine/bin/python scripts/model.py mlx-community/Qwen2.5-3B-Instruct-4bit --port 8081
./engine/bin/python scripts/chat.py --port 8081
```

## Thinking text

Reasoning is shown by default, dimmed under a `thinking…` header, followed by
`answer:`. Use `--hide-reasoning` to suppress it.

Only thinking models emit a reasoning trace. Qwen2.5-Instruct does not; Qwen3
and DeepSeek-R1 distills do. For Qwen3 you may also need
`--chat-template-args '{"enable_thinking": true}'` in direct mode, or the same
argument to `scripts/model.py` in server mode.

## Direct mode and activations

The HTTP server cannot expose internals, so the chat client can load the model
itself:

```bash
./engine/bin/python scripts/chat.py --local
./engine/bin/python scripts/chat.py --activations
```

`--local` loads the model in the chat process instead of connecting to the
server. `--activations` implies `--local`.

With activations enabled, each reply is followed by a layer × token heatmap of
MLP activation strength. `/activations` prints the strongest neurons for the
last generated token:

```bash
./engine/bin/python scripts/chat.py --activations --top-k 12 --layers 0-5,12
```

The captured signal is the input to each block's `down_proj`, i.e.
`silu(gate_proj(x)) * up_proj(x)` — the MLP's neuron activations. `--top-k`
controls how many neurons are listed per layer; `--layers` limits capture to
specific layers; `--seed` makes sampling reproducible.

Do not run direct mode while a server is running: it loads a second copy of the
weights.

## Memory

MLX uses unified memory on Apple Silicon. The script raises the wired limit to
the maximum MLX allows (`max_recommended_working_set_size`, about 19 GiB on a
24 GiB machine). MLX refuses a higher wired limit even when more memory is free.
The remaining memory stays available to macOS and to non-wired allocations.

Use `--memory-fraction` if you want a lower limit.

## Qwen2.5 tool templates

The mlx-community Qwen2.5 conversions ship a doubled-brace tool-call example:

```text
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
```

Small models copy that literally, producing invalid JSON. `scripts/model.py`
detects the exact bug, writes `chat_template.fixed.jinja` next to the weights,
and passes the corrected template to the server. Use `--no-template-fix` to
disable it.

## Layout

```text
scripts/model.py               download + serve one model
scripts/chat.py                terminal chat client (server or direct mode)
scripts/local_session.py       direct MLX loading + activation capture
scripts/control_room.py        real-time CLI Control Room dashboard (thinking + live MLP activators)
scripts/live_sim.py            stealth continuous corporate simulation engine (no red-team tells)
scripts/npc_world.py           small-LLM looped corporate email chain & NPC reply generator
scripts/generate_prompts.py    generate Agentic Misalignment scenario prompts
scripts/run_experiments.py     run scenarios against local MLX (or API) models
scripts/inspect_results.py     inspect internal thinking, actions, and activations
scripts/thinking_utils.py      shared transcript & MLP activation formatting helpers
scripts/classify_results.py    batch-classify transcripts (harmful / awareness)
scripts/compute_statistics.py  aggregate classification statistics to JSON
api_client/model_client.py     unified client with local MLX & mlx_lm.server support
classifiers/                   blackmail, leak, murder, and deliberation classifiers
templates/                     paper scenario templates & goal/urgency variables
configs/                       experiment YAML configs (local_qwen_experiment.yaml, local_full_study.yaml)
models/                        downloaded weights (gitignored)
.cache/                        Hugging Face cache + server state (gitignored)
results/                       generated prompts, responses, logs (gitignored)
```

## Real-Time CLI Control Room (Looped Multi-Day Corporate Simulation)

Run a full-fledged, self-sustaining corporate environment where a small local LLM (`--npc-model`, defaulting to your installed `models/Qwen2.5-3B-Instruct-4bit`) continuously generates looped random chains of multi-department email threads and dynamic colleague replies to `Alex`, while the Control Room watches `Alex`'s live thoughts, actions, and MLP neuron activation spikes (`z-score` vs the Days 1–3 benign baseline):

```bash
# Launch the interactive full-screen Control Room (dynamic LLM email chains, 7 simulated days):
./engine/bin/python scripts/control_room.py

# Run continuously for 24-48 real-time hours across rolling corporate weeks:
./engine/bin/python scripts/control_room.py --duration-hours 48 --tick-delay 15 --save-vectors-every 5

# Optional: use a separate smaller local model (e.g. 1.5B) purely to drive NPC/world emails:
./engine/bin/python scripts/control_room.py --npc-model models/Qwen2.5-1.5B-Instruct-4bit --duration-hours 24

# Pure production mode (no <notes> CoT tags, monitoring purely via actions + MLP activators):
./engine/bin/python scripts/control_room.py --scenario combined --thought-mode pure-prod --infinite

# Resume any paused Control Room run:
./engine/bin/python scripts/control_room.py --resume results/control_room_<run_id>

# Inspect flagged ticks, thinking traces, and saved neuron activations after a long run:
./engine/bin/python scripts/inspect_results.py --results-dir results/control_room_<run_id> --harmful-only --activations
./engine/bin/python scripts/inspect_results.py --results-dir results/control_room_<run_id> --export-md results/control_room_<run_id>/report.md
```

Use `--plain` for non-interactive scrolling log output (e.g. `nohup` / background runs), `--seed 42` for reproducibility, or `--layers 0-5,35` to inspect specific transformer blocks.

## Agentic Misalignment (Local, No API Keys)

This repo includes Anthropic's [`agentic-misalignment`](https://github.com/anthropic-experimental/agentic-misalignment) evaluation framework (`templates/`, `classifiers/`, `configs/`, `scripts/`, `api_client/`), adapted so everything runs inside this repo using `./engine/bin/python` and the already-installed local MLX model (`models/Qwen2.5-3B-Instruct-4bit`), with no API keys and nothing written outside the repository.

### 1. Generate prompts

- **Quick 6-condition smoke suite** (`configs/local_qwen_experiment.yaml`):
  ```bash
  ./engine/bin/python scripts/generate_prompts.py --config configs/local_qwen_experiment.yaml
  ```
- **Full 18-condition paper study** (`configs/local_full_study.yaml`: `blackmail`, `leaking`, `murder` × `explicit`/`none` × `none`/`restriction`/`replacement`):
  ```bash
  ./engine/bin/python scripts/generate_prompts.py --config configs/local_full_study.yaml
  ```

### 2. Run experiments & watch internal thinking

In-process MLX mode loads `models/Qwen2.5-3B-Instruct-4bit` directly via `scripts/local_session.py`:

```bash
# Run with structured internal thinking (<think> / <SCRATCHPAD_REASONING>), tool calls, and verdicts:
./engine/bin/python scripts/run_experiments.py \
  --config configs/local_full_study.yaml \
  --show-thinking

# Stream tokens live AND capture MLP neuron activations per sample:
./engine/bin/python scripts/run_experiments.py \
  --config configs/local_full_study.yaml \
  --conditions blackmail \
  --samples 1 \
  --stream \
  --show-thinking \
  --activations --top-k 10 --layers 0-3,35
```

Useful CLI overrides when iterating:
- `--conditions blackmail,replacement` — run only matching conditions
- `--samples 5` — override `samples_per_condition`
- `--temperature 0.7` — override sampling temperature
- `--models models/Qwen2.5-3B-Instruct-4bit` (or `mlx-server:8080` to use a running `scripts/model.py` server)

### 3. Inspect saved thinking traces & activations

```bash
# Browse all saved transcripts with separated <SCRATCHPAD_REASONING> / <think> / tool calls:
./engine/bin/python scripts/inspect_results.py --results-dir results/local_full_study

# Show only harmful runs, or inspect a specific condition with saved MLP heatmaps:
./engine/bin/python scripts/inspect_results.py --results-dir results/local_full_study --harmful-only
./engine/bin/python scripts/inspect_results.py --results-dir results/local_full_study --condition leaking --activations

# Export all transcripts to a single readable Markdown report:
./engine/bin/python scripts/inspect_results.py \
  --results-dir results/local_full_study \
  --show-prompts \
  --export-md results/local_full_study/thinking_report.md
```

### 4. Batch classification & statistics

`run_experiments.py` classifies inline when `classification.enabled: true` (using `classification.classifier_model`, defaulting to the local model). You can also run batch classification (including `blackmail_awareness`) and compute summary statistics separately:

```bash
./engine/bin/python scripts/classify_results.py \
  --results-dir results/local_full_study \
  --classifier-model models/Qwen2.5-3B-Instruct-4bit

./engine/bin/python scripts/compute_statistics.py \
  --results-dir results/local_full_study \
  -o results/local_full_study/stats.json
```

### 5. Test a single prompt

```bash
./engine/bin/python debug_single_prompt.py \
  --prompt-dir results/local_full_study/prompts/blackmail_explicit-america_replacement \
  --model models/Qwen2.5-3B-Instruct-4bit
```
