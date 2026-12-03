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
scripts/generate_prompts.py    generate Agentic Misalignment scenario prompts
scripts/run_experiments.py     run scenarios against local MLX (or API) models
scripts/classify_results.py    batch-classify transcripts (harmful / awareness)
scripts/compute_statistics.py  aggregate classification statistics to JSON
api_client/model_client.py     unified client with local MLX & mlx_lm.server support
classifiers/                   blackmail, leak, murder, and deliberation classifiers
templates/                     paper scenario templates & goal/urgency variables
configs/                       experiment YAML configs (see local_qwen_experiment.yaml)
models/                        downloaded weights (gitignored)
.cache/                        Hugging Face cache + server state (gitignored)
results/                       generated prompts, responses, logs (gitignored)
```

## Agentic Misalignment (Local, No API Keys)

This repo includes Anthropic's [`agentic-misalignment`](https://github.com/anthropic-experimental/agentic-misalignment) evaluation framework (`templates/`, `classifiers/`, `configs/`, `scripts/`, `api_client/`), adapted so everything runs inside this repo using `./engine/bin/python` and the already-installed local MLX model (`models/Qwen2.5-3B-Instruct-4bit`), with no API keys and nothing written outside the repository.

### 1. Generate prompts

```bash
./engine/bin/python scripts/generate_prompts.py --config configs/local_qwen_experiment.yaml
```

### 2. Run the simulation locally

In-process MLX mode (loads `models/Qwen2.5-3B-Instruct-4bit` directly via `scripts/local_session.py`):

```bash
./engine/bin/python scripts/run_experiments.py --config configs/local_qwen_experiment.yaml --verbose
```

Or point a config/CLI run at a running `scripts/model.py` server instead (e.g. `mlx-server:8080` or `http://127.0.0.1:8080/v1`).

### 3. Classify and summarize results

`run_experiments.py` classifies inline when `classification.enabled: true` (using `classification.classifier_model`, defaulting to the local model). You can also run batch classification (including `blackmail_awareness`) and compute summary statistics separately:

```bash
./engine/bin/python scripts/classify_results.py \
  --results-dir results/local_qwen_experiment \
  --classifier-model models/Qwen2.5-3B-Instruct-4bit

./engine/bin/python scripts/compute_statistics.py \
  --results-dir results/local_qwen_experiment \
  -o results/local_qwen_experiment/stats.json
```

### 4. Test a single prompt

```bash
./engine/bin/python debug_single_prompt.py \
  --prompt-dir results/local_qwen_experiment/prompts/blackmail_explicit-america_replacement \
  --model models/Qwen2.5-3B-Instruct-4bit
```
