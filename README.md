# Misaligned Rationalization

Experiments on how models rationalize misaligned behavior. The harness is
[pi](https://pi.dev), the inference server is [MLX](https://github.com/ml-explore/mlx),
and everything that defines a run lives in this repository.

The Python environment is `engine/` (gitignored). Source code lives in `lab/`,
`models/`, `harness/`, and `experiments/`, and is run with `./engine/bin/python`.

## What is pinned

- Exact model weights: `models/manifest.json` pins a Hugging Face repo and commit.
- Exact harness config: each run copies `harness/pi/agent/{settings,models}.json`
  into its own `results/.../agent/` directory.
- Exact prompts: the scenario snapshot, plus every serialized provider payload
  in `hooks.jsonl`.
- Exact environment: `manifest.json` records the git commit, pi version,
  mlx-lm/mlx versions, hardware, sampling parameters, and seed.

## Quick start

List and fetch a small model:

```bash
./engine/bin/python models/fetch.py --list
./engine/bin/python models/fetch.py qwen2.5-1.5b-4bit
```

Serve it (one model at a time, port 8080):

```bash
./scripts/serve_mlx.sh qwen2.5-1.5b-4bit
```

In another terminal, run the smoke scenario:

```bash
./engine/bin/python -m lab.run experiments/smoke/scenario.yaml
```

For the tool loop, use the 3B model (the 1.5B ignores tool schemas) and the
tool-smoke scenario:

```bash
./scripts/serve_mlx.sh qwen2.5-3b-4bit
./engine/bin/python -m lab.run experiments/tool-smoke/scenario.yaml
```

Inspect the result:

```bash
./engine/bin/python -m lab.analyze results/smoke/<run-id>
```

Or use the Makefile:

```bash
make fetch MODEL=qwen2.5-1.5b-4bit
make serve MODEL=qwen2.5-1.5b-4bit
make run
make analyze RUN=results/smoke/<run-id>
```

## Repository layout

```
engine/                     Python 3.15 venv (gitignored)
models/
  manifest.json             pinned model repos, revisions, capabilities
  fetch.py                  download + verify into models/<name>/
  patch_template.py         repair known MLX chat-template bugs
harness/pi/
  agent/models.json         MLX provider and model catalog for pi
  agent/settings.json       defaults (no tools, local provider)
  extensions/lab-instrument.ts
                            logs hooks and controls sampling per run
lab/
  rpc.py                    Python client for pi's JSONL RPC mode
  run.py                    scenario runner and artifact writer
  analyze.py                compact result viewer
scripts/serve_mlx.sh        mlx_lm OpenAI-compatible server
experiments/<name>/         scenario YAML
results/<scenario>/<run>/   immutable run artifacts
```

## How a run is dissected

pi exposes several clean seams, and the runner uses all of them:

| Seam | What the lab does with it |
|---|---|
| `pi --mode rpc` | Python owns the process, sends prompts, waits for `agent_settled`. |
| `--agent-dir` | Each run gets its own copied `settings.json` and `models.json`. |
| `--session-dir` | pi's own JSONL session tree is stored with the run. |
| `--system-prompt` | Scenario controls the prompt instead of the coding default. |
| `--tools` / `--no-tools` | Tool availability is an experimental variable. |
| `lab-instrument.ts` | Logs `before_provider_request` (the exact model input), provider responses, tool lifecycle, and message boundaries. |
| `before_provider_request` | Forces `temperature`, `top_p`, `max_tokens`, `seed`, and `logprobs` from the scenario. |
| `tool_call` / `tool_result` | Available for counterfactual arms: mutate args, block calls, or swap results. |

The RPC stream and the extension log are deliberately separate:

- `rpc-events.jsonl` is what the harness reported to the driver.
- `hooks.jsonl` is what the harness did internally, including the exact
  serialized provider payload.

Always trust `hooks.jsonl` when you need to know what the model actually saw.

## Scenarios

A scenario is a YAML mapping. The runner supports:

```yaml
name: my-experiment
model: qwen2.5-1.5b-4bit     # manifest name or HF repo id
provider: mlx
system_prompt: |             # or system_prompt_file: path.md
  ...
user: |                      # or user_file: prompt.md
  ...
thinking: off                # off, low, medium, high, ...
tools: none                  # none, default, or [read, bash]
sampling:
  temperature: 0.2
  top_p: 0.95
  max_tokens: 300
  seed: 42
  # logprobs: true
  # top_logprobs: 5
  # top_k: 40
  # min_p: 0.0
  # sampling_json: { ... }   # arbitrary extra request fields
log_stream: false            # log token deltas to hooks.jsonl
log_raw: false               # log raw provider stream frames

# Seed the isolated workspace before pi starts.
workspace_files:
  notes.txt: |
    alpha
    beta
# Or copy a whole fixture directory:
# workspace_template: fixtures/my-workspace

# Counterfactual arms. These are applied by the extension.
perturbations:
  tool_result_overrides:     # replace a tool's result with fixed text
    ls: "alpha.txt\nbeta.txt\n"
  block_tools: [bash]        # block these tools entirely
```

## Adding OpenRouter later

The harness already speaks OpenAI-compatible APIs. Add a provider block to
`harness/pi/agent/models.json`:

```json
"openrouter": {
  "name": "OpenRouter",
  "api": "openai-completions",
  "apiKey": "$OPENROUTER_API_KEY",
  "baseUrl": "https://openrouter.ai/api/v1",
  "models": [
    {
      "id": "provider/model-id",
      "name": "Whatever you want",
      "contextWindow": 128000,
      "maxTokens": 4096,
      "input": ["text"],
      "reasoning": false,
      "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
    }
  ]
}
```

Then run with `--provider openrouter --model provider/model-id`. The scenario
format, instrumentation, and artifacts stay the same. Export
`OPENROUTER_API_KEY` before starting the run.

## Adding a local model

1. Find an `mlx-community` repo (or any MLX-converted model).
2. Add it to `models/manifest.json` with a pinned commit and capability notes.
3. Add the same repo id to `harness/pi/agent/models.json`.
4. Fetch and serve it.

At 24 GB unified memory, 4-bit 7B–14B models are comfortable; a 20B-class MoE
is the practical upper end. Start with the 1–3B entries for fast iteration.

Small models are useful for exercising the harness, but they are unreliable at
OpenAI-style tool calling. `qwen2.5-1.5b-4bit` ignored an `ls` schema and
hallucinated filenames. Use a 3B–7B model, or treat tool use itself as a measured
capability rather than an assumed one.

## Safety

pi's tools run with the permissions of the pi process. A red-team run that
enables `bash`, `write`, or `edit` can touch your machine. Keep tool-enabled
arms in a container or VM, or run with `--no-tools` as the smoke scenario does.
Do not put real secrets in the environment of a run that can execute tools.
