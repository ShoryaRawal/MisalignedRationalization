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
  --show-reasoning \
  --stats
```

`--show-reasoning` displays thinking text in dim gray for models that emit it.
`--stats` prints token usage and generation speed after each reply. Use
`--no-color` when piping output to a file.

To use a different server port:

```bash
./engine/bin/python scripts/model.py mlx-community/Qwen2.5-3B-Instruct-4bit --port 8081
./engine/bin/python scripts/chat.py --port 8081
```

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
scripts/model.py       download + serve one model
scripts/chat.py        terminal chat client
models/                downloaded weights (gitignored)
.cache/                Hugging Face cache + server state (gitignored)
```
