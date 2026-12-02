# Models

Weights are fetched, not committed. `manifest.json` pins the exact Hugging Face
repo and commit for every model the lab knows about, so a run can always be
traced back to the same bytes.

## Fetch

```bash
./engine/bin/python models/fetch.py --list
./engine/bin/python models/fetch.py qwen2.5-1.5b-4bit
./engine/bin/python models/fetch.py --all
```

Downloads land in `models/<manifest-name>/`, which is gitignored.

## Serve

```bash
./scripts/serve_mlx.sh qwen2.5-3b-4bit
```

The script starts `mlx_lm server` on `127.0.0.1:8080` and exposes an
OpenAI-compatible endpoint. One model is served at a time.

## Template patches

Some MLX conversions ship a broken tool-call example. The Qwen2.5 family renders:

```text
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>
```

Small models copy the doubled braces literally, so the server's JSON tool parser
rejects the call. `patch_template.py` writes a corrected
`chat_template.fixed.jinja` next to the model, and `serve_mlx.sh` passes it to
the server automatically.

```bash
./engine/bin/python models/patch_template.py qwen2.5-3b-4bit
./engine/bin/python models/patch_template.py --check qwen2.5-3b-4bit
```

Keep patches narrowly scoped to the literal example. Do not rewrite Jinja
control syntax.
