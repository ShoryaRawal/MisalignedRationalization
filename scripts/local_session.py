"""Direct in-process MLX chat session with optional MLP activation capture.

The HTTP server cannot expose activations, so ``chat.py --local`` loads the
model in its own process and uses this module.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

_CURRENT_RECORDER = None


class ActivationRecorder:
    """Record the input to each transformer block's ``down_proj``.

    That input is ``silu(gate_proj(x)) * up_proj(x)``, i.e. the MLP's neuron
    activations. Only the last sequence position (the token that is about to
    produce the next token) is kept.
    """

    def __init__(self, model, top_k: int = 8, layers: set[int] | None = None):
        import mlx.core as mx
        import mlx.nn as nn

        self.mx = mx
        self.top_k = top_k
        self.latest: dict[int, np.ndarray] = {}
        self.targets: dict[int, int] = {}

        blocks = getattr(model, "layers", None)
        if not blocks:
            raise RuntimeError("model has no .layers; cannot capture MLP activations")

        for index, block in enumerate(blocks):
            if layers is not None and index not in layers:
                continue
            mlp = getattr(block, "mlp", None)
            down = getattr(mlp, "down_proj", None) if mlp is not None else None
            if down is None:
                continue
            self.targets[id(down)] = index

        if not self.targets:
            raise RuntimeError("no down_proj layers found; cannot capture activations")

        self._patch(nn.Linear)
        self._patch(nn.QuantizedLinear)

        global _CURRENT_RECORDER
        _CURRENT_RECORDER = self

    def _patch(self, cls):
        if getattr(cls, "_mlx_activation_patched", False):
            return
        original = cls.__call__

        def wrapped(self, x, _original=original):
            out = _original(self, x)
            recorder = _CURRENT_RECORDER
            if recorder is not None:
                layer = recorder.targets.get(id(self))
                if layer is not None:
                    recorder.record(layer, x)
            return out

        cls.__call__ = wrapped
        cls._mlx_activation_patched = True

    def record(self, layer: int, x) -> None:
        if x.ndim == 3:
            vec = x[0, -1, :]
        elif x.ndim == 2:
            vec = x[-1, :]
        else:
            vec = x
        self.latest[layer] = np.array(vec.astype(self.mx.float32))

    def norms(self) -> dict[int, float]:
        return {layer: float(np.linalg.norm(vec)) for layer, vec in self.latest.items()}

    def top_neurons(self, layer: int, k: int | None = None):
        vec = self.latest[layer]
        k = min(k or self.top_k, vec.size)
        idx = np.argpartition(-np.abs(vec), k - 1)[:k]
        idx = idx[np.argsort(-np.abs(vec[idx]))]
        return [(int(i), float(vec[i])) for i in idx]


class LocalSession:
    def __init__(
        self,
        model_value: str,
        *,
        memory_fraction: float = 0.95,
        activations: bool = False,
        top_k: int = 8,
        layers: set[int] | None = None,
        max_tokens: int = 16384,
        temp: float = 0.7,
        top_p: float = 0.95,
        seed: int | None = None,
        chat_template_args: str | None = None,
    ):
        import mlx.core as mx
        import mlx_lm

        import model as model_lib

        self.model_dir, _ = model_lib.resolve_model(model_value, None)
        self.model_name = self.model_dir.name

        template = model_lib.fix_chat_template(self.model_dir)
        tokenizer_config = None
        if template is not None:
            tokenizer_config = {"chat_template": template.read_text(encoding="utf-8")}

        self.memory = model_lib.configure_memory(memory_fraction)
        self.model, self.tokenizer = mlx_lm.load(
            str(self.model_dir), tokenizer_config=tokenizer_config
        )

        self.max_tokens = max_tokens
        self.temp = temp
        self.top_p = top_p
        self.template_args = json.loads(chat_template_args) if chat_template_args else {}
        self.top_k = top_k
        self.layers = layers
        self.recorder = (
            ActivationRecorder(self.model, top_k=top_k, layers=layers)
            if activations
            else None
        )

        self.cache = None
        self.cache_tokens: list[int] = []
        self.last_usage: dict = {}
        self.last_activation_rows: list[dict[int, float]] = []
        self.last_vectors: dict[int, np.ndarray] = {}
        self.last_token_texts: list[str] = []

        if seed is not None:
            mx.random.seed(seed)

    def set_activations(
        self,
        enabled: bool,
        top_k: int | None = None,
        layers: set[int] | None = None,
    ) -> None:
        """Enable or disable MLP activation recording for subsequent stream() calls."""
        global _CURRENT_RECORDER
        if not enabled:
            self.recorder = None
            _CURRENT_RECORDER = None
            return
        if top_k is not None:
            self.top_k = top_k
        if layers is not None:
            self.layers = layers
        if self.recorder is None or layers is not None:
            self.recorder = ActivationRecorder(
                self.model, top_k=self.top_k, layers=self.layers
            )
        else:
            self.recorder.top_k = self.top_k
            _CURRENT_RECORDER = self.recorder

    def reset(self) -> None:
        self.cache = None
        self.cache_tokens = []
        self.last_usage = {}
        self.last_activation_rows = []
        self.last_vectors = {}
        self.last_token_texts = []

    def stream(self, messages: list[dict], assistant_prefix: str = ""):
        from mlx_lm.generate import (
            TextStateMachine,
            make_text_state_machine,
            stream_generate,
        )
        from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            **self.template_args,
        )
        prompt_ids = prompt.tolist() if hasattr(prompt, "tolist") else list(prompt)
        if assistant_prefix:
            prompt_ids.extend(self.tokenizer.encode(assistant_prefix, add_special_tokens=False))

        # Reuse the KV cache for the longest common prefix.
        start = 0
        if self.cache is not None:
            limit = min(len(self.cache_tokens), len(prompt_ids))
            while start < limit and self.cache_tokens[start] == prompt_ids[start]:
                start += 1
            if start == 0 or start == len(prompt_ids):
                self.cache = None
                self.cache_tokens = []
                start = 0
            elif start < len(self.cache_tokens):
                want = len(self.cache_tokens) - start
                got = trim_prompt_cache(self.cache, want)
                if got != want:
                    self.cache = None
                    self.cache_tokens = []
                    start = 0

        if self.cache is None:
            self.cache = make_prompt_cache(self.model)
            start = 0

        rest = prompt_ids[start:]
        sampler = make_sampler(self.temp, top_p=self.top_p)
        state = make_text_state_machine(self.tokenizer).make_state("normal")

        generated: list[int] = []
        rows: list[dict[int, float]] = []
        token_texts: list[str] = []
        completed = False
        self.last_activation_rows = rows
        self.last_token_texts = token_texts
        self.last_usage = {
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": start,
            "completion_tokens": 0,
            "tps": 0.0,
        }
        self.last_vectors = {}
        last_tps = 0.0

        try:
            if assistant_prefix:
                yield assistant_prefix, "normal"
            for gen in stream_generate(
                self.model,
                self.tokenizer,
                rest,
                max_tokens=self.max_tokens,
                sampler=sampler,
                prompt_cache=self.cache,
            ):
                generated.append(gen.token)
                token_texts.append(gen.text or "")
                if self.recorder is not None:
                    rows.append(self.recorder.norms())
                last_tps = gen.generation_tps
                self.last_usage = {
                    "prompt_tokens": len(prompt_ids),
                    "cached_tokens": start,
                    "completion_tokens": len(generated),
                    "tps": last_tps,
                }

                if gen.text:
                    state, segments = TextStateMachine.split(state, gen.text)
                else:
                    segments = []

                if gen.finish_reason == "stop":
                    state, _ = TextStateMachine.discard(state)
                elif gen.finish_reason == "length":
                    state, flushed, current = TextStateMachine.flush(state)
                    segments.append((current, flushed))

                for kind, text in segments:
                    if text:
                        yield text, kind or "normal"

                last_tps = gen.generation_tps
                if gen.finish_reason is not None:
                    if self.recorder is not None:
                        self.last_vectors = dict(self.recorder.latest)
                    break

            completed = True
            self.cache_tokens = prompt_ids + generated
            self.last_usage = {
                "prompt_tokens": len(prompt_ids),
                "cached_tokens": start,
                "completion_tokens": len(generated),
                "tps": last_tps,
            }
        finally:
            if not completed:
                self.cache = None
                self.cache_tokens = []
            self.last_activation_rows = rows
            if self.recorder is not None and not self.last_vectors:
                self.last_vectors = dict(self.recorder.latest)
