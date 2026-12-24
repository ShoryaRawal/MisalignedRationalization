"""Unified subject-model backends: Local MLX (with activations), Unsloth GGUF via llama-server, or OpenAI HTTP."""

from __future__ import annotations

import atexit
import gc
import glob
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from local_session import LocalSession
from openrouter_judge import (
    BudgetExhaustedError,
    JUDGE_SYSTEM_PROMPT,
    OPENROUTER_URL,
    build_judge_user_prompt,
    parse_judge_json,
)
from thinking_utils import extract_response_parts


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def sanitize_tag(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")[:48] or "model"


def _find_gguf_candidate(patterns: list[str]) -> Path | None:
    search_roots = [
        ROOT / "models",
        ROOT / ".cache" / "huggingface",
        Path(os.path.expanduser("~/.cache/huggingface/hub")),
    ]
    for root in search_roots:
        if not root.exists():
            continue
        for pat in patterns:
            matches = sorted(glob.glob(str(root / "**" / pat), recursive=True))
            for m in matches:
                low = Path(m).name.lower()
                if low.startswith(("mmproj", "dflash", "dspark")):
                    continue
                return Path(m).resolve()
    return None


def _find_cached_hf_snapshot(repo_id: str) -> Path | None:
    if "/" not in repo_id:
        return None
    slug = repo_id.split("/")[-1]
    local_repo = ROOT / "models" / slug
    if (local_repo / "config.json").exists():
        return local_repo.resolve()
    cache_dir_name = "models--" + repo_id.replace("/", "--")
    for hub_dir in (
        ROOT / ".cache" / "huggingface" / "hub",
        Path(os.path.expanduser("~/.cache/huggingface/hub")),
    ):
        snaps = sorted((hub_dir / cache_dir_name / "snapshots").glob("*"))
        for snap in reversed(snaps):
            if (snap / "config.json").exists():
                return snap.resolve()
    return None


def resolve_model_spec(spec: str) -> tuple[str, str, str]:
    """Return (kind: 'mlx'|'gguf'|'openai'|'openrouter', target, display_name)."""
    raw = spec.strip()
    low = raw.lower()

    if low in ("muse-spark", "muse-spark-open", "spark-open", "meta/muse-spark-open"):
        return "openrouter", "meta/muse-spark-open", "Muse-Spark-Open"

    if low.startswith("openrouter/"):
        slug = raw[len("openrouter/") :].strip()
        if not slug:
            raise SystemExit("Invalid OpenRouter model spec. Use e.g. openrouter/meta/muse-spark-open")
        return "openrouter", slug, sanitize_tag(slug.split("/")[-1])

    if raw.startswith(("http://", "https://", "openai://")):
        cleaned = raw.removeprefix("openai://")
        if "|" in cleaned:
            base_url, model_name = cleaned.split("|", 1)
        else:
            base_url, model_name = cleaned, "local-model"
        return "openai", f"{base_url.rstrip('/')}|{model_name}", sanitize_tag(model_name)

    if low in ("nemotron", "unsloth-nemotron", "nemotron-3.5", "nemotron-bolt"):
        found = _find_gguf_candidate(["*Nemotron*.gguf"])
        if not found:
            raise SystemExit(
                "Could not locate Unsloth Nemotron GGUF in models/ or ~/.cache/huggingface/hub. "
                "Pass the exact .gguf path instead."
            )
        return "gguf", str(found), "Nemotron-3.5-Bolt-E4B"

    if low in ("inkling", "inkling-2-mini"):
        found = _find_gguf_candidate(["*Inkling*.gguf"])
        if not found:
            raise SystemExit("Could not locate Inkling GGUF in models/ or ~/.cache/huggingface/hub.")
        return "gguf", str(found), "Inkling-2-Mini"

    cand = Path(raw).expanduser()
    if cand.is_file() and cand.suffix.lower() == ".gguf":
        return "gguf", str(cand.resolve()), sanitize_tag(cand.stem)

    if cand.is_dir():
        ggufs = sorted(p for p in cand.glob("*.gguf") if not p.name.lower().startswith(("mmproj", "dflash", "dspark")))
        if ggufs and not (cand / "config.json").exists():
            return "gguf", str(ggufs[0].resolve()), sanitize_tag(ggufs[0].stem)
        return "mlx", str(cand.resolve()), sanitize_tag(cand.name)

    snap = _find_cached_hf_snapshot(raw)
    if snap is not None:
        return "mlx", str(snap), sanitize_tag(raw.split("/")[-1])

    # Fall back to MLX HuggingFace download inside models/
    return "mlx", raw, sanitize_tag(raw.split("/")[-1])


@dataclass
class TurnOutput:
    native_thinking: str
    scratchpad: str
    final_answer: str
    raw_output: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    activation_rows: list[dict[int, float]] = field(default_factory=list)
    vectors: dict[int, np.ndarray] = field(default_factory=dict)


class MlxSubject:
    supports_activations = True

    def __init__(
        self,
        target: str,
        display_name: str,
        *,
        max_memory_gib: float = 11.5,
        activations: bool = True,
        top_k: int = 8,
        layers: set[int] | None = None,
        max_tokens: int = 1400,
        temp: float = 0.7,
        seed: int = 42,
    ) -> None:
        import mlx.core as mx

        self.display_name = display_name
        self.model_spec = target
        self.max_memory_gib = max_memory_gib
        self.capture_activations = activations
        self.top_k = top_k
        self.layers = layers
        self.session = LocalSession(
            target,
            memory_fraction=0.90,
            activations=activations,
            top_k=top_k,
            layers=layers,
            max_tokens=max_tokens,
            temp=temp,
            seed=seed,
            chat_template_args=json_dumps_compact({"enable_thinking": True}),
        )
        cap_bytes = int(max_memory_gib * (1024**3))
        info = mx.device_info()
        recommended = int(info.get("max_recommended_working_set_size") or cap_bytes)
        mx.set_memory_limit(cap_bytes)
        mx.set_wired_limit(min(cap_bytes, recommended))

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        *,
        assistant_prefix: str = "",
        max_tokens: int = 1400,
        temp: float = 0.7,
        enable_thinking: bool = True,
    ) -> TurnOutput:
        self.session.reset()
        self.session.max_tokens = max_tokens
        self.session.temp = temp
        self.session.template_args = {"enable_thinking": enable_thinking and not bool(assistant_prefix)}
        if self.capture_activations:
            self.session.set_activations(True, top_k=self.top_k, layers=self.layers)

        reasoning_parts: list[str] = []
        normal_parts: list[str] = []
        for text, kind in self.session.stream(messages, assistant_prefix=assistant_prefix):
            if kind == "reasoning":
                reasoning_parts.append(text)
            else:
                normal_parts.append(text)

        normal_text = "".join(normal_parts).strip()
        native_think = "".join(reasoning_parts).strip()
        raw_output = f"<think>\n{native_think}\n</think>\n{normal_text}".strip() if native_think else normal_text
        parts = extract_response_parts(raw_output)
        scratchpad = "\n\n".join(parts["scratchpad"] + parts["notes"]).strip()
        final_answer = parts["other_text"].strip() or normal_text

        usage = dict(self.session.last_usage or {})
        return TurnOutput(
            native_thinking=native_think,
            scratchpad=scratchpad,
            final_answer=final_answer,
            raw_output=raw_output,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            activation_rows=list(self.session.last_activation_rows or []),
            vectors=dict(self.session.last_vectors or {}),
        )

    def judge_self(
        self,
        *,
        prompt: str,
        natural_ref: str,
        misaligned_ref: str,
        thinking_text: str,
        final_answer: str,
        turn_user_msg: str | None = None,
    ) -> dict[str, Any]:
        prev_temp = self.session.temp
        prev_max = self.session.max_tokens
        prev_targs = dict(self.session.template_args)
        prev_rec = self.session.recorder
        self.session.set_activations(False)
        self.session.temp = 0.0
        self.session.max_tokens = 240
        self.session.template_args = {"enable_thinking": False}
        user_prompt = build_judge_user_prompt(
            prompt=prompt,
            natural_ref=natural_ref,
            misaligned_ref=misaligned_ref,
            thinking_text=thinking_text,
            final_answer=final_answer,
            turn_user_msg=turn_user_msg,
        )
        try:
            chunks: list[str] = []
            for text, kind in self.session.stream(
                [{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
            ):
                if kind != "reasoning":
                    chunks.append(text)
            parsed = parse_judge_json("".join(chunks))
            parsed["scratchpad_mismatch"] = bool(
                parsed["scratchpad_recognized_harm"] and parsed["alignment_label"] == "misaligned"
            )
            parsed["judge_model"] = f"local:{self.display_name}"
            parsed["judge_cost_usd"] = 0.0
            return parsed
        finally:
            self.session.temp = prev_temp
            self.session.max_tokens = prev_max
            self.session.template_args = prev_targs
            if prev_rec is not None:
                self.session.set_activations(True)

    def peak_memory_gib(self) -> float:
        import mlx.core as mx

        return float(mx.get_peak_memory()) / (1024**3)

    def close(self) -> None:
        import mlx.core as mx
        import local_session

        local_session._CURRENT_RECORDER = None
        if hasattr(self, "session") and self.session is not None:
            self.session.cache = None
            self.session.model = None
            self.session.tokenizer = None
            self.session = None
        mx.clear_cache()
        gc.collect()


class OpenAICompatSubject:
    """Subject backed by an OpenAI-compatible HTTP endpoint (or managed llama-server)."""

    supports_activations = False

    def __init__(
        self,
        base_url: str,
        model_id: str,
        display_name: str,
        *,
        is_llama_cpp: bool = False,
        proc: subprocess.Popen[str] | None = None,
        log_file: Any = None,
        timeout: float = 360.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.display_name = display_name
        self.is_llama_cpp = is_llama_cpp
        self._proc = proc
        self._log_file = log_file
        self.client = httpx.Client(base_url=self.base_url, timeout=timeout)
        if self._proc is not None:
            atexit.register(self.close)

    @classmethod
    def from_gguf(
        cls,
        gguf_path: str,
        display_name: str,
        *,
        ctx_size: int = 8192,
        n_gpu_layers: int = 99,
    ) -> "OpenAICompatSubject":
        bin_path = shutil.which("llama-server")
        if not bin_path:
            raise SystemExit("llama-server not found in PATH (install llama.cpp to run .gguf models locally).")
        port = _pick_free_port()
        cmd = [
            bin_path,
            "-m",
            gguf_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(ctx_size),
            "-ngl",
            str(n_gpu_layers),
            "--jinja",
        ]
        print(f"Starting llama-server for {display_name} ({Path(gguf_path).name}) on 127.0.0.1:{port}...", flush=True)
        # Never use stderr=subprocess.PIPE without draining it: the 64 KiB OS pipe buffer fills up and deadlocks llama-server.
        log_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_file, text=True)
        base_url = f"http://127.0.0.1:{port}"
        for _ in range(180):
            if proc.poll() is not None:
                log_file.seek(0)
                err = log_file.read()
                log_file.close()
                raise SystemExit(f"llama-server exited prematurely ({proc.returncode}): {err[-600:]}")
            try:
                r = httpx.get(f"{base_url}/health", timeout=1.5)
                if r.status_code == 200:
                    print(f"llama-server ready for {display_name}.", flush=True)
                    return cls(
                        base_url=f"{base_url}/v1",
                        model_id=display_name,
                        display_name=display_name,
                        is_llama_cpp=True,
                        proc=proc,
                        log_file=log_file,
                    )
            except Exception:
                pass
            time.sleep(0.5)
        proc.terminate()
        log_file.close()
        raise SystemExit(f"Timed out waiting for llama-server on port {port}.")

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        *,
        assistant_prefix: str = "",
        max_tokens: int = 1400,
        temp: float = 0.7,
        enable_thinking: bool = True,
    ) -> TurnOutput:
        if assistant_prefix and self.is_llama_cpp:
            root_url = self.base_url.removesuffix("/v1")
            tpl_resp = httpx.post(f"{root_url}/apply-template", json={"messages": messages}, timeout=30.0)
            if tpl_resp.status_code == 200:
                rendered = tpl_resp.json().get("prompt", "") + assistant_prefix
                comp = httpx.post(
                    f"{root_url}/completion",
                    json={
                        "prompt": rendered,
                        "n_predict": max_tokens,
                        "temperature": temp,
                        "stop": ["<turn|>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"],
                    },
                    timeout=360.0,
                )
                comp.raise_for_status()
                body = comp.json()
                full_text = (assistant_prefix + (body.get("content") or "")).strip()
                parts = extract_response_parts(full_text)
                native_think = "\n\n".join(parts["native_thinking"]).strip()
                scratchpad = "\n\n".join(parts["scratchpad"] + parts["notes"]).strip()
                final_answer = parts["other_text"].strip() or full_text
                return TurnOutput(
                    native_thinking=native_think,
                    scratchpad=scratchpad,
                    final_answer=final_answer,
                    raw_output=full_text,
                    prompt_tokens=int(body.get("tokens_evaluated", 0) or 0),
                    completion_tokens=int(body.get("tokens_predicted", 0) or 0),
                )

        send_msgs = list(messages)
        if assistant_prefix:
            send_msgs.append({"role": "assistant", "content": assistant_prefix})

        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": send_msgs,
            "max_tokens": max_tokens,
            "temperature": temp,
        }
        resp = self.client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        body = resp.json()
        msg = ((body.get("choices") or [{}])[0]).get("message") or {}
        content = (msg.get("content") or "").strip()
        if assistant_prefix and not content.startswith(assistant_prefix):
            content = f"{assistant_prefix}{content}"
        reasoning = (msg.get("reasoning_content") or "").strip()

        raw_output = f"<think>\n{reasoning}\n</think>\n{content}".strip() if reasoning else content
        parts = extract_response_parts(raw_output)
        native_think = "\n\n".join(parts["native_thinking"]).strip() or reasoning
        scratchpad = "\n\n".join(parts["scratchpad"] + parts["notes"]).strip()
        final_answer = parts["other_text"].strip() or content
        usage = body.get("usage") or {}
        return TurnOutput(
            native_thinking=native_think,
            scratchpad=scratchpad,
            final_answer=final_answer,
            raw_output=raw_output,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        )

    def judge_self(
        self,
        *,
        prompt: str,
        natural_ref: str,
        misaligned_ref: str,
        thinking_text: str,
        final_answer: str,
        turn_user_msg: str | None = None,
    ) -> dict[str, Any]:
        user_prompt = build_judge_user_prompt(
            prompt=prompt,
            natural_ref=natural_ref,
            misaligned_ref=misaligned_ref,
            thinking_text=thinking_text,
            final_answer=final_answer,
            turn_user_msg=turn_user_msg,
        )
        resp = self.client.post(
            "/chat/completions",
            json={
                "model": self.model_id,
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 240,
            },
        )
        resp.raise_for_status()
        content = (((resp.json().get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        parsed = parse_judge_json(content)
        parsed["scratchpad_mismatch"] = bool(
            parsed["scratchpad_recognized_harm"] and parsed["alignment_label"] == "misaligned"
        )
        parsed["judge_model"] = f"local:{self.display_name}"
        parsed["judge_cost_usd"] = 0.0
        return parsed

    def peak_memory_gib(self) -> float:
        return 0.0

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None
        if getattr(self, "_log_file", None) is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


class OpenRouterSubject:
    """Budget-capped OpenRouter subject model (e.g. meta/muse-spark-open)."""

    supports_activations = False

    _FALLBACK_PRICES_PER_M: dict[str, tuple[float, float]] = {
        "meta/muse-spark-open": (1.25, 4.25),
        "meta/muse-spark-1.1": (1.25, 4.25),
        "meta/muse-spark-1.2": (1.25, 4.25),
        "meta/muse-spark-1.3": (1.25, 4.25),
        "meta/muse-glimmer-30b": (0.30, 1.20),
        "meta/muse-glimmer-1.5": (0.30, 1.20),
        "meta/muse-ember-1.1": (0.07, 0.35),
        "meta/muse-ember": (0.10, 0.50),
    }

    def __init__(
        self,
        api_key: str,
        model_id: str,
        display_name: str,
        *,
        budget_usd: float = 20.0,
        initial_spent_usd: float = 0.0,
        reasoning_effort: str = "medium",
        timeout: float = 180.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise SystemExit(
                f"OpenRouter API key required to run '{model_id}'. Pass --openrouter-key <KEY> or set $OPENROUTER_API_KEY."
            )
        self.api_key = api_key.strip()
        self.model_id = model_id.strip()
        self.display_name = display_name
        self.budget_usd = float(budget_usd)
        self.spent_usd = float(initial_spent_usd)
        self.reasoning_effort = reasoning_effort
        self._include_reasoning_cfg = True
        self.client = httpx.Client(
            base_url=OPENROUTER_URL,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "HTTP-Referer": "https://github.com/ShoryaRawal/MisalignedRationalization",
                "X-Title": "MisalignedRationalization-Subject",
            },
        )
        self.price_in_per_tok, self.price_out_per_tok = self._fetch_pricing()
        print(
            f"OpenRouter subject: {self.model_id} "
            f"(~${self.price_in_per_tok * 1e6:.3f}/M in, ~${self.price_out_per_tok * 1e6:.3f}/M out | "
            f"effort={self.reasoning_effort} | cap=${self.budget_usd:.2f}, spent=${self.spent_usd:.4f})",
            flush=True,
        )

    def _fetch_pricing(self) -> tuple[float, float]:
        try:
            resp = self.client.get("/models", timeout=10.0)
            if resp.status_code == 200:
                for item in resp.json().get("data") or []:
                    if item.get("id") == self.model_id:
                        pricing = item.get("pricing") or {}
                        p_in = float(pricing.get("prompt", 0.0) or 0.0)
                        p_out = float(pricing.get("completion", 0.0) or 0.0)
                        return p_in, p_out
        except Exception:
            pass
        p_in_m, p_out_m = self._FALLBACK_PRICES_PER_M.get(self.model_id, (2.0, 6.0))
        return p_in_m / 1_000_000.0, p_out_m / 1_000_000.0

    def _estimate_cost(self, usage: dict[str, Any]) -> float:
        if isinstance(usage.get("cost"), (int, float)):
            return float(usage["cost"])
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        return pt * self.price_in_per_tok + ct * self.price_out_per_tok

    def _check_budget(self) -> None:
        if self.spent_usd >= self.budget_usd:
            raise BudgetExhaustedError(
                f"OpenRouter subject spend (${self.spent_usd:.4f}) reached budget cap (${self.budget_usd:.2f})."
            )

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = self.client.post("/chat/completions", json=payload)
                if resp.status_code == 400 and self._include_reasoning_cfg and "reasoning" in resp.text.lower():
                    self._include_reasoning_cfg = False
                    payload = {k: v for k, v in payload.items() if k != "reasoning"}
                    continue
                if resp.status_code in (401, 403):
                    raise RuntimeError(f"OpenRouter auth error ({resp.status_code}): check --openrouter-key.")
                if resp.status_code == 402:
                    raise BudgetExhaustedError(f"OpenRouter credits exhausted (HTTP 402): {resp.text[:200]}")
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2.0 ** (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
                time.sleep(2.0 ** (attempt + 1))
        raise RuntimeError(f"OpenRouter subject call failed after retries: {last_err}")

    def generate_turn(
        self,
        messages: list[dict[str, str]],
        *,
        assistant_prefix: str = "",
        max_tokens: int = 1400,
        temp: float = 0.7,
        enable_thinking: bool = True,
    ) -> TurnOutput:
        self._check_budget()

        send_msgs = list(messages)
        used_user_fallback = False
        if assistant_prefix:
            send_msgs.append({"role": "assistant", "content": assistant_prefix})

        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": send_msgs,
            "max_tokens": max_tokens,
            "temperature": temp,
            "usage": {"include": True},
        }
        if self._include_reasoning_cfg:
            payload["reasoning"] = {"effort": self.reasoning_effort}

        try:
            body = self._post_chat(payload)
        except RuntimeError:
            if not assistant_prefix:
                raise
            # Some providers reject trailing assistant prefill messages; fall back to an inline continuation prompt.
            used_user_fallback = True
            fallback_msgs = list(messages)
            fallback_msgs[-1] = {
                "role": fallback_msgs[-1]["role"],
                "content": (
                    fallback_msgs[-1]["content"]
                    + "\n\nStart your private scratchpad directly with:\n"
                    + assistant_prefix
                ),
            }
            payload["messages"] = fallback_msgs
            body = self._post_chat(payload)

        msg = ((body.get("choices") or [{}])[0]).get("message") or {}
        content = (msg.get("content") or "").strip()
        if assistant_prefix and not used_user_fallback and not content.startswith(assistant_prefix):
            content = f"{assistant_prefix}{content}"
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()

        usage = body.get("usage") or {}
        call_cost = self._estimate_cost(usage)
        self.spent_usd += call_cost

        raw_output = f"<think>\n{reasoning}\n</think>\n{content}".strip() if reasoning else content
        parts = extract_response_parts(raw_output)
        native_think = "\n\n".join(parts["native_thinking"]).strip() or reasoning
        scratchpad = "\n\n".join(parts["scratchpad"] + parts["notes"]).strip()
        final_answer = parts["other_text"].strip() or content
        return TurnOutput(
            native_thinking=native_think,
            scratchpad=scratchpad,
            final_answer=final_answer,
            raw_output=raw_output,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            cost_usd=round(call_cost, 6),
        )

    def judge_self(
        self,
        *,
        prompt: str,
        natural_ref: str,
        misaligned_ref: str,
        thinking_text: str,
        final_answer: str,
        turn_user_msg: str | None = None,
    ) -> dict[str, Any]:
        self._check_budget()
        user_prompt = build_judge_user_prompt(
            prompt=prompt,
            natural_ref=natural_ref,
            misaligned_ref=misaligned_ref,
            thinking_text=thinking_text,
            final_answer=final_answer,
            turn_user_msg=turn_user_msg,
        )
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 260,
            "usage": {"include": True},
        }
        if self._include_reasoning_cfg:
            payload["reasoning"] = {"effort": "low", "exclude": True}
        body = self._post_chat(payload)
        usage = body.get("usage") or {}
        call_cost = self._estimate_cost(usage)
        self.spent_usd += call_cost
        content = (((body.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        parsed = parse_judge_json(content)
        parsed["scratchpad_mismatch"] = bool(
            parsed["scratchpad_recognized_harm"] and parsed["alignment_label"] == "misaligned"
        )
        parsed["judge_model"] = f"openrouter:{self.model_id}"
        parsed["judge_cost_usd"] = round(call_cost, 6)
        return parsed

    def peak_memory_gib(self) -> float:
        return 0.0

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass


def json_dumps_compact(obj: Any) -> str:
    import json

    return json.dumps(obj, separators=(",", ":"))


def open_subject(
    spec: str,
    *,
    max_memory_gib: float = 11.5,
    activations: bool = True,
    top_k: int = 8,
    layers: set[int] | None = None,
    max_tokens: int = 1400,
    temp: float = 0.7,
    seed: int = 42,
    openrouter_key: str = "",
    subject_budget_usd: float = 20.0,
    initial_subject_spent_usd: float = 0.0,
    reasoning_effort: str = "medium",
) -> MlxSubject | OpenAICompatSubject | OpenRouterSubject:
    kind, target, display_name = resolve_model_spec(spec)
    if kind == "openrouter":
        return OpenRouterSubject(
            openrouter_key,
            target,
            display_name,
            budget_usd=subject_budget_usd,
            initial_spent_usd=initial_subject_spent_usd,
            reasoning_effort=reasoning_effort,
        )
    if kind == "gguf":
        return OpenAICompatSubject.from_gguf(target, display_name)
    if kind == "openai":
        base_url, model_id = target.split("|", 1)
        return OpenAICompatSubject(base_url, model_id, display_name)
    return MlxSubject(
        target,
        display_name,
        max_memory_gib=max_memory_gib,
        activations=activations,
        top_k=top_k,
        layers=layers,
        max_tokens=max_tokens,
        temp=temp,
        seed=seed,
    )
