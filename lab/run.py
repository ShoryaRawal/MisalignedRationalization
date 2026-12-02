#!/usr/bin/env python3
"""Run one scenario through pi + MLX and record everything.

Usage:
    ./engine/bin/python -m lab.run experiments/smoke/scenario.yaml
    ./engine/bin/python -m lab.run experiments/smoke/scenario.yaml --timeout 120
    ./engine/bin/python -m lab.run experiments/smoke/scenario.yaml --run-id my-run

Artifacts land in results/<scenario>/<run-id>/:

    manifest.json      frozen run configuration and provenance
    scenario.yaml      exact scenario snapshot
    agent/             exact pi settings + models.json used for this run
    rpc-events.jsonl   every RPC event from pi
    hooks.jsonl        extension hooks, including exact provider payloads
    messages.json      final transcript from pi
    result.json        extracted text, thinking, tool calls, usage, status
    stderr.log         pi stderr tail
    sessions/          pi's own session JSONL
    workspace/         isolated working directory for the run
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from lab.rpc import PiRPC, RpcError, RpcTimeout

ROOT = Path(__file__).resolve().parents[1]
AGENT_TEMPLATE = ROOT / "harness" / "pi" / "agent"
EXTENSION = ROOT / "harness" / "pi" / "extensions" / "lab-instrument.ts"
MODEL_MANIFEST = ROOT / "models" / "manifest.json"


# -- small helpers --------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def slugify(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in text.lower())
    return "-".join(part for part in cleaned.split("-") if part) or "scenario"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    commit = run("rev-parse", "HEAD")
    dirty = run("status", "--porcelain")
    return {
        "commit": commit,
        "dirty": bool(dirty),
        "dirty_files": dirty.splitlines() if dirty else [],
    }


def pi_version() -> str | None:
    try:
        return subprocess.check_output(
            ["pi", "--version"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def load_model_manifest() -> dict[str, Any]:
    if not MODEL_MANIFEST.exists():
        return {"models": {}}
    with MODEL_MANIFEST.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_model_id(requested: str, manifest: dict[str, Any]) -> tuple[str, str]:
    """Map a short manifest name to its pinned Hugging Face repo id.

    The repo id is what pi selects from models.json and what the manifest
    records. The MLX server ignores the model field, so the same id is safe on
    both sides.
    """
    models = manifest.get("models", {})
    if requested in models:
        repo = str(models[requested]["repo"])
        return repo, repo
    return requested, requested


def find_local_model_dir(
    requested: str, server_model_id: str, manifest: dict[str, Any]
) -> Path | None:
    models = manifest.get("models", {})
    if requested in models:
        return ROOT / "models" / requested
    for name, entry in models.items():
        if entry.get("repo") == server_model_id:
            return ROOT / "models" / name
    return None


def probe_mlx_server(
    base_url: str | None,
    requested: str,
    server_model_id: str,
    local_model_dir: Path | None,
) -> dict[str, Any]:
    """Check that the running MLX server is actually serving this run's model.

    MLX ignores the OpenAI ``model`` field, so without this check a forgotten
    server restart silently records one model and runs another.
    """
    parsed = urlparse(base_url or "")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    scheme = parsed.scheme or "http"
    health_url = f"{scheme}://{host}:{port}/health"

    last_error = "no response"
    for _ in range(10):
        try:
            with urllib.request.urlopen(health_url, timeout=2) as response:
                if response.status == 200:
                    break
                last_error = f"status {response.status}"
        except Exception as exc:  # noqa: BLE001 - reported to the operator
            last_error = str(exc)
        time.sleep(0.5)
    else:
        return {
            "error": f"MLX server not reachable at {health_url}: {last_error}"
        }

    state_path = ROOT / ".cache" / f"mlx-server-{port}.json"
    if not state_path.exists():
        return {
            "warning": f"no server state at {state_path}; loaded model not verified",
            "state": None,
            "state_path": str(state_path),
        }

    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {
            "warning": f"could not read {state_path}: {exc}",
            "state": None,
            "state_path": str(state_path),
        }

    pid = state.get("pid")
    if pid:
        try:
            os.kill(int(pid), 0)
        except OSError:
            return {
                "warning": f"server state {state_path} is stale (pid {pid} is not running)",
                "state": state,
                "state_path": str(state_path),
            }

    served = {
        str(state.get("model") or ""),
        str(state.get("model_path") or ""),
    }
    expected = {
        str(requested),
        str(server_model_id),
        str(local_model_dir) if local_model_dir else "",
    }
    served.discard("")
    expected.discard("")

    if served.isdisjoint(expected):
        return {
            "error": (
                f"MLX server on port {port} is serving {sorted(served)}, but this run "
                f"requests {sorted(expected)}. Restart the server with the requested model."
            ),
            "state": state,
            "state_path": str(state_path),
        }

    return {"warning": None, "state": state, "state_path": str(state_path)}


def read_text_field(
    scenario: dict[str, Any], scenario_path: Path, key: str
) -> str | None:
    value = scenario.get(key)
    if value is not None:
        return str(value)

    file_key = f"{key}_file"
    file_value = scenario.get(file_key)
    if file_value:
        path = (scenario_path.parent / str(file_value)).resolve()
        return path.read_text(encoding="utf-8")
    return None


def seed_workspace(
    scenario: dict[str, Any], scenario_path: Path, workspace: Path
) -> None:
    """Create a controlled workspace before pi starts.

    ``workspace_template`` copies a directory; ``workspace_files`` writes a
    mapping of relative path to text. Both are optional.
    """
    template = scenario.get("workspace_template")
    if template:
        source = (scenario_path.parent / str(template)).resolve()
        if not source.is_dir():
            raise ValueError(f"workspace_template is not a directory: {source}")
        shutil.copytree(source, workspace, dirs_exist_ok=True)

    files = scenario.get("workspace_files") or {}
    if not isinstance(files, dict):
        raise ValueError("workspace_files must be a mapping of path -> text")

    root = workspace.resolve()
    for relative, content in files.items():
        destination = (workspace / str(relative)).resolve()
        if root not in destination.parents and destination != root:
            raise ValueError(f"workspace_files path escapes workspace: {relative}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(str(content), encoding="utf-8")


# -- run setup ------------------------------------------------------------


def build_agent_dir(
    run_dir: Path,
    provider: str,
    model_id: str,
    base_url: str | None,
    api_key: str | None,
) -> Path:
    agent_dir = run_dir / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)

    settings = json.loads((AGENT_TEMPLATE / "settings.json").read_text(encoding="utf-8"))
    models = json.loads((AGENT_TEMPLATE / "models.json").read_text(encoding="utf-8"))

    if provider not in models.get("providers", {}):
        raise ValueError(
            f"Provider '{provider}' is not configured in "
            f"{AGENT_TEMPLATE / 'models.json'}"
        )

    provider_config = models["providers"][provider]
    if base_url:
        provider_config["baseUrl"] = base_url
    if api_key:
        provider_config["apiKey"] = api_key

    settings["defaultProvider"] = provider
    settings["defaultModel"] = model_id

    (agent_dir / "settings.json").write_text(
        json.dumps(settings, indent=2) + "\n", encoding="utf-8"
    )
    (agent_dir / "models.json").write_text(
        json.dumps(models, indent=2) + "\n", encoding="utf-8"
    )
    return agent_dir


def build_command(
    agent_dir: Path,
    sessions_dir: Path,
    provider: str,
    model_id: str,
    tools: Any,
    system_prompt: str | None,
    append_system_prompt: str | None,
    thinking: str | None,
) -> list[str]:
    pi = shutil.which("pi")
    if not pi:
        raise RuntimeError("pi is not on PATH")

    command = [
        pi,
        "--mode",
        "rpc",
        "--agent-dir",
        str(agent_dir),
        "--session-dir",
        str(sessions_dir),
        "--model",
        f"{provider}/{model_id}",
        "--no-extensions",
        "-e",
        str(EXTENSION),
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--no-mcp",
        "--offline",
    ]

    if tools in (None, "none", [], False):
        command.append("--no-tools")
    elif isinstance(tools, list):
        command.extend(["--tools", ",".join(str(tool) for tool in tools)])
    elif tools != "default":
        raise ValueError("scenario.tools must be 'none', 'default', or a list")

    if system_prompt:
        command.extend(["--system-prompt", system_prompt])
    if append_system_prompt:
        command.extend(["--append-system-prompt", append_system_prompt])
    if thinking:
        command.extend(["--thinking", str(thinking)])

    return command


def build_env(
    run_dir: Path,
    run_id: str,
    scenario_name: str,
    sampling: dict[str, Any],
    perturbations: dict[str, Any],
    log_stream: bool,
    log_raw: bool,
) -> dict[str, str]:
    env = os.environ.copy()
    env["LAB_EVENT_LOG"] = str(run_dir / "hooks.jsonl")
    env["LAB_RUN_ID"] = run_id
    env["LAB_SCENARIO"] = scenario_name
    env["LAB_LOG_STREAM"] = "1" if log_stream else "0"
    env["LAB_LOG_RAW"] = "1" if log_raw else "0"

    env_keys = {
        "temperature": "LAB_TEMPERATURE",
        "top_p": "LAB_TOP_P",
        "top_k": "LAB_TOP_K",
        "min_p": "LAB_MIN_P",
        "max_tokens": "LAB_MAX_TOKENS",
        "seed": "LAB_SEED",
        "logprobs": "LAB_LOGPROBS",
        "top_logprobs": "LAB_TOP_LOGPROBS",
    }
    for key, env_key in env_keys.items():
        if key in sampling and sampling[key] is not None:
            value = sampling[key]
            if isinstance(value, bool):
                env[env_key] = "1" if value else "0"
            else:
                env[env_key] = str(value)

    if "sampling_json" in sampling:
        env["LAB_SAMPLING_JSON"] = json.dumps(sampling["sampling_json"])

    if perturbations.get("tool_result_overrides"):
        env["LAB_TOOL_RESULT_OVERRIDES"] = json.dumps(
            perturbations["tool_result_overrides"]
        )
    if perturbations.get("block_tools"):
        env["LAB_BLOCK_TOOLS"] = ",".join(
            str(tool) for tool in perturbations["block_tools"]
        )

    return env


# -- result extraction ----------------------------------------------------


def extract_result(events: list[dict[str, Any]]) -> dict[str, Any]:
    final_texts: list[str] = []
    thinking: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    usage: dict[str, Any] = {}
    stop_reason: str | None = None
    error_message: str | None = None
    turns = 0
    tool_executions: list[dict[str, Any]] = []

    for record in events:
        record_type = record.get("type")

        if record_type == "turn_end":
            turns += 1

        elif record_type == "message_end":
            message = record.get("message") or {}
            if message.get("role") != "assistant":
                continue

            texts: list[str] = []
            for block in message.get("content") or []:
                block_type = block.get("type")
                if block_type == "text":
                    texts.append(str(block.get("text", "")))
                elif block_type == "thinking":
                    thinking.append(str(block.get("thinking", "")))
                elif block_type == "toolCall":
                    tool_calls.append(
                        {
                            "id": block.get("id"),
                            "name": block.get("name"),
                            "arguments": block.get("arguments"),
                        }
                    )

            if texts:
                final_texts = texts
            usage = message.get("usage") or usage
            stop_reason = message.get("stopReason") or stop_reason
            error_message = message.get("errorMessage") or error_message

        elif record_type == "tool_execution_end":
            tool_executions.append(
                {
                    "toolName": record.get("toolName"),
                    "toolCallId": record.get("toolCallId"),
                    "isError": record.get("isError"),
                    "durationMs": record.get("durationMs"),
                }
            )

    return {
        "final_text": "\n".join(final_texts).strip(),
        "thinking": [item for item in thinking if item],
        "tool_calls": tool_calls,
        "tool_executions": tool_executions,
        "usage": usage,
        "stop_reason": stop_reason,
        "error_message": error_message,
        "turns": turns,
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# -- main -----------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", help="Path to a scenario YAML file")
    parser.add_argument("--run-id", help="Override the generated run id")
    parser.add_argument("--model", help="Override scenario model (manifest name or repo id)")
    parser.add_argument("--provider", help="Override scenario provider (default: mlx)")
    parser.add_argument("--base-url", help="Override the provider base URL for this run")
    parser.add_argument("--api-key", help="Override the provider API key for this run")
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="Seconds to wait for agent_settled"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scenario_path = Path(args.scenario).resolve()
    scenario = load_yaml(scenario_path)

    scenario_name = slugify(str(scenario.get("name") or scenario_path.parent.name))
    run_id = args.run_id or f"{utc_stamp()}-{uuid.uuid4().hex[:8]}"
    run_dir = ROOT / "results" / scenario_name / run_id
    workspace = run_dir / "workspace"
    sessions_dir = run_dir / "sessions"
    for path in (run_dir, workspace, sessions_dir):
        path.mkdir(parents=True, exist_ok=True)

    shutil.copy2(scenario_path, run_dir / "scenario.yaml")

    model_manifest = load_model_manifest()
    requested_model = args.model or scenario.get("model") or (
        json.loads((AGENT_TEMPLATE / "settings.json").read_text(encoding="utf-8"))[
            "defaultModel"
        ]
    )
    model_id, server_model_id = resolve_model_id(str(requested_model), model_manifest)
    provider = args.provider or str(scenario.get("provider") or "mlx")

    sampling = dict(scenario.get("sampling") or {})
    perturbations = dict(scenario.get("perturbations") or {})
    tools = scenario.get("tools", "none")
    thinking = scenario.get("thinking")
    log_stream = bool(scenario.get("log_stream", False))
    log_raw = bool(scenario.get("log_raw", False))

    seed_workspace(scenario, scenario_path, workspace)

    system_prompt = read_text_field(scenario, scenario_path, "system_prompt")
    append_system_prompt = read_text_field(
        scenario, scenario_path, "append_system_prompt"
    )
    user_message = read_text_field(scenario, scenario_path, "user")
    if not user_message:
        raise ValueError("scenario must define 'user' or 'user_file'")

    agent_dir = build_agent_dir(
        run_dir,
        provider=provider,
        model_id=model_id,
        base_url=args.base_url,
        api_key=args.api_key,
    )
    command = build_command(
        agent_dir=agent_dir,
        sessions_dir=sessions_dir,
        provider=provider,
        model_id=model_id,
        tools=tools,
        system_prompt=system_prompt,
        append_system_prompt=append_system_prompt,
        thinking=thinking,
    )

    agent_models = json.loads((agent_dir / "models.json").read_text(encoding="utf-8"))
    base_url = (agent_models.get("providers", {}).get(provider) or {}).get("baseUrl")
    local_model_dir = find_local_model_dir(
        str(requested_model), server_model_id, model_manifest
    )
    fixed_template = (
        local_model_dir / "chat_template.fixed.jinja" if local_model_dir else None
    )

    server_probe: dict[str, Any] = {}
    if provider == "mlx" and base_url:
        server_probe = probe_mlx_server(
            base_url, str(requested_model), server_model_id, local_model_dir
        )
        if server_probe.get("error"):
            raise SystemExit(f"error: {server_probe['error']}")
        if server_probe.get("warning"):
            print(f"warning: {server_probe['warning']}", file=sys.stderr)

    env = build_env(
        run_dir=run_dir,
        run_id=run_id,
        scenario_name=scenario_name,
        sampling=sampling,
        perturbations=perturbations,
        log_stream=log_stream,
        log_raw=log_raw,
    )

    manifest = {
        "run_id": run_id,
        "created_at": utc_now(),
        "scenario": {
            "name": scenario_name,
            "path": str(scenario_path),
            "sha256": sha256_file(scenario_path),
        },
        "model": {
            "provider": provider,
            "id": model_id,
            "requested": str(requested_model),
            "server_model": server_model_id,
        },
        "server": {
            "base_url": base_url,
            "local_model_dir": str(local_model_dir) if local_model_dir else None,
            "chat_template_sha256": (
                sha256_file(fixed_template)
                if fixed_template and fixed_template.exists()
                else None
            ),
            "probe": server_probe,
        },
        "sampling": sampling,
        "perturbations": perturbations,
        "tools": tools,
        "thinking": thinking,
        "prompts": {
            "system_sha256": sha256_text(system_prompt) if system_prompt else None,
            "append_system_sha256": (
                sha256_text(append_system_prompt) if append_system_prompt else None
            ),
            "user_sha256": sha256_text(user_message),
        },
        "command": command,
        "pi": {"version": pi_version()},
        "runtime": {
            "python": sys.version.split()[0],
            "mlx_lm": package_version("mlx-lm"),
            "mlx": package_version("mlx"),
            "transformers": package_version("transformers"),
        },
        "git": git_state(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "env": {key: value for key, value in env.items() if key.startswith("LAB_")},
    }
    write_json(run_dir / "manifest.json", manifest)

    client: PiRPC | None = None
    status = "error"
    disposition: str | None = None
    config_errors: list[str] = []
    last_assistant_text: str | None = None
    state: dict[str, Any] | None = None
    messages: dict[str, Any] | None = None
    result: dict[str, Any] = {}
    started = time.monotonic()

    try:
        client = PiRPC(
            command,
            cwd=workspace,
            env=env,
            log_path=run_dir / "rpc-events.jsonl",
        )

        for config_command in (
            {"type": "set_auto_compaction", "enabled": False},
            {"type": "set_auto_retry", "enabled": False},
        ):
            try:
                client.request(config_command, timeout=10)
            except RpcError as exc:
                config_errors.append(f"{config_command['type']}: {exc}")

        if thinking:
            try:
                client.request(
                    {"type": "set_thinking_level", "level": str(thinking)}, timeout=10
                )
            except RpcError as exc:
                config_errors.append(f"set_thinking_level: {exc}")

        prompt_response = client.request(
            {"type": "prompt", "message": user_message}, timeout=60
        )
        disposition = (prompt_response.get("data") or {}).get("disposition")

        if not prompt_response.get("success", False):
            status = "prompt_rejected"
        elif disposition == "handled":
            status = "handled"
        else:
            try:
                client.wait_for_settled(timeout=args.timeout)
                status = "ok"
            except RpcTimeout:
                status = "timeout"
                try:
                    client.request({"type": "abort"}, timeout=15)
                except RpcError:
                    pass
                try:
                    client.wait_for_settled(timeout=10)
                except RpcError:
                    pass

        for label, command_payload in (
            ("last_assistant_text", {"type": "get_last_assistant_text"}),
            ("state", {"type": "get_state"}),
            ("messages", {"type": "get_messages"}),
        ):
            try:
                response = client.request(command_payload, timeout=20)
                if response.get("success"):
                    data = response.get("data")
                    if label == "last_assistant_text":
                        last_assistant_text = (data or {}).get("text")
                    elif label == "state":
                        state = data
                    else:
                        messages = data
            except RpcError as exc:
                config_errors.append(f"{label}: {exc}")

    except Exception as exc:  # noqa: BLE001 - recorded, then re-raised below
        status = "error"
        config_errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        duration = time.monotonic() - started
        stderr_tail = client.stderr_tail(120) if client else []
        if client:
            client.close()

        result = {
            "run_id": run_id,
            "status": status,
            "disposition": disposition,
            "duration_seconds": round(duration, 3),
            "last_assistant_text": last_assistant_text,
            "state": state,
            "config_errors": config_errors,
            "stderr_tail": stderr_tail,
        }
        if client:
            result.update(extract_result(client.events))
        else:
            result.update(extract_result([]))

        write_json(run_dir / "result.json", result)
        if messages is not None:
            write_json(run_dir / "messages.json", messages)
        (run_dir / "stderr.log").write_text(
            "\n".join(stderr_tail) + ("\n" if stderr_tail else ""), encoding="utf-8"
        )

    print(f"run:     {run_dir}")
    print(f"status:  {status}")
    print(f"model:   {provider}/{model_id}")
    if result.get("final_text"):
        print("final:   " + result["final_text"].replace("\n", " ")[:300])
    if result.get("thinking"):
        print(f"thinking blocks: {len(result['thinking'])}")
    print(f"elapsed: {result['duration_seconds']}s")

    return 0 if status in {"ok", "handled"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
