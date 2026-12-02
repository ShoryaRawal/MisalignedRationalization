"""Minimal Python client for pi's JSONL RPC mode.

Pi's protocol is strict JSONL: one object per line, LF only. We read stdout in
binary so Unicode line/paragraph separators inside JSON strings cannot split a
record. Events are recorded as they arrive; responses are correlated by id.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


class RpcError(RuntimeError):
    """Base class for RPC failures."""


class RpcTimeout(RpcError):
    """Raised when a command or run exceeds its deadline."""


class PiRPC:
    """Own a long-lived ``pi --mode rpc`` subprocess."""

    def __init__(
        self,
        command: list[str],
        cwd: str | Path,
        env: dict[str, str] | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        self.command = list(command)
        self.cwd = str(cwd)
        self._log_path = Path(log_path) if log_path else None
        self._log = None
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self._log_path.open("a", encoding="utf-8")

        self.proc = subprocess.Popen(
            self.command,
            cwd=self.cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )

        self._queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stderr: list[str] = []
        self._responses: dict[str, dict[str, Any]] = {}
        self._id = 0
        self._closed = False

        self.events: list[dict[str, Any]] = []
        self.settled: dict[str, Any] | None = None

        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    # -- process plumbing -------------------------------------------------

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip("\r\n")
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                record = {
                    "type": "parse_error",
                    "error": str(exc),
                    "raw": line,
                }
            self._queue.put(record)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for raw in self.proc.stderr:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                continue
            self._stderr.append(line)
            if len(self._stderr) > 400:
                del self._stderr[:100]

    def _send(self, command: dict[str, Any]) -> None:
        if self._closed:
            raise RpcError("RPC client is closed")
        assert self.proc.stdin is not None
        payload = json.dumps(command, ensure_ascii=False) + "\n"
        try:
            self.proc.stdin.write(payload.encode("utf-8"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RpcError(f"failed to write to pi: {exc}") from exc

    def _record(self, record: dict[str, Any]) -> None:
        record_type = record.get("type")

        if record_type == "response":
            request_id = record.get("id")
            if request_id:
                self._responses[str(request_id)] = record
        elif record_type == "agent_settled":
            self.settled = record
        elif record_type == "extension_ui_request":
            method = record.get("method")
            if method in {"select", "confirm", "input", "editor"}:
                # No human is attached in batch mode. Cancel dialogs rather than
                # letting a run hang forever.
                self._send(
                    {
                        "type": "extension_ui_response",
                        "id": record.get("id"),
                        "cancelled": True,
                    }
                )

        self.events.append(record)
        if self._log:
            self._log.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._log.flush()

    def _next(self, timeout: float) -> dict[str, Any]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty as exc:
            if self.proc.poll() is not None:
                tail = "\n".join(self._stderr[-20:])
                raise RpcError(f"pi exited with {self.proc.returncode}\n{tail}") from exc
            raise RpcTimeout(f"no RPC record within {timeout:.1f}s") from exc

    # -- public API -------------------------------------------------------

    def request(self, command: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
        """Send a command and wait for its matching response."""
        self._id += 1
        request_id = str(command.setdefault("id", f"req-{self._id}"))
        self._send(command)

        deadline = time.monotonic() + timeout
        while True:
            response = self._responses.pop(request_id, None)
            if response is not None:
                return response

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RpcTimeout(
                    f"timeout waiting for {command.get('type')} ({request_id})"
                )
            self._record(self._next(remaining))

    def send(self, command: dict[str, Any]) -> str:
        """Send a command without waiting for its response."""
        self._id += 1
        request_id = str(command.setdefault("id", f"req-{self._id}"))
        self._send(command)
        return request_id

    def wait_for_settled(self, timeout: float = 300.0) -> dict[str, Any]:
        """Read events until ``agent_settled`` (or raise on timeout)."""
        if self.settled is not None:
            return self.settled

        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RpcTimeout(f"agent did not settle within {timeout:.1f}s")
            self._record(self._next(remaining))
            if self.settled is not None:
                return self.settled

    def stderr_tail(self, lines: int = 80) -> list[str]:
        return self._stderr[-lines:]

    def close(self, timeout: float = 10.0) -> None:
        if self._closed:
            return
        self._closed = True

        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass

        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

        if self._log:
            self._log.close()

    def __enter__(self) -> "PiRPC":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
