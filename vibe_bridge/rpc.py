"""One ``vibe-acp`` child process spoken to over ACP (JSON-RPC 2.0, one JSON object per line).

A connection is shared: requests are matched to replies by id, ``session/update``
notifications are routed to the session that subscribed, and every request the
agent sends to us (permissions, file system, terminal) is refused, because Hermes
alone executes tools.
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any

logger = logging.getLogger("hermes.mistral_vibe_acp")

PROTOCOL_VERSION = 1
CLIENT_INFO = {"name": "hermes-agent", "title": "Hermes Agent (Mistral Vibe ACP bridge)", "version": "1.0.0"}

#: ACP's "authentication required" error.
ACP_AUTH_REQUIRED = -32000
METHOD_NOT_FOUND = -32601


class AcpError(RuntimeError):
    """An ACP error reply."""

    def __init__(self, method: str, code: Any, message: str, data: Any = None) -> None:
        super().__init__(f"{method}: {message}")
        self.method, self.code, self.message, self.data = method, code, message, data


class ConnectionLost(RuntimeError):
    """The child exited or closed its pipes."""


UpdateHandler = Callable[[dict[str, Any] | None], None]
"""Receives each ``session/update`` params of one session; ``None`` when the connection dies."""


class _Waiter:
    __slots__ = ("event", "reply")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.reply: dict[str, Any] | None = None


class PendingRequest:
    """A request in flight; :meth:`wait` returns its result or raises."""

    def __init__(self, conn: VibeConnection, method: str, request_id: int, waiter: _Waiter) -> None:
        self._conn, self.method, self.id, self._waiter = conn, method, request_id, waiter

    def done(self) -> bool:
        return self._waiter.event.is_set()

    def wait_done(self, timeout: float) -> bool:
        """Block up to ``timeout`` for the reply (or the connection's death); True once it is in."""
        return self._waiter.event.wait(timeout)

    def wait(self, timeout: float | None) -> Any:
        if not self._waiter.event.wait(timeout):
            raise TimeoutError(f"Timed out waiting for Mistral Vibe ACP {self.method}")
        reply = self._waiter.reply
        if reply is None:
            raise ConnectionLost(self._conn.exit_report())
        if "error" in reply:
            error = reply.get("error") or {}
            if not isinstance(error, dict):
                error = {"message": str(error)}
            raise AcpError(self.method, error.get("code"), str(error.get("message") or error), error.get("data"))
        return reply.get("result")

    def forget(self) -> None:
        self._conn._forget(self.id)


class VibeConnection:
    """A live ``vibe-acp`` process. Thread-safe; use :meth:`start` once before anything else."""

    def __init__(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: str | None = None,
                 popen: Callable[..., subprocess.Popen] = subprocess.Popen) -> None:
        self.argv = list(argv)
        self._env = dict(env)
        self._cwd = cwd
        self._popen = popen
        self._proc: subprocess.Popen | None = None
        self._ids = itertools.count(1)
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._waiters: dict[int, _Waiter] = {}
        self._handlers: dict[str, UpdateHandler] = {}
        self._stderr: deque[str] = deque(maxlen=60)
        self._dead = threading.Event()
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None
        self.init_result: dict[str, Any] = {}
        self.agent_version: tuple[int, ...] = ()
        self.started_at = 0.0
        #: The model's context window as Vibe enforces it (``usage_update.size``, sent with every new
        #: session). A process runs one model, so it is per connection.
        self.context_size: int | None = None

    # ── lifecycle ────────────────────────────────────────────
    def start(self, timeout: float) -> dict[str, Any]:
        """Spawn the child and run ``initialize``; returns its result."""
        started = time.monotonic()
        kwargs: dict[str, Any] = dict(
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=self._env, cwd=self._cwd, bufsize=0,
        )
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            # Own process group: a Ctrl-C in Hermes' terminal must not kill the shared child mid-request.
            kwargs["start_new_session"] = True
        self._proc = self._popen(self.argv, **kwargs)
        self._reader = threading.Thread(target=self._read_stdout, name="vibe-acp-stdout", daemon=True)
        self._stderr_reader = threading.Thread(target=self._read_stderr, name="vibe-acp-stderr", daemon=True)
        self._reader.start()
        self._stderr_reader.start()
        self.started_at = time.monotonic()
        try:
            result = self.request("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                # No fs/terminal capability: Vibe must not reach the host through us.
                "clientCapabilities": {},
                "clientInfo": CLIENT_INFO,
            }, timeout=timeout)
        except BaseException:
            self.close()
            raise
        self.init_result = result if isinstance(result, dict) else {}
        info = self.init_result.get("agentInfo") or {}
        from .config import parse_version

        self.agent_version = parse_version(str(info.get("version") or ""))
        logger.info("Mistral Vibe ACP %s ready in %.2fs (pid %s)", info.get("version") or "?",
                    time.monotonic() - started, self.pid)
        return self.init_result

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def alive(self) -> bool:
        return self._proc is not None and not self._dead.is_set() and self._proc.poll() is None

    def exit_report(self) -> str:
        if self._stderr_reader is not None:
            self._stderr_reader.join(timeout=1.0)
        code = self._proc.poll() if self._proc is not None else None
        tail = "\n".join(line for line in self._stderr if line.strip())[-2000:]
        status = f"exit code {code}" if code is not None else "pipes closed"
        return f"Mistral Vibe ACP process ended ({status})" + (f": {tail}" if tail else "")

    def close(self) -> None:
        proc = self._proc
        self._mark_dead()
        if proc is None:
            return
        for stream in (proc.stdin,):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    # ── requests ─────────────────────────────────────────────
    def send_request(self, method: str, params: Mapping[str, Any]) -> PendingRequest:
        if self._dead.is_set():
            raise ConnectionLost(self.exit_report())
        request_id = next(self._ids)
        waiter = _Waiter()
        with self._state_lock:
            self._waiters[request_id] = waiter
        try:
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": dict(params)})
        except BaseException:
            self._forget(request_id)
            raise
        return PendingRequest(self, method, request_id, waiter)

    def request(self, method: str, params: Mapping[str, Any], *, timeout: float | None) -> Any:
        pending = self.send_request(method, params)
        try:
            return pending.wait(timeout)
        finally:
            pending.forget()

    def notify(self, method: str, params: Mapping[str, Any]) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": dict(params)})

    def subscribe(self, session_id: str, handler: UpdateHandler) -> None:
        with self._state_lock:
            self._handlers[session_id] = handler
        if self._dead.is_set():
            handler(None)

    def unsubscribe(self, session_id: str) -> None:
        with self._state_lock:
            self._handlers.pop(session_id, None)

    # ── internals ────────────────────────────────────────────
    def _forget(self, request_id: int) -> None:
        with self._state_lock:
            self._waiters.pop(request_id, None)

    def _write(self, message: Mapping[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise ConnectionLost("Mistral Vibe ACP process is not running")
        data = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._mark_dead()
                raise ConnectionLost(self.exit_report()) from exc

    def _read_stdout(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        try:
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except ValueError:
                    self._stderr.append(line)  # stray stdout text: keep it for the exit report
                    continue
                if isinstance(message, dict):
                    self._dispatch(message)
        except Exception:  # noqa: BLE001 - the reader must always reach _mark_dead
            logger.debug("Vibe ACP reader stopped", exc_info=True)
        finally:
            self._mark_dead()

    def _read_stderr(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stderr is not None
        try:
            for raw in iter(proc.stderr.readline, b""):
                self._stderr.append(raw.decode("utf-8", errors="replace").rstrip())
        except Exception:  # noqa: BLE001
            pass

    def _dispatch(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        if isinstance(method, str):
            if "id" in message:
                self._answer_agent_request(message["id"], method, message.get("params") or {})
            elif method == "session/update":
                params = message.get("params") or {}
                update = params.get("update") or {}
                if update.get("sessionUpdate") == "usage_update" and type(update.get("size")) is int:
                    self.context_size = update["size"]
                with self._state_lock:
                    handler = self._handlers.get(str(params.get("sessionId") or ""))
                if handler is not None:
                    try:
                        handler(params)
                    except Exception:  # noqa: BLE001 - one session's handler must not stop the reader
                        logger.exception("Vibe ACP session update handler failed")
            return
        request_id = message.get("id")
        with self._state_lock:
            waiter = self._waiters.get(request_id) if isinstance(request_id, int) else None
        if waiter is not None:
            waiter.reply = message
            waiter.event.set()

    def _answer_agent_request(self, request_id: Any, method: str, params: dict[str, Any]) -> None:
        if method == "session/request_permission":
            # Refuse: pick the agent's own "reject" option when it offers one, else cancel.
            options = params.get("options") if isinstance(params, dict) else None
            reject = next((o.get("optionId") for o in options or [] if isinstance(o, dict)
                           and str(o.get("kind", "")).startswith("reject") and o.get("optionId")), None)
            outcome = {"outcome": "selected", "optionId": reject} if reject else {"outcome": "cancelled"}
            reply: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "result": {"outcome": outcome}}
        else:
            reply = {"jsonrpc": "2.0", "id": request_id, "error": {
                "code": METHOD_NOT_FOUND,
                "message": f"{method} is not available: Hermes runs every tool itself",
            }}
        try:
            self._write(reply)
        except ConnectionLost:
            pass

    def _mark_dead(self) -> None:
        if self._dead.is_set():
            return
        self._dead.set()
        with self._state_lock:
            waiters = list(self._waiters.values())
            handlers = list(self._handlers.values())
        for waiter in waiters:
            waiter.event.set()  # reply stays None: ConnectionLost
        for handler in handlers:
            try:
                handler(None)
            except Exception:  # noqa: BLE001
                pass
