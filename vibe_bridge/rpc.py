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
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import suppress
from typing import Any

from .config import parse_version, redact_secrets
from .process_tree import kill_process_tree, own_process_group, unreaped

logger = logging.getLogger("hermes.mistral_vibe_acp")

PROTOCOL_VERSION = 1
CLIENT_INFO = {"name": "hermes-agent", "title": "Hermes Agent (Mistral Vibe ACP bridge)", "version": "0.1.1"}

#: ACP's "authentication required" error.
ACP_AUTH_REQUIRED = -32000
METHOD_NOT_FOUND = -32601

#: Maximum seconds a single stdin pipe write may block before the child is treated as wedged.
WRITE_TIMEOUT = 15.0
#: Maximum characters retained per stderr line.
_MAX_STDERR_LINE = 2000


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

    def wait(
        self,
        timeout: float | None,
        *,
        cancel: threading.Event | None = None,
        on_cancel: Callable[[], BaseException] | None = None,
    ) -> Any:
        if cancel is None:
            if not self._waiter.event.wait(timeout):
                raise TimeoutError(f"Timed out waiting for Mistral Vibe ACP {self.method}")
        else:
            deadline = None if timeout is None else time.monotonic() + timeout
            while not self._waiter.event.is_set():
                if cancel.is_set():
                    raise (on_cancel() if on_cancel else RuntimeError("Mistral Vibe request cancelled"))
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"Timed out waiting for Mistral Vibe ACP {self.method}")
                    slice_s = min(0.05, remaining)
                else:
                    slice_s = 0.05
                self._waiter.event.wait(slice_s)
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


class _StdinWatch:
    """One lightweight watchdog thread per connection to unblock a wedged stdin pipe write.

    If a child stops draining stdin and fills the OS pipe buffer, a blocking write inside
    ``_write_lock`` would deadlock every concurrent session on the connection. Recording each
    write's start time on one reusable thread avoids spawning a timer per JSON-RPC frame.
    """

    def __init__(self, timeout: float, on_stall: Callable[[], None]) -> None:
        self._timeout = timeout
        self._on_stall = on_stall
        self._began: float | None = None
        self._done = threading.Event()
        self._thread: threading.Thread | None = None
        self.stalled = threading.Event()

    def __enter__(self) -> _StdinWatch:
        self._began = time.monotonic()
        if self._thread is None and not self._done.is_set():
            self._thread = threading.Thread(target=self._run, name="vibe-acp-stdin-watch", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._began = None

    def _run(self) -> None:
        wait = self._timeout
        while not self._done.wait(wait):
            began = self._began
            wait = self._timeout if began is None else began + self._timeout - time.monotonic()
            if wait <= 0:
                self.stalled.set()
                try:
                    self._on_stall()
                except Exception:  # noqa: BLE001
                    pass
                return

    def stop(self) -> None:
        self._done.set()


# ── child lifetime ───────────────────────────────────────────
# A child must not outlive Hermes. When Hermes exits, even by SIGKILL, the kernel closes the
# child's stdin and ``vibe-acp`` exits on that EOF (it also takes its ``vibe-background`` helper
# with it). On Linux the child additionally gets PR_SET_PDEATHSIG, for a child too wedged to read
# its stdin. The signal is SIGKILL: a vibe-acp waiting on a hung model API call turns SIGTERM into
# a graceful shutdown that waits for that call forever (seen live), and with Hermes gone nobody
# needs its output; its vibe-background helper exits when vibe-acp does. That signal fires when the
# *thread* that started the child ends, not the process, so children are started from one long-lived
# thread, and through a tiny exec wrapper instead of a ``preexec_fn`` (which can deadlock in a
# threaded program like Hermes).
_PDEATHSIG_EXEC = (
    "import ctypes,os,sys\n"
    "ctypes.CDLL(None,use_errno=True).prctl(1,9,0,0,0)\n"  # PR_SET_PDEATHSIG, SIGKILL
    "if os.getppid()!=int(sys.argv[1]):os._exit(70)\n"  # the parent already died
    "os.execv(sys.argv[2],sys.argv[2:])\n"
)


def pdeathsig_argv(argv: Sequence[str]) -> list[str]:
    """``argv`` wrapped so the child is signalled when this process dies (Linux), else unchanged."""
    if not sys.platform.startswith("linux") or not sys.executable or not argv or not os.path.isabs(argv[0]):
        return list(argv)
    return [sys.executable, "-I", "-S", "-c", _PDEATHSIG_EXEC, str(os.getpid()), *argv]


class _Spawner:
    """Runs ``Popen`` on one thread that lives as long as the process (see above)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: queue.SimpleQueue[tuple[Callable[[], Any], Future[Any]]] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None

    def run(self, job: Callable[[], Any]) -> Any:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="vibe-acp-spawner", daemon=True)
                self._thread.start()
        if threading.current_thread() is self._thread:
            return job()
        future: Future[Any] = Future()
        self._jobs.put((job, future))
        return future.result()

    def _loop(self) -> None:
        while True:
            job, future = self._jobs.get()
            try:
                future.set_result(job())
            except BaseException as exc:  # noqa: BLE001 - handed to the caller
                future.set_exception(exc)


SPAWNER = _Spawner()


class VibeConnection:
    """A live ``vibe-acp`` process. Thread-safe; use :meth:`start` once before anything else."""

    def __init__(self, argv: Sequence[str], *, env: Mapping[str, str], cwd: str | None = None,
                 popen: Callable[..., subprocess.Popen[Any]] = subprocess.Popen,
                 write_timeout: float = WRITE_TIMEOUT) -> None:
        self.argv = list(argv)
        self._env = dict(env)
        self._cwd = cwd
        self._popen = popen
        self._proc: subprocess.Popen[Any] | None = None
        self._ids = itertools.count(1)
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._waiters: dict[int, _Waiter] = {}
        self._handlers: dict[str, UpdateHandler] = {}
        self._stderr: deque[str] = deque(maxlen=60)
        self._dead = threading.Event()
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None
        self._stdin_watch = _StdinWatch(write_timeout, self._on_write_stall)
        self.init_result: dict[str, Any] = {}
        self.agent_version: tuple[int, ...] = ()
        self.started_at = 0.0
        #: The model's context window as Vibe enforces it (``usage_update.size``, sent with every new
        #: session). A process runs one model, so it is per connection.
        self.context_size: int | None = None
        #: Sessions opened ahead of time, ``{cwd: (opened_at, session/new result)}`` (see turn.py).
        self._spares: dict[str, tuple[float, dict[str, Any]]] = {}
        self._refilling: set[str] = set()

    # ── lifecycle ────────────────────────────────────────────
    def start(self, timeout: float) -> dict[str, Any]:
        """Spawn the child and run ``initialize``; returns its result."""
        started = time.monotonic()
        kwargs: dict[str, Any] = dict(
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=self._env, cwd=self._cwd, bufsize=0,
            **own_process_group(),
        )
        argv = pdeathsig_argv(self.argv) if self._popen is subprocess.Popen else list(self.argv)
        self._proc = SPAWNER.run(lambda: self._popen(argv, **kwargs))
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
        tail = redact_secrets("\n".join(line for line in self._stderr if line.strip())[-2000:])
        status = f"exit code {code}" if code is not None else "pipes closed"
        return f"Mistral Vibe ACP process ended ({status})" + (f": {tail}" if tail else "")

    def _on_write_stall(self) -> None:
        proc = self._proc
        logger.warning("Mistral Vibe ACP stdin write stalled (pid %s); terminating process tree", self.pid)
        self._mark_dead()
        if proc is not None and isinstance(proc, subprocess.Popen):
            kill_process_tree(proc)

    def close(self) -> None:
        """Stop the child: EOF on stdin first (vibe-acp's clean exit), then SIGTERM, then kill the
        whole process tree (safe against PID reuse via ``unreaped``)."""
        proc = self._proc
        self._stdin_watch.stop()
        with self._state_lock:
            self._spares.clear()
        self._mark_dead()
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        exited = False
        try:
            proc.wait(timeout=1.0)
            exited = True
        except Exception:  # noqa: BLE001
            pass
        if not exited:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
                exited = True
            except Exception:  # noqa: BLE001
                pass
        if not exited or (os.name != "nt" and isinstance(proc, subprocess.Popen) and unreaped(proc)):
            if isinstance(proc, subprocess.Popen):
                kill_process_tree(proc)
            else:
                with suppress(Exception):
                    proc.kill()
            with suppress(Exception):
                proc.wait(timeout=2.0)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None and not pipe.closed:
                with suppress(OSError):
                    pipe.close()

    # ── spare sessions ───────────────────────────────────────
    def take_spare(self, cwd: str, max_age: float) -> dict[str, Any] | None:
        """A session opened ahead of time for ``cwd``, or None. Stale ones are closed."""
        with self._state_lock:
            entry = self._spares.pop(cwd, None)
        if entry is None:
            return None
        opened_at, session = entry
        if time.monotonic() - opened_at > max_age or not self.alive:
            self.send_and_forget("session/close", {"sessionId": session["sessionId"]})
            return None
        return session

    def start_refill(self, cwd: str) -> bool:
        """Claim the right to open the spare session for ``cwd``; False when one exists or is coming."""
        with self._state_lock:
            if cwd in self._spares or cwd in self._refilling or len(self._spares) + len(self._refilling) >= 4:
                return False
            self._refilling.add(cwd)
            return True

    def finish_refill(self, cwd: str, session: dict[str, Any] | None) -> None:
        with self._state_lock:
            self._refilling.discard(cwd)
            if session is not None and self.alive and cwd not in self._spares:
                self._spares[cwd] = (time.monotonic(), session)
                return
        if session is not None:
            self.send_and_forget("session/close", {"sessionId": session["sessionId"]})

    # ── requests ─────────────────────────────────────────────
    def send_request(self, method: str, params: Mapping[str, Any]) -> PendingRequest:
        request_id = next(self._ids)
        waiter = _Waiter()
        with self._state_lock:
            if self._dead.is_set():
                raise ConnectionLost(self.exit_report())
            self._waiters[request_id] = waiter
        try:
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": dict(params)})
        except BaseException:
            self._forget(request_id)
            raise
        return PendingRequest(self, method, request_id, waiter)

    def request(
        self,
        method: str,
        params: Mapping[str, Any],
        *,
        timeout: float | None,
        cancel: threading.Event | None = None,
        on_cancel: Callable[[], BaseException] | None = None,
    ) -> Any:
        pending = self.send_request(method, params)
        try:
            return pending.wait(timeout, cancel=cancel, on_cancel=on_cancel)
        finally:
            pending.forget()

    def send_and_forget(self, method: str, params: Mapping[str, Any]) -> None:
        """Send a request whose reply nobody waits for (the reply is dropped when it arrives)."""
        try:
            self.send_request(method, params).forget()
        except ConnectionLost:
            pass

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
        data = (json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        with self._write_lock:
            if self._dead.is_set():
                raise ConnectionLost(self.exit_report())
            try:
                with self._stdin_watch:
                    remaining = memoryview(data)
                    while remaining:
                        written = proc.stdin.write(remaining)
                        if not written:
                            raise BrokenPipeError("Vibe ACP stdin closed")
                        remaining = remaining[written:]
                    proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._mark_dead()
                raise ConnectionLost(self.exit_report()) from exc
            if self._stdin_watch.stalled.is_set():
                raise ConnectionLost("Mistral Vibe ACP stdin write stalled")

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
                    self._stderr.append(line[:_MAX_STDERR_LINE])  # stray stdout text: keep it for the exit report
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
                self._stderr.append(raw.decode("utf-8", errors="replace").rstrip()[:_MAX_STDERR_LINE])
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
                size = update.get("size")
                if update.get("sessionUpdate") == "usage_update" and type(size) is int and size > 0:
                    self.context_size = size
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
        self._stdin_watch.stop()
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
