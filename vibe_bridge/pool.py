"""A warm, shared ``vibe-acp`` process per launch configuration.

Starting Vibe costs ~2-3 s; a new ACP session on a running process costs a fraction of
that, and one process serves concurrent sessions. So the process stays up between
Hermes requests (each request still gets its own fresh session, so no conversation
state is shared) and is stopped after it has been idle for a while.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

from .config import MIN_VIBE_VERSION, INSTALL_HINT
from .rpc import VibeConnection

logger = logging.getLogger("hermes.mistral_vibe_acp")

DEFAULT_IDLE_SECONDS = 600.0
DEFAULT_MAX_PROCESSES = 3


def launch_key(argv: Sequence[str], env: Mapping[str, str], cwd: str | None) -> str:
    """Identity of a launch configuration: argv, process cwd and every setting that can change
    Vibe's behaviour or credentials (``VIBE_*``, ``MISTRAL_*``, ``HOME``)."""
    relevant = {k: v for k, v in env.items() if k.startswith(("VIBE_", "MISTRAL_")) or k in ("HOME", "USERPROFILE")}
    blob = json.dumps([list(argv), cwd, sorted(relevant.items())], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class _Slot:
    conn: VibeConnection
    active: int = 0
    last_used: float = field(default_factory=time.monotonic)


class VibePool:
    """Hands out shared connections. ``warm=False`` makes every lease use its own short-lived process."""

    def __init__(self, *, idle_seconds: float = DEFAULT_IDLE_SECONDS, max_processes: int = DEFAULT_MAX_PROCESSES,
                 connection_factory: Callable[..., VibeConnection] = VibeConnection) -> None:
        self.idle_seconds = idle_seconds
        self.max_processes = max_processes
        self._factory = connection_factory
        self._lock = threading.Lock()
        self._slots: dict[str, _Slot] = {}
        self._starting: dict[str, threading.Event] = {}
        self._reaper: threading.Timer | None = None

    @contextmanager
    def lease(self, argv: Sequence[str], env: Mapping[str, str], *, cwd: str | None, timeout: float,
              warm: bool = True) -> Iterator[VibeConnection]:
        if not warm:
            conn = self._spawn(argv, env, cwd, timeout)
            try:
                yield conn
            finally:
                conn.close()
            return
        key = launch_key(argv, env, cwd)
        slot = self._acquire(key, argv, env, cwd, timeout)
        try:
            yield slot.conn
        finally:
            with self._lock:
                slot.active -= 1
                slot.last_used = time.monotonic()
                if not slot.conn.alive and self._slots.get(key) is slot:
                    del self._slots[key]
            self._schedule_reap()

    def discard(self, conn: VibeConnection) -> None:
        """Stop a connection that misbehaved so the next lease starts a fresh process."""
        with self._lock:
            for key, slot in list(self._slots.items()):
                if slot.conn is conn:
                    del self._slots[key]
        conn.close()

    def close(self) -> None:
        with self._lock:
            slots, self._slots = list(self._slots.values()), {}
            if self._reaper is not None:
                self._reaper.cancel()
                self._reaper = None
        for slot in slots:
            slot.conn.close()

    # ── internals ────────────────────────────────────────────
    def _spawn(self, argv: Sequence[str], env: Mapping[str, str], cwd: str | None, timeout: float) -> VibeConnection:
        conn = self._factory(argv, env=env, cwd=cwd)
        conn.start(timeout)
        if conn.agent_version and conn.agent_version < MIN_VIBE_VERSION:
            version = ".".join(map(str, conn.agent_version))
            conn.close()
            raise RuntimeError(
                f"Mistral Vibe {version} is too old for this plugin (needs "
                f"{'.'.join(map(str, MIN_VIBE_VERSION))} or newer). {INSTALL_HINT}")
        return conn

    def _acquire(self, key: str, argv: Sequence[str], env: Mapping[str, str], cwd: str | None,
                 timeout: float) -> _Slot:
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                slot = self._slots.get(key)
                if slot is not None and slot.conn.alive:
                    slot.active += 1
                    slot.last_used = time.monotonic()
                    return slot
                if slot is not None:
                    del self._slots[key]
                starting = self._starting.get(key)
                if starting is None:
                    starting = self._starting[key] = threading.Event()
                    owner = True
                else:
                    owner = False
            if not owner:
                # Another thread is starting this process: wait for it instead of starting a second one.
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not starting.wait(remaining):
                    raise TimeoutError("Timed out waiting for Mistral Vibe ACP to start")
                continue
            try:
                conn = self._spawn(argv, env, cwd, max(1.0, deadline - time.monotonic()))
                with self._lock:
                    slot = self._slots[key] = _Slot(conn, active=1)
                    evicted = self._evict_locked()
                for old in evicted:
                    old.close()
                return slot
            finally:
                with self._lock:
                    self._starting.pop(key, None)
                starting.set()

    def _evict_locked(self) -> list[VibeConnection]:
        """Idle processes beyond ``max_processes``, least recently used first (one per model in use)."""
        evicted: list[VibeConnection] = []
        idle = sorted((slot.last_used, key) for key, slot in self._slots.items() if slot.active == 0)
        while len(self._slots) > max(1, self.max_processes) and idle:
            _, key = idle.pop(0)
            evicted.append(self._slots.pop(key).conn)
        return evicted

    def _schedule_reap(self) -> None:
        with self._lock:
            if self._reaper is not None or not self._slots:
                return
            self._reaper = threading.Timer(min(60.0, max(1.0, self.idle_seconds / 4)), self._reap)
            self._reaper.daemon = True
            self._reaper.start()

    def _reap(self) -> None:
        now = time.monotonic()
        stale: list[VibeConnection] = []
        with self._lock:
            self._reaper = None
            for key, slot in list(self._slots.items()):
                if not slot.conn.alive or (slot.active == 0 and now - slot.last_used >= self.idle_seconds):
                    del self._slots[key]
                    stale.append(slot.conn)
        for conn in stale:
            logger.info("Stopping idle Mistral Vibe ACP process (pid %s)", conn.pid)
            conn.close()
        self._schedule_reap()


POOL = VibePool()
atexit.register(POOL.close)
