"""A warm, shared ``vibe-acp`` process per launch configuration.

Starting Vibe costs ~2-3 s; a new ACP session on a running process costs a fraction of
that, and one process serves concurrent sessions. So the process stays up between
Hermes requests (each request still gets its own fresh session, so no conversation
state is shared) and is stopped after it has been idle for a while.

A warm process keeps what it read at start: Vibe's code, the sign-in, the config. Each lease
compares the install fingerprint (see ``config.install_fingerprint``) with the one the process
started from; a stale process is retired: new requests go to a fresh one, and the old one is
stopped once its running turns have finished.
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
from typing import Any

from .config import INSTALL_HINT, MIN_VIBE_VERSION, VibeVersionTooOld
from .rpc import VibeConnection

logger = logging.getLogger("hermes.mistral_vibe_acp")

DEFAULT_IDLE_SECONDS = 1800.0
#: One per model in use (a non-default thinking level is a process of its own). A process with its
#: helper takes about 270 MB.
DEFAULT_MAX_PROCESSES = 4


def launch_key(argv: Sequence[str], env: Mapping[str, str], cwd: str | None) -> str:
    """Hash the filtered child environment, including custom provider keys and proxy settings."""
    blob = json.dumps([list(argv), cwd, dict(env)], sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class _Slot:
    conn: VibeConnection
    active: int = 0
    last_used: float = field(default_factory=time.monotonic)
    fingerprint: Any = None
    retired: bool = False


class VibePool:
    """Hands out shared connections. ``warm=False`` makes every lease use its own short-lived process."""

    def __init__(self, *, idle_seconds: float = DEFAULT_IDLE_SECONDS, max_processes: int = DEFAULT_MAX_PROCESSES,
                 connection_factory: Callable[..., VibeConnection] = VibeConnection) -> None:
        self.idle_seconds = idle_seconds
        self.max_processes = max_processes
        self._factory = connection_factory
        self._lock = threading.Lock()
        self._slots: dict[str, _Slot] = {}
        self._generation = 0
        self._starting: dict[str, threading.Event] = {}
        self._retired: list[_Slot] = []  # stale processes still finishing a turn
        self._reaper: threading.Timer | None = None

    def configure(self, *, idle_seconds: float | None = None, max_processes: int | None = None) -> None:
        """Thread-safely update pool limits."""
        with self._lock:
            if idle_seconds is not None:
                self.idle_seconds = idle_seconds
            if max_processes is not None:
                self.max_processes = max(1, max_processes)

    @contextmanager
    def lease(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
        *,
        cwd: str | None,
        timeout: float,
        warm: bool = True,
        fingerprint: Any = None,
        cancel: threading.Event | None = None,
        on_cancel: Callable[[], BaseException] | None = None,
    ) -> Iterator[VibeConnection]:
        if cancel is not None and cancel.is_set():
            raise (on_cancel() if on_cancel else RuntimeError("Mistral Vibe turn cancelled"))
        if not warm:
            conn = self._spawn(argv, env, cwd, timeout)
            try:
                yield conn
            finally:
                conn.close()
            return
        key = launch_key(argv, env, cwd)
        slot = self._acquire(key, argv, env, cwd, timeout, fingerprint, cancel=cancel, on_cancel=on_cancel)
        try:
            yield slot.conn
        finally:
            with self._lock:
                slot.active -= 1
                slot.last_used = time.monotonic()
                if not slot.conn.alive and self._slots.get(key) is slot:
                    del self._slots[key]
                finished = slot.retired and slot.active == 0
                if finished and slot in self._retired:
                    self._retired.remove(slot)
                evicted = self._evict_locked()
            for old in evicted:
                old.close()
            if finished:
                self._stop(slot.conn, "replaced by a fresh one")
            self._schedule_reap()

    def is_warm(self, argv: Sequence[str], env: Mapping[str, str], *, cwd: str | None) -> bool:
        """Whether a live process already serves this launch configuration."""
        with self._lock:
            slot = self._slots.get(launch_key(argv, env, cwd))
            return slot is not None and slot.conn.alive

    def discard(self, conn: VibeConnection) -> None:
        """Retire a failed connection without interrupting unrelated active sessions."""
        with self._lock:
            for key, slot in list(self._slots.items()):
                if slot.conn is conn:
                    del self._slots[key]
                    if slot.active:
                        slot.retired = True
                        self._retired.append(slot)
                        return
            if any(slot.conn is conn for slot in self._retired):
                return
        conn.close()

    def close(self) -> None:
        with self._lock:
            self._generation += 1
            slots, self._slots = [*self._slots.values(), *self._retired], {}
            self._retired = []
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
            raise VibeVersionTooOld(
                f"Mistral Vibe {version} is too old for this plugin (needs "
                f"{'.'.join(map(str, MIN_VIBE_VERSION))} or newer). {INSTALL_HINT}"
            )
        return conn

    def _stop(self, conn: VibeConnection, why: str) -> None:
        logger.info("Stopping Mistral Vibe ACP process (pid %s): %s", conn.pid, why)
        conn.close()

    def _acquire(
        self,
        key: str,
        argv: Sequence[str],
        env: Mapping[str, str],
        cwd: str | None,
        timeout: float,
        fingerprint: Any = None,
        *,
        cancel: threading.Event | None = None,
        on_cancel: Callable[[], BaseException] | None = None,
    ) -> _Slot:
        deadline = time.monotonic() + timeout
        while True:
            if cancel is not None and cancel.is_set():
                raise (on_cancel() if on_cancel else RuntimeError("Mistral Vibe turn cancelled"))
            stale: VibeConnection | None = None
            with self._lock:
                slot = self._slots.get(key)
                if (slot is not None and slot.conn.alive and fingerprint is not None
                        and slot.fingerprint is not None and slot.fingerprint != fingerprint):
                    # Vibe was upgraded, signed in again or reconfigured since this process started.
                    del self._slots[key]
                    slot.retired = True
                    logger.info("Mistral Vibe changed on disk; replacing warm process (pid %s)", slot.conn.pid)
                    if slot.active == 0:
                        stale = slot.conn
                    else:
                        self._retired.append(slot)
                    slot = None
                elif slot is not None and slot.conn.alive:
                    slot.active += 1
                    slot.last_used = time.monotonic()
                    return slot
                elif slot is not None:
                    del self._slots[key]
                starting = self._starting.get(key)
                if starting is None:
                    starting = self._starting[key] = threading.Event()
                    generation = self._generation
                    owner = True
                else:
                    owner = False
            if stale is not None:
                self._stop(stale, "replaced by a fresh one")
            if not owner:
                # Another thread is starting this process: wait for it instead of starting a second one.
                while not starting.is_set():
                    if cancel is not None and cancel.is_set():
                        raise (on_cancel() if on_cancel else RuntimeError("Mistral Vibe turn cancelled"))
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Timed out waiting for Mistral Vibe ACP to start")
                    starting.wait(min(0.05, remaining) if cancel is not None else remaining)
                continue
            try:
                if cancel is not None and cancel.is_set():
                    raise (on_cancel() if on_cancel else RuntimeError("Mistral Vibe turn cancelled"))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Timed out starting Mistral Vibe ACP")
                conn = self._spawn(argv, env, cwd, remaining)
                with self._lock:
                    if generation == self._generation:
                        slot = self._slots[key] = _Slot(conn, active=1, fingerprint=fingerprint)
                        evicted = self._evict_locked()
                    else:
                        slot = None
                if slot is None:
                    conn.close()
                    raise RuntimeError("Vibe pool closed during startup")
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
            if self._reaper is not None or (not self._slots and not self._retired):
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
            for slot in list(self._retired):
                if slot.active == 0:
                    self._retired.remove(slot)
                    stale.append(slot.conn)
        for conn in stale:
            self._stop(conn, "idle")
        self._schedule_reap()


POOL = VibePool()
atexit.register(POOL.close)
