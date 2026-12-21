"""Process-wide turn admission gate: at most ``max_concurrent`` model turns run at once.

A turn holds a slot from just before its ACP session starts until the turn finishes (or fails).
Zero-inference control probes (``discover_models``, ``auth_status``, ``context_length``, ``prewarm``)
do not consume a slot, so ``/model`` and status checks remain responsive even under a subagent fan-out.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import types
from collections.abc import Callable

logger = logging.getLogger("hermes.mistral_vibe_acp")

# Hermes may import a plugin once per profile home; sharing the pool via sys.modules keeps one
# process-wide cap across every profile of a multiplexed gateway.
_KEY = "_mistral_vibe_acp_slots_v1"
_pool = types.ModuleType(_KEY)
_pool.cond = threading.Condition()
_pool.held = 0
_pool.waiting = []
_pool.warned_at = None
_pool = sys.modules.setdefault(_KEY, _pool)

DEFAULT_MAX_CONCURRENT = 4
WAIT_NOTICE_S = 2.0
_WARN_EVERY_S = 60.0
_POLL_S = 0.05
_BEAT_S = 1.0


class _Waiter:
    """Identity-compared queue entry so two callers with the same limit hold distinct positions."""

    __slots__ = ("limit",)

    def __init__(self, limit: int) -> None:
        self.limit = limit


class Slot:
    """One held turn slot. :meth:`release` is idempotent."""

    def __init__(self, *, tracked: bool = True) -> None:
        self._held = tracked

    def release(self) -> None:
        if not self._held:
            return
        with _pool.cond:
            if self._held:
                self._held = False
                _pool.held -= 1
                _pool.cond.notify_all()


def _take(me: _Waiter) -> Slot | None:
    """Under ``_pool.cond``: FIFO, letting the next waiter pass only when an earlier waiter's lower cap is full."""
    if next((w for w in _pool.waiting if w.limit > _pool.held), None) is not me:
        return None
    _pool.waiting.remove(me)
    _pool.held += 1
    return Slot(tracked=True)


def _notice(running: int, limit: int, waited: float) -> None:
    now = time.monotonic()
    loud = _pool.warned_at is None or now - _pool.warned_at >= _WARN_EVERY_S
    if loud:
        _pool.warned_at = now
    (logger.warning if loud else logger.info)(
        "Mistral Vibe call waiting %.0fs for a free turn slot: %d running in this Hermes process, "
        "max_concurrent=%d. Raise HERMES_VIBE_MAX_CONCURRENT (or the max_concurrent plugin setting) to run more at once.",
        waited, running, limit,
    )


def acquire(
    limit: int,
    *,
    cancel: threading.Event,
    deadline: float,
    on_beat: Callable[[], None] | None = None,
    cancel_error: Callable[[int, int], BaseException] | None = None,
) -> Slot:
    """Acquire a turn slot up to ``deadline``; ``limit <= 0`` disables concurrency gating.

    If ``cancel`` fires or ``deadline`` expires while waiting, the caller never starts on a slot freed
    after it gave up (the slot is handed immediately to the next waiter). While waiting, ``on_beat``
    is called about once per second so streaming consumers keep receiving liveness signals.
    """
    if limit <= 0:
        if cancel.is_set():
            raise (cancel_error(0, 0) if cancel_error else RuntimeError("Mistral Vibe turn cancelled"))
        if time.monotonic() >= deadline:
            raise TimeoutError("Mistral Vibe request timed out")
        return Slot(tracked=False)

    me = _Waiter(limit)
    started = time.monotonic()
    next_beat = started + _BEAT_S
    noticed = False
    with _pool.cond:
        _pool.waiting.append(me)
    try:
        while True:
            with _pool.cond:
                slot = _take(me)
                if slot is None:
                    _pool.cond.wait(_POLL_S)
                    slot = _take(me)
                running = _pool.held
            now = time.monotonic()
            waited = now - started
            if slot is not None and (cancel.is_set() or now >= deadline):
                # Freed only after this call gave up or was interrupted: hand it on, never start late.
                slot.release()
                slot = None
            if slot is not None:
                if noticed:
                    logger.info("Mistral Vibe call started after waiting %.1fs for a free turn slot", waited)
                return slot
            if cancel.is_set():
                if cancel_error is not None:
                    raise cancel_error(running, limit)
                raise RuntimeError("Mistral Vibe turn cancelled")
            if now >= deadline:
                raise TimeoutError(
                    f"Mistral Vibe request timed out after {waited:.0f}s waiting for a free turn slot "
                    f"({running} running, max_concurrent={limit})"
                )
            if not noticed and waited >= WAIT_NOTICE_S:
                noticed = True
                _notice(running, limit, waited)
            if on_beat is not None and now >= next_beat:
                next_beat = now + _BEAT_S
                on_beat()
    finally:
        with _pool.cond:
            if me in _pool.waiting:
                _pool.waiting.remove(me)
            _pool.cond.notify_all()
