"""One model turn: a fresh ACP session on a (warm) Vibe connection, one prompt, its reply.

Every Hermes request opens its own session, so no conversation state lives in Vibe
between requests; the session is closed afterwards.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .config import LOGIN_HINT, redact_secrets
from .rpc import ACP_AUTH_REQUIRED, AcpError, ConnectionLost, VibeConnection

logger = logging.getLogger("hermes.mistral_vibe_acp")

#: Calls to Vibe's own (disabled) tools tolerated in one turn before it is stopped.
MAX_NATIVE_TOOL_ATTEMPTS = 3
#: Once a translated native call is seen, how long to wait for Vibe to finish its batch of calls.
NATIVE_BATCH_GRACE = 2.0
#: Budget for the session bookkeeping requests (new / close).
CONTROL_TIMEOUT = 30.0
#: How long a cancelled prompt may take to wind down before the turn gives up on it.
CANCEL_GRACE = 5.0
#: A session opened ahead of time is used only this long; after that a fresh one is opened.
SPARE_MAX_AGE = 300.0


class VibeTurnError(RuntimeError):
    """A failed turn. ``status_code`` follows HTTP meaning so Hermes' retry/failover logic can classify it."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = True,
        resets_at: int | None = None,
        context_overflow: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.context_overflow = context_overflow
        self.body: dict[str, Any] = {"error": {"message": message}}
        if resets_at is not None:
            self.body["resets_at"] = resets_at


class TurnCancelled(RuntimeError):
    """The caller cancelled the turn (Hermes interrupt or closed stream)."""


class SlotCapacityCancelled(TurnCancelled):
    """Cancelled while waiting for a free turn slot behind a full ``max_concurrent`` cap."""

    def __init__(self, running: int, limit: int) -> None:
        self.running = running
        self.limit = limit
        super().__init__(
            f"Mistral Vibe turn cancelled while waiting for a free turn slot ({running} running, "
            f"max_concurrent={limit}). Raise HERMES_VIBE_MAX_CONCURRENT (or the max_concurrent plugin setting) "
            "to run more at once."
        )


class VibeStalled(TimeoutError):
    """Vibe went silent mid-turn for longer than the stall limit. A ``TimeoutError``, so Hermes
    treats it as a transport timeout and retries. ``process_ok`` says whether Vibe still
    acknowledged the cancel (the process is healthy and can stay in the pool)."""

    def __init__(self, message: str, *, process_ok: bool) -> None:
        super().__init__(message)
        self.process_ok = process_ok


@dataclass
class TurnRequest:
    cwd: str
    prompt: list[dict[str, Any]]
    deadline: float
    model: str | None = None  # checked against the session: the process was launched for it
    require_tool: bool = False
    on_text: Callable[[str], None] | None = None
    on_reasoning: Callable[[str], None] | None = None
    #: Fired whenever real model progress arrives (text, thinking, tool call), for stream heartbeats.
    on_progress: Callable[[], None] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    #: Maps a call of one of Vibe's own tools (name, ACP rawInput) to a Hermes call (name, arguments
    #: JSON), or None when Hermes has no equivalent. See ``native.translate``.
    translate: Callable[[str, Any], tuple[str, str] | None] | None = None
    #: Reasoning level Hermes asked for, as a Vibe level name (None: the model's configured default).
    effort: str | None = None
    #: The level the process was launched with for this turn (checked against the session).
    thinking: str | None = None
    #: Seconds without any ACP update before the turn counts as stalled (0: no watchdog).
    stall_seconds: float = 0.0
    #: Called with each new session's ``session/new`` result (model facts are learned from it).
    on_session: Callable[[dict[str, Any]], None] | None = None


@dataclass
class TurnResult:
    text: str
    reasoning: str
    model: str
    stop_reason: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    native_tool_attempts: int = 0
    #: Vibe functions the model called that Hermes has no equivalent for (refused).
    refused_names: list[str] = field(default_factory=list)
    #: Calls of Vibe's own tools, translated to Hermes tools: ``[(name, arguments_json)]``.
    native_calls: list[tuple[str, str]] = field(default_factory=list)
    #: Model requests Vibe made for this turn (``usage_update._meta.steps``); above 2 means the model
    #: spent requests on calls Vibe refused without reporting them over ACP.
    steps: int = 0
    #: The session's thinking level, as Vibe reported it.
    thinking: str = ""


# ── session config options ───────────────────────────────────
def config_option(session: Mapping[str, Any] | None, option_id: str) -> dict[str, Any] | None:
    for option in (session or {}).get("configOptions") or ():
        if isinstance(option, dict) and option_id in (option.get("id"), option.get("category")):
            return option
    return None


def option_values(option: Mapping[str, Any] | None) -> list[str]:
    values: list[str] = []
    for entry in (option or {}).get("options") or ():
        if isinstance(entry, dict) and isinstance(entry.get("value"), str) and entry["value"] not in values:
            values.append(entry["value"])
    return values


def model_entries(session: Mapping[str, Any] | None) -> list[dict[str, str]]:
    """``[{id, label, note}]`` of the models the signed-in account offers in this session."""
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for entry in (config_option(session, "model") or {}).get("options") or ():
        if not isinstance(entry, dict) or not isinstance(entry.get("value"), str) or entry["value"] in seen:
            continue
        seen.add(entry["value"])
        label = str(entry.get("name") or entry["value"])
        target = str(entry.get("description") or "")
        rows.append({"id": entry["value"], "label": label,
                     "note": f"→ {target}" if target and target != entry["value"] else ""})
    return rows


def model_matches(session: Mapping[str, Any] | None, requested: str) -> bool:
    """Whether the session runs ``requested``: the same option value, or an alias of the same model.

    Vibe falls back to its default model, silently, when the requested one is unknown, so the
    session's reported model is checked rather than trusted.
    """
    option = config_option(session, "model") or {}
    current = option.get("currentValue")
    if current == requested:
        return True
    targets = {str(e.get("value")): str(e.get("description") or e.get("value"))
               for e in option.get("options") or () if isinstance(e, dict)}
    current_target = targets.get(str(current), str(current))
    return requested in (current_target,) or targets.get(requested) == current_target


# ── errors ───────────────────────────────────────────────────
_AUTH_MARKERS = ("api key", "unauthorized", "authentication", "not signed in", "sign in", "401")
_RATE_MARKERS = ("rate limit", "rate-limit", "429", "too many requests", "quota", "capacity exceeded")
_CONTEXT_MARKERS = (
    "context length", "context_length", "context window", "prompt is too long", "prompt too long",
    "maximum context", "too many tokens", "token limit exceeded", "input is too long",
)
_OVERLOAD_MARKERS = ("overloaded", "529", "503", "service unavailable", "bad gateway", "502", "504", "gateway timeout")
_TRANSPORT_MARKERS: tuple[tuple[str, str], ...] = (
    ("connection reset", "connection reset"),
    ("connectionreseterror", "connection reset"),
    ("broken pipe", "connection reset"),
    ("connection refused", "connection refused"),
    ("network is unreachable", "network is unreachable"),
    ("enetunreach", "network is unreachable"),
    ("no route to host", "no route to host"),
    ("ehostunreach", "no route to host"),
    ("getaddrinfo", "getaddrinfo failed"),
    ("gaierror", "getaddrinfo failed"),
    ("name or service not known", "getaddrinfo failed"),
    ("temporary failure in name resolution", "getaddrinfo failed"),
    ("remoteprotocolerror", "response ended prematurely"),
    ("incompleteread", "response ended prematurely"),
    ("unexpected eof", "response ended prematurely"),
    ("premature", "response ended prematurely"),
    ("timed out", "timed out"),
    ("readtimeout", "timed out"),
    ("connecttimeout", "timed out"),
)


def _extract_reset_epoch(data: Any) -> int | None:
    if not isinstance(data, Mapping):
        return None
    for key in ("resets_at", "resetsAt", "reset_at", "retry_after_epoch"):
        raw = data.get(key)
        if not isinstance(raw, bool) and isinstance(raw, (int, float)) and math.isfinite(raw) and raw > 0:
            return round(raw / 1000 if raw > 1e11 else raw)
    return None


def classify_acp_error(exc: AcpError) -> VibeTurnError:
    message = redact_secrets(exc.message or str(exc))
    lower = message.lower()
    if exc.code == ACP_AUTH_REQUIRED or any(marker in lower for marker in _AUTH_MARKERS):
        return VibeTurnError(f"Mistral Vibe rejected its sign-in: {message} {LOGIN_HINT}", status_code=401,
                             retryable=False)
    if any(marker in lower for marker in _RATE_MARKERS):
        return VibeTurnError(f"Mistral Vibe usage limit: {message}", status_code=429,
                             resets_at=_extract_reset_epoch(exc.data))
    if any(marker in lower for marker in _CONTEXT_MARKERS):
        return VibeTurnError(f"Mistral Vibe context length exceeded: {message}", status_code=400,
                             retryable=False, context_overflow=True)
    for marker, phrase in _TRANSPORT_MARKERS:
        if marker in lower:
            suffix = "" if phrase in lower else f" [{phrase}]"
            return VibeTurnError(f"Mistral Vibe upstream connection error: {message}{suffix}", status_code=503,
                                 retryable=True)
    if any(marker in lower for marker in _OVERLOAD_MARKERS):
        return VibeTurnError(f"Mistral Vibe temporarily unavailable: {message}", status_code=503, retryable=True)
    if exc.code in (-32602, -32600):
        return VibeTurnError(f"Mistral Vibe refused the request: {message}", status_code=400, retryable=False)
    return VibeTurnError(f"Mistral Vibe error: {message}", status_code=502)


def _stop_reason(result: Mapping[str, Any], session: Mapping[str, Any]) -> str:
    reason = str(result.get("stopReason") or "end_turn")
    # The one-request limit this bridge sets is how every turn ends, not a cut-off answer.
    return "end_turn" if reason == "max_turn_requests" and session.get("_hermes_max_turns") else reason


#: Session updates that carry model output; anything else does not reset the stall watchdog.
PROGRESS_UPDATES = frozenset({"agent_message_chunk", "agent_thought_chunk", "tool_call", "tool_call_update", "plan"})


def _kinds(kinds: dict[Any, int]) -> str:
    return ", ".join(f"{k}={n}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1])) or "none"


def thinking_facts(session: Mapping[str, Any] | None) -> tuple[str, list[str]]:
    """``(current level, offered levels)`` of a session ("" and [] when the model has no control)."""
    option = config_option(session, "thinking") or {}
    current = option.get("currentValue")
    return (current if isinstance(current, str) else ""), option_values(option)


# ── sessions ─────────────────────────────────────────────────
# Opening a session costs 0.2 s on a warm process (0.7 s for its first) and closing one another
# 0.1 s. Neither belongs on a request's critical path: every request takes a session that was
# opened ahead of time (a fresh, unused one, so nothing is shared between requests) and the
# next one is opened in the background; sessions are closed without waiting for the reply.
#: Model requests Vibe may make per prompt. Hermes runs the agent loop, so one is all a turn needs:
#: when the model calls one of Vibe's own tools, Vibe refuses it and stops instead of starting a
#: second request (with the whole prompt again) to tell the model so. A session setting, never saved.
SESSION_MAX_TURNS = "1"


def _cancel_error() -> TurnCancelled:
    return TurnCancelled("Mistral Vibe turn cancelled")


def _new_session(conn: VibeConnection, cwd: str, timeout: float,
                 *, cancel: threading.Event | None = None) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    try:
        session = conn.request("session/new", {"cwd": cwd, "mcpServers": []}, timeout=timeout,
                               cancel=cancel, on_cancel=_cancel_error) or {}
    except AcpError as exc:
        raise classify_acp_error(exc) from exc
    session_id = str(session.get("sessionId") or "").strip()
    if not session_id:
        raise VibeTurnError("Mistral Vibe did not return a session id.")
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Timed out configuring Mistral Vibe session")
        conn.request("session/set_config_option", {"sessionId": session_id, "configId": "max_turns",
                                                   "value": SESSION_MAX_TURNS}, timeout=remaining,
                     cancel=cancel, on_cancel=_cancel_error)
        session["_hermes_max_turns"] = True
    except AcpError as exc:  # an older Vibe: the turn is cut short by cancelling it instead
        logger.debug("Vibe session has no max_turns setting: %s", exc)
    except BaseException:
        close_session(conn, session_id)
        raise
    return session


def refill_spare(conn: VibeConnection, cwd: str) -> None:
    """Open the next spare session for ``cwd`` in the background (no-op when one exists)."""
    if not conn.alive or not conn.start_refill(cwd):
        return

    def work() -> None:
        session = None
        try:
            session = _new_session(conn, cwd, CONTROL_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 - the next request opens its own session
            logger.debug("Opening a spare Vibe session failed: %s", exc)
        finally:
            conn.finish_refill(cwd, session)

    threading.Thread(target=work, name="vibe-acp-spare", daemon=True).start()


def open_session(conn: VibeConnection, cwd: str, timeout: float, *, spare: bool = True,
                 cancel: threading.Event | None = None) -> dict[str, Any]:
    """A fresh session on ``conn``: the spare one when ready, else a new one. ``spare`` also
    prepares the next."""
    if cancel is not None and cancel.is_set():
        raise _cancel_error()
    session = conn.take_spare(cwd, SPARE_MAX_AGE) if spare else None
    if session is None:
        session = _new_session(conn, cwd, timeout, cancel=cancel)
    if spare:
        refill_spare(conn, cwd)
    return session


def close_session(conn: VibeConnection, session_id: str) -> None:
    """Close a session without waiting: Vibe frees it in its own time."""
    if conn.alive:
        conn.send_and_forget("session/close", {"sessionId": session_id})


# ── the turn ─────────────────────────────────────────────────

def run_turn(conn: VibeConnection, req: TurnRequest) -> TurnResult:
    """Run one prompt in a new session on ``conn``. Raises VibeTurnError, TurnCancelled, TimeoutError
    or ConnectionLost."""

    def left(cap: float | None = None) -> float:
        remaining = req.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Mistral Vibe did not answer before the request timeout")
        return min(remaining, cap) if cap is not None else remaining

    if req.cancel.is_set():
        raise TurnCancelled("Mistral Vibe turn cancelled")
    started = time.monotonic()
    try:
        session = open_session(conn, req.cwd, left(CONTROL_TIMEOUT), cancel=req.cancel)
    except ConnectionLost as exc:
        # Mark that the warm connection died before any prompt was transmitted, so the client can
        # transparently recover on a fresh process without risking duplicate inference.
        exc.before_prompt = True  # type: ignore[attr-defined]
        raise
    session_id = str(session["sessionId"])
    opened = time.monotonic() - started
    if req.on_session is not None:
        req.on_session(session)
    thinking, _levels = thinking_facts(session)
    if req.thinking and thinking != req.thinking:
        logger.warning("Mistral Vibe runs thinking %r, not the requested %r", thinking or "?", req.thinking)
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    stop = threading.Event()  # set by the update handler when the turn must end early
    state: dict[str, Any] = {"attempts": 0, "lost": False, "cached": 0, "seen_calls": set(),
                             "native": [], "pending": set(), "native_at": 0.0,
                             "activity": time.monotonic(), "first_output": 0.0, "kinds": {}}
    try:
        if req.model and not model_matches(session, req.model):
            offered = ", ".join(option_values(config_option(session, "model"))) or "none"
            raise VibeTurnError(
                f"Model not found: Mistral Vibe does not offer model {req.model!r} for this account "
                f"(available: {offered}).",
                status_code=404, retryable=False)
        model = req.model or str((config_option(session, "model") or {}).get("currentValue") or "")

        def cancel_now() -> None:
            # Straight from the reader thread: Vibe sends the model its refusal at once, and every
            # millisecond saved is a model request (and its tokens) not started.
            if not state.get("cancel_sent"):
                state["cancel_sent"] = True
                try:
                    conn.notify("session/cancel", {"sessionId": session_id})
                except ConnectionLost:
                    pass

        def on_update(params: dict[str, Any] | None) -> None:
            if params is None:
                state["lost"] = True
                stop.set()
                return
            update = params.get("update") or {}
            kind = update.get("sessionUpdate")
            kinds = state["kinds"]
            kinds[kind] = kinds.get(kind, 0) + 1
            if kind in PROGRESS_UPDATES:
                # Only model output counts as life: Vibe also sends bookkeeping updates (usage,
                # session info, commands) while the model API call hangs.
                state["activity"] = time.monotonic()
                if req.on_progress is not None and (
                    kind in ("tool_call", "tool_call_update", "plan")
                    or (kind == "agent_message_chunk" and req.on_text is None)
                    or (kind == "agent_thought_chunk" and req.on_reasoning is None)
                ):
                    req.on_progress()
            if kind in ("agent_message_chunk", "agent_thought_chunk", "tool_call") and not state["first_output"]:
                state["first_output"] = state["activity"]
            if kind in ("agent_message_chunk", "agent_thought_chunk"):
                content = update.get("content") or {}
                text = content.get("text") if isinstance(content, dict) else None
                if not isinstance(text, str) or not text:
                    return
                if kind == "agent_message_chunk":
                    if state["native"]:
                        return  # the model reacting to Vibe's refusal of calls Hermes will run
                    text_parts.append(text)
                    if req.on_text is not None:
                        req.on_text(text)
                else:
                    reasoning_parts.append(text)
                    if req.on_reasoning is not None:
                        req.on_reasoning(text)
            elif kind == "usage_update":
                meta = update.get("_meta") or {}
                if isinstance(meta.get("cachedTokens"), int):
                    state["cached"] = meta["cachedTokens"]
                if isinstance(meta.get("steps"), int):
                    state["steps"] = meta["steps"]
            elif kind == "tool_call_update":
                if update.get("status") in ("failed", "completed"):
                    state["pending"].discard(update.get("toolCallId"))
                    if state["native"] and not state["pending"]:
                        cancel_now()
            elif kind == "tool_call":
                call_id = update.get("toolCallId")
                if call_id in state["seen_calls"]:
                    return
                state["seen_calls"].add(call_id)
                # The model reached for one of Vibe's own tools. Vibe refuses it by policy (nothing
                # runs). When Hermes has the same kind of tool the call is handed to Hermes; otherwise
                # the model is told it was refused, and a model that keeps trying is stopped.
                name = str((update.get("_meta") or {}).get("tool_name") or "")
                translated = req.translate(name, update.get("rawInput")) if req.translate and name else None
                if translated is not None:
                    logger.info("Model called %r natively; handing it to Hermes as %r", name, translated[0])
                    if not state["native"]:
                        state["text_cut"] = len(text_parts)  # what follows is a reaction to the refusal
                    state["native"].append(translated)
                    if update.get("status") not in ("failed", "completed"):
                        state["pending"].add(call_id)
                    state["native_at"] = time.monotonic()
                    return
                name = name or str(update.get("title") or "")
                state["attempts"] += 1
                state.setdefault("refused", []).append(name or "?")
                logger.info("Model called Vibe's disabled tool %r (attempt %d)", name or "?", state["attempts"])
                if state["attempts"] >= MAX_NATIVE_TOOL_ATTEMPTS:
                    stop.set()

        if req.cancel.is_set():
            raise TurnCancelled("Mistral Vibe turn cancelled")
        left()
        conn.subscribe(session_id, on_update)
        prompt_sent = state["activity"] = time.monotonic()
        pending = None
        cancelled_by = ""
        try:
            pending = conn.send_request("session/prompt", {"sessionId": session_id, "prompt": req.prompt})
            while not pending.done():
                if req.cancel.is_set():
                    cancelled_by = "caller"
                elif stop.is_set():
                    cancelled_by = "lost" if state["lost"] else "attempts"
                elif state["native"] and (not state["pending"]
                                          or time.monotonic() - state["native_at"] > NATIVE_BATCH_GRACE):
                    # Vibe has refused the whole batch of calls; Hermes runs them instead.
                    cancelled_by = "native"
                elif time.monotonic() >= req.deadline:
                    cancelled_by = "deadline"
                elif req.stall_seconds and time.monotonic() - state["activity"] > req.stall_seconds:
                    # Nothing from Vibe for this long: the model API stalled (or Vibe is stuck in
                    # its own retries). Hermes retries the request on a fresh session.
                    cancelled_by = "stall"
                if cancelled_by:
                    break
                pending.wait_done(0.05)
            if not cancelled_by and stop.is_set() and not state["lost"]:
                # The prompt finished in the same instant the attempt cap was reached.
                cancelled_by = "attempts"
            if cancelled_by == "native":
                cancel_now()
                try:
                    result = pending.wait(CANCEL_GRACE) or {}
                except (AcpError, TimeoutError, ConnectionLost):
                    result = {}
            elif cancelled_by and cancelled_by != "lost":
                try:
                    conn.notify("session/cancel", {"sessionId": session_id})
                except ConnectionLost:
                    pass
                try:
                    pending.wait(CANCEL_GRACE)
                except (AcpError, TimeoutError, ConnectionLost):
                    pass
                if cancelled_by == "caller":
                    raise TurnCancelled("Mistral Vibe turn cancelled")
                if cancelled_by == "stall":
                    silent = time.monotonic() - state["activity"]
                    logger.warning("Vibe turn stalled: model=%s no model output for %.0fs (limit %.0fs, %s); "
                                   "updates seen: %s", model, silent, req.stall_seconds,
                                   "HERMES_VIBE_STALL_SECONDS", _kinds(state["kinds"]))
                    raise VibeStalled(
                        f"Mistral Vibe stalled: no output from the model for {silent:.0f}s "
                        f"(HERMES_VIBE_STALL_SECONDS={req.stall_seconds:g}); the request can be retried.",
                        process_ok=pending.done())
                if cancelled_by == "deadline":
                    raise TimeoutError("Mistral Vibe did not answer before the request timeout")
                raise VibeTurnError(
                    "The model kept calling Mistral Vibe's built-in tools, which are disabled when Vibe "
                    "runs as a Hermes provider.", status_code=502)
            else:
                try:
                    result = pending.wait(1.0) or {}
                except AcpError as exc:
                    raise classify_acp_error(exc) from exc
        finally:
            if pending is not None:
                pending.forget()
            conn.unsubscribe(session_id)
    finally:
        close_session(conn, session_id)

    if req.cancel.is_set():
        raise TurnCancelled("Mistral Vibe turn cancelled")
    if result.get("stopReason") == "cancelled" and not state["native"]:
        raise VibeTurnError("Mistral Vibe cancelled the prompt before completion.", status_code=503)
    usage = result.get("usage") or {}
    done = time.monotonic()
    first = state["first_output"] - prompt_sent if state["first_output"] else None
    logger.info("Vibe turn: model=%s thinking=%s steps=%s stop=%s handed_to_hermes=%d refused=%d in=%s out=%s "
                "cached=%s session=%.2fs first=%s total=%.2fs",
                model, thinking or "-", state.get("steps"), result.get("stopReason"), len(state["native"]),
                state["attempts"], usage.get("inputTokens"), usage.get("outputTokens"),
                state["cached"] or usage.get("cachedReadTokens") or 0, opened,
                f"{first:.2f}s" if first is not None else "-", done - started)
    prompt_tokens = int(usage.get("inputTokens") or 0)
    completion_tokens = int(usage.get("outputTokens") or 0)
    return TurnResult(
        text="".join(text_parts[:state.get("text_cut", len(text_parts))]),
        reasoning="".join(reasoning_parts), model=model,
        stop_reason="tool_calls" if state["native"] else _stop_reason(result, session),
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        cached_tokens=int(state["cached"] or usage.get("cachedReadTokens") or 0),
        native_tool_attempts=int(state["attempts"]),
        refused_names=list(dict.fromkeys(state.get("refused", []))),
        native_calls=list(state["native"]),
        steps=int(state.get("steps") or 0),
        thinking=thinking,
    )
