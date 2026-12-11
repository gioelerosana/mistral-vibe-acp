"""One model turn: a fresh ACP session on a (warm) Vibe connection, one prompt, its reply.

Every Hermes request opens its own session, so no conversation state lives in Vibe
between requests; the session is closed afterwards.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .config import LOGIN_HINT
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


class VibeTurnError(RuntimeError):
    """A failed turn. ``status_code`` follows HTTP meaning so Hermes' retry/failover logic can classify it."""

    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = True) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.body = {"error": {"message": message}}


class TurnCancelled(RuntimeError):
    """The caller cancelled the turn (Hermes interrupt or closed stream)."""


@dataclass
class TurnRequest:
    cwd: str
    prompt: list[dict[str, Any]]
    deadline: float
    model: str | None = None  # checked against the session: the process was launched for it
    on_text: Callable[[str], None] | None = None
    on_reasoning: Callable[[str], None] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    #: Maps a call of one of Vibe's own tools (name, ACP rawInput) to a Hermes call (name, arguments
    #: JSON), or None when Hermes has no equivalent. See ``native.translate``.
    translate: Callable[[str, Any], tuple[str, str] | None] | None = None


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
    #: Calls of Vibe's own tools, translated to Hermes tools: ``[(name, arguments_json)]``.
    native_calls: list[tuple[str, str]] = field(default_factory=list)
    #: Model requests Vibe made for this turn (``usage_update._meta.steps``); above 2 means the model
    #: spent requests on calls Vibe refused without reporting them over ACP.
    steps: int = 0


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


def classify_acp_error(exc: AcpError) -> VibeTurnError:
    message = exc.message or str(exc)
    lower = message.lower()
    if exc.code == ACP_AUTH_REQUIRED or any(marker in lower for marker in _AUTH_MARKERS):
        return VibeTurnError(f"Mistral Vibe rejected its sign-in: {message} {LOGIN_HINT}", status_code=401,
                             retryable=False)
    if any(marker in lower for marker in _RATE_MARKERS):
        return VibeTurnError(f"Mistral Vibe usage limit: {message}", status_code=429)
    if exc.code in (-32602, -32600):
        return VibeTurnError(f"Mistral Vibe refused the request: {message}", status_code=400, retryable=False)
    return VibeTurnError(f"Mistral Vibe error: {message}", status_code=502)


# ── the turn ─────────────────────────────────────────────────
def open_session(conn: VibeConnection, cwd: str, timeout: float) -> dict[str, Any]:
    try:
        session = conn.request("session/new", {"cwd": cwd, "mcpServers": []}, timeout=timeout) or {}
    except AcpError as exc:
        raise classify_acp_error(exc) from exc
    if not str(session.get("sessionId") or "").strip():
        raise VibeTurnError("Mistral Vibe did not return a session id.")
    return session


def close_session(conn: VibeConnection, session_id: str) -> None:
    if not conn.alive:
        return
    try:
        conn.request("session/close", {"sessionId": session_id}, timeout=5.0)
    except (AcpError, ConnectionLost, TimeoutError) as exc:
        logger.debug("Closing Vibe session %s failed: %s", session_id, exc)


def run_turn(conn: VibeConnection, req: TurnRequest) -> TurnResult:
    """Run one prompt in a new session on ``conn``. Raises VibeTurnError, TurnCancelled, TimeoutError
    or ConnectionLost."""

    def left(cap: float | None = None) -> float:
        remaining = req.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Mistral Vibe did not answer before the request timeout")
        return min(remaining, cap) if cap is not None else remaining

    session = open_session(conn, req.cwd, left(CONTROL_TIMEOUT))
    session_id = str(session["sessionId"])
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    stop = threading.Event()  # set by the update handler when the turn must end early
    state: dict[str, Any] = {"attempts": 0, "lost": False, "cached": 0, "seen_calls": set(),
                             "native": [], "pending": set(), "native_at": 0.0}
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
            if kind in ("agent_message_chunk", "agent_thought_chunk"):
                content = update.get("content") or {}
                text = content.get("text") if isinstance(content, dict) else None
                if not isinstance(text, str) or not text:
                    return
                if kind == "agent_message_chunk":
                    if state["native"] and not state["pending"]:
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
                    logger.info("Model called Vibe's %r; handing it to Hermes as %r", name, translated[0])
                    if not state["native"]:
                        state["text_cut"] = len(text_parts)  # what follows is a reaction to the refusal
                    state["native"].append(translated)
                    if update.get("status") not in ("failed", "completed"):
                        state["pending"].add(call_id)
                    state["native_at"] = time.monotonic()
                    return
                name = name or str(update.get("title") or "")
                state["attempts"] += 1
                logger.info("Model called Vibe's disabled tool %r (attempt %d)", name or "?", state["attempts"])
                if state["attempts"] >= MAX_NATIVE_TOOL_ATTEMPTS:
                    stop.set()

        conn.subscribe(session_id, on_update)
        pending = conn.send_request("session/prompt", {"sessionId": session_id, "prompt": req.prompt})
        cancelled_by = ""
        try:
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
            pending.forget()
            conn.unsubscribe(session_id)
    finally:
        close_session(conn, session_id)

    usage = result.get("usage") or {}
    logger.info("Vibe turn: model=%s steps=%s stop=%s handed_to_hermes=%d refused=%d in=%s out=%s",
                model, state.get("steps"), result.get("stopReason"), len(state["native"]), state["attempts"],
                usage.get("inputTokens"), usage.get("outputTokens"))
    prompt_tokens = int(usage.get("inputTokens") or 0)
    completion_tokens = int(usage.get("outputTokens") or 0)
    return TurnResult(
        text="".join(text_parts[:state.get("text_cut", len(text_parts))]),
        reasoning="".join(reasoning_parts), model=model,
        stop_reason="tool_calls" if state["native"] else str(result.get("stopReason") or "end_turn"),
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        cached_tokens=int(state["cached"] or usage.get("cachedReadTokens") or 0),
        native_tool_attempts=int(state["attempts"]),
        native_calls=list(state["native"]),
        steps=int(state.get("steps") or 0),
    )
