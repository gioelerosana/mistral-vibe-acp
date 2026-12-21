"""The OpenAI-client facade Hermes talks to: ``client.chat.completions.create(...)``.

Hermes-independent. The plugin supplies a working directory resolver and a tool-call factory.
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
import math
import os
import queue
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from . import concurrency, config, native
from .pool import POOL, VibePool, launch_key
from .rpc import AcpError, ConnectionLost
from .transcript import ParsedCall, ParsedReply, StreamFilter, parse_reply, render_request
from .turn import (CONTROL_TIMEOUT, SlotCapacityCancelled, TurnCancelled, TurnRequest, TurnResult, VibeStalled,
                   VibeTurnError, classify_acp_error, close_session, config_option, model_entries, model_matches,
                   open_session, run_turn, thinking_facts)

logger = logging.getLogger("hermes.mistral_vibe_acp")

PLACEHOLDER_MODEL = "mistral-vibe-acp"
# Non-`acp://` scheme: Hermes's `_should_stream()` unconditionally disables streaming for `acp://`
# and `acp+tcp://` URLs before checking `ProviderProfile.supports_streaming`. Using `vibe-acp://`
# lets Hermes honor `supports_streaming=True` while remaining a non-HTTP marker URL.
MARKER_BASE_URL = "vibe-acp://mistral-vibe"
DEFAULT_TIMEOUT = 900.0
#: Room for Vibe's own system prompt and tool declarations (about 4.7k tokens in Vibe 3.1) in the window.
VIBE_OVERHEAD_TOKENS = 8192
#: Minimum interval between content-free streaming liveness heartbeats during held output or queueing.
_HEARTBEAT_SECONDS = 1.0
#: Cap on in-memory model metadata caches.
_MAX_CACHE_ENTRIES = 128

_STATE_LOCK = threading.Lock()
#: Model -> usable context, learned from Vibe. Keyed by resolved model ("" for Vibe's default).
_CONTEXT_SIZES: dict[str, tuple[Any, int | None]] = {}
RETRY_NOTE = (
    "\n\n<hermes_note>Your previous attempt at this turn contained a ```hermes block that was cut "
    "off, invalid or unavailable. The entire attempt was discarded. Use only offered tools, each in one "
    "complete block.</hermes_note>"
)
REFUSED_NOTE = (
    "\n\n<hermes_note>Your previous attempt at this turn called {names} as a function. Those functions "
    "do not exist here and the call was refused. Write the turn again: call Hermes tools only with "
    "```hermes blocks, or answer directly.</hermes_note>"
)
START_TIMEOUT = 60.0


class _Obj(SimpleNamespace):
    """``SimpleNamespace`` with an OpenAI/Pydantic-compatible ``model_dump()``."""

    def model_dump(self, **_: Any) -> dict[str, Any]:
        def unpack(value: Any) -> Any:
            if isinstance(value, SimpleNamespace):
                return {k: unpack(v) for k, v in vars(value).items()}
            if isinstance(value, list):
                return [unpack(item) for item in value]
            if isinstance(value, dict):
                return {k: unpack(v) for k, v in value.items()}
            return copy.deepcopy(value)

        return unpack(self)


NS = _Obj


@dataclass
class ModelFacts:
    """What a model's session says about it: the alias and name Vibe runs it under, its thinking
    levels and the level it uses by default. Learned from ``session/new`` (no inference)."""

    alias: str
    name: str
    levels: list[str] = field(default_factory=list)
    default: str = ""
    fingerprint: Any = None


#: Requested (resolved) model -> its facts, learned on its default-thinking process.
_MODEL_FACTS: dict[str, ModelFacts] = {}
#: Requested model -> (install fingerprint, thinking levels the model API refused). A level can be
#: in the user's Vibe config yet not accepted by the served model (a hand-written thinking_levels).
_REJECTED_LEVELS: dict[str, tuple[Any, set[str]]] = {}
#: Requested model -> the thinking level its last request ran with (None: the default), so a
#: pre-warm starts the process the next request will use.
_LAST_THINKING: dict[str, str | None] = {}
_PLUGIN_FINGERPRINT = config.plugin_fingerprint()
_warned_plugin_change = False


def _cache_put(store: dict[str, Any], key: str, value: Any) -> None:
    if key not in store and len(store) >= _MAX_CACHE_ENTRIES:
        store.pop(next(iter(store)))
    store[key] = value


def _facts_from(session: Mapping[str, Any], fingerprint: Any) -> ModelFacts | None:
    option = config_option(session, "model") or {}
    alias = option.get("currentValue")
    if not isinstance(alias, str) or not alias:
        return None
    name = next((str(e.get("description") or alias) for e in option.get("options") or ()
                 if isinstance(e, dict) and e.get("value") == alias), alias)
    current, levels = thinking_facts(session)
    return ModelFacts(alias=alias, name=name, levels=levels, default=current, fingerprint=fingerprint)


def requested_effort(kwargs: Mapping[str, Any]) -> str | None:
    """The reasoning level a chat-completions call asks for, as a Vibe level name, or None.

    Hermes sends ``reasoning_effort`` (this provider's ``build_api_kwargs_extras``); OpenAI-style
    ``extra_body={"reasoning": {...}}`` / ``reasoning={...}`` and ``extra_body["reasoning_effort"]``
    are read too.
    """
    extra = kwargs.get("extra_body") if isinstance(kwargs.get("extra_body"), Mapping) else {}
    for value in (kwargs.get("reasoning_effort"), kwargs.get("reasoning"), extra.get("reasoning_effort"),
                  extra.get("reasoning")):
        level = config.normalize_effort(value)
        if level is not None:
            return level
    return None


def _check_plugin_code() -> None:
    global _warned_plugin_change
    with _STATE_LOCK:
        if _warned_plugin_change:
            return
        current = config.plugin_fingerprint()
        # If Hermes imported this plugin from a frozen temp copy that a scratch pruner later removed,
        # every file stat becomes None: that is temp cleanup, not a plugin upgrade on disk.
        if not any(entry is not None for entry in current):
            return
        if current == _PLUGIN_FINGERPRINT:
            return
        _warned_plugin_change = True
    logger.warning("The mistral-vibe-acp plugin changed on disk; restart Hermes (and its gateway) to "
                   "load the new version.")


def _positive_finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _seconds(timeout: Any, default: float = DEFAULT_TIMEOUT) -> float:
    if (direct := _positive_finite(timeout)) is not None:
        return direct
    values = [_positive_finite(getattr(timeout, name, None)) for name in ("read", "write", "connect", "pool", "timeout")]
    numbers = [v for v in values if v is not None]
    return max(numbers) if numbers else default


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Mistral Vibe request timed out")
    return remaining


def _with_note(prompt: list[dict[str, Any]], note: str) -> list[dict[str, Any]]:
    blocks = [dict(block) for block in prompt]
    for block in blocks:
        if block.get("type") == "text":
            block["text"] = str(block.get("text") or "") + note
            return blocks
    return [{"type": "text", "text": note.strip()}, *blocks]


def _default_tool_call(*, call_id: str, name: str, arguments: str) -> Any:
    return NS(id=call_id, call_id=call_id, response_item_id=None, type="function",
              function=NS(name=name, arguments=arguments))


class _Completions:
    def __init__(self, owner: VibeBridgeClient) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        # Hermes' auxiliary seam shares this client and awaits ``create()``. Go async only when an
        # actual coroutine caller invokes us (a running loop alone can wrap a synchronous callback).
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            caller_flags = sys._getframe(1).f_code.co_flags
            if caller_flags & (inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR | inspect.CO_ITERABLE_COROUTINE):
                return self._owner._acreate(**kwargs)
        return self._owner._create_chat_completion(**kwargs)


class VibeBridgeClient:
    """Minimal OpenAI-compatible client backed by Mistral Vibe over ACP."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    placeholder_model = PLACEHOLDER_MODEL
    marker_base_url = MARKER_BASE_URL
    label = "Mistral Vibe ACP"

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None,
                 command: str | None = None, args: list[str] | None = None,
                 acp_command: str | None = None, acp_args: list[str] | None = None, acp_cwd: str | None = None,
                 pool: VibePool | None = None, env_factory: Callable[[], dict[str, str]] | None = None,
                 cwd_resolver: Callable[[], str] | None = None,
                 tool_call_factory: Callable[..., Any] | None = None, **_: Any) -> None:
        self.api_key = api_key or self.placeholder_model
        self.base_url = base_url or self.marker_base_url
        self._command = acp_command or command
        self._args = list(acp_args or args or [])
        self._cwd = acp_cwd
        self._cwd_resolver = cwd_resolver
        self._pool = pool or POOL
        self._env_factory = env_factory or (lambda: dict(os.environ))
        self._tool_call = tool_call_factory or _default_tool_call
        self.chat = NS(completions=_Completions(self))
        self.is_closed = False
        self._inflight: set[threading.Event] = set()
        self._inflight_lock = threading.Lock()

    # ── public surface ───────────────────────────────────────
    def effective_output_cap(self, **_: Any) -> int:
        """ACP ``session/prompt`` cannot enforce a per-request output token cap; report unbounded so
        Hermes' prompt-cache warmer skips synthetic replay calls rather than risking an uncapped reply."""
        return 2**31

    def close(self) -> None:
        """Cancel this client's in-flight turns. The shared Vibe process stays up for other clients."""
        self.is_closed = True
        self.cancel()

    def cancel(self) -> None:
        """Hermes' interrupt hook for non-HTTP transports: stop this client's in-flight turns
        without closing the client (Hermes may call it from another thread)."""
        with self._inflight_lock:
            events = list(self._inflight)
        for event in events:
            event.set()

    def list_models(self, *, timeout_seconds: float = 30.0) -> list[str]:
        return [row["id"] for row in self.discover_models(timeout_seconds=timeout_seconds)]

    def discover_models(self, *, timeout_seconds: float = 30.0) -> list[dict[str, str]]:
        """The account's models, read from a session's config options (no inference)."""
        deadline = time.monotonic() + timeout_seconds
        with self._lease(timeout_seconds) as conn:
            session = open_session(conn, self.cwd, _remaining(deadline))
            try:
                return model_entries(session)
            finally:
                close_session(conn, str(session["sessionId"]))

    def context_length(self, model: str | None = None, *, timeout_seconds: float = 30.0) -> int | None:
        """Tokens of Hermes conversation that fit ``model`` (Vibe's default when None): the window
        Vibe enforces, less what Vibe's own prompt and tool declarations take. Costs no inference."""
        requested = self._resolve_model(model)
        fingerprint = self.configuration_fingerprint()
        with _STATE_LOCK:
            cached = _CONTEXT_SIZES.get(requested)
        if cached is None or cached[0] != fingerprint:
            self._probe(requested, timeout_seconds)
            with _STATE_LOCK:
                cached = _CONTEXT_SIZES.get(requested)
        return cached[1] if cached and cached[0] == fingerprint else None

    def _probe(self, requested: str, timeout_seconds: float) -> dict[str, Any]:
        """Open (and close) a session on the model's default process: starts it if needed and learns
        the model's context window and thinking levels. Costs no inference."""
        deadline = time.monotonic() + timeout_seconds
        fingerprint = self.configuration_fingerprint()
        with self._lease(timeout_seconds, requested or None) as conn:
            session = open_session(conn, self.cwd, _remaining(deadline))
            close_session(conn, str(session["sessionId"]))
            size = conn.context_size
        if requested and not model_matches(session, requested):
            with _STATE_LOCK:
                _cache_put(_CONTEXT_SIZES, requested, (fingerprint, None))
            return session
        self._learn(requested, session, fingerprint)
        if size:
            with _STATE_LOCK:
                _cache_put(_CONTEXT_SIZES, requested, (fingerprint, max(size - VIBE_OVERHEAD_TOKENS, size // 2)))
        return session

    def prewarm(self, model: str | None = None) -> None:
        """Start ``model``'s process in the background, with a session ready, unless it runs: the
        default-thinking one, and the one for the level its last request used."""
        raw_env = self._env_factory()
        if not config.warm_enabled(raw_env):
            return
        requested = self._resolve_model(model)
        with _STATE_LOCK:
            facts = _MODEL_FACTS.get(requested)
            level = _LAST_THINKING.get(requested)
        variants: list[tuple[ModelFacts, str] | None] = [None]
        if facts is not None and level and facts.fingerprint == self.configuration_fingerprint():
            variants.append((facts, level))
        try:
            argv = self._argv(raw_env)
            cold = [v for v in variants
                    if not self._pool.is_warm(argv, self._child_env(requested or None, v, raw_env=raw_env),
                                              cwd=str(Path.home()))]
        except Exception:  # noqa: BLE001 - nothing to warm; the request will report it
            return

        def work() -> None:
            for variant in cold:
                try:
                    if variant is None:
                        self._probe(requested, START_TIMEOUT)
                    else:
                        with self._lease(START_TIMEOUT, requested or None, variant) as conn:
                            session = open_session(conn, self.cwd, CONTROL_TIMEOUT)
                            close_session(conn, str(session["sessionId"]))
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Pre-warming Mistral Vibe for %r failed: %s", model, exc)

        if cold:
            threading.Thread(target=work, name="vibe-acp-prewarm", daemon=True).start()

    def model_facts(self, model: str | None, *, timeout_seconds: float = 30.0) -> ModelFacts | None:
        """The model's thinking levels and default (cached; learned from a session, no inference)."""
        requested = self._resolve_model(model)
        fingerprint = self.configuration_fingerprint()
        with _STATE_LOCK:
            facts = _MODEL_FACTS.get(requested)
        if facts is not None and facts.fingerprint == fingerprint:
            return facts
        session = self._probe(requested, timeout_seconds)
        if requested and not model_matches(session, requested):
            return None
        return _facts_from(session, fingerprint)

    def _learn(self, requested: str, session: Mapping[str, Any], fingerprint: Any) -> ModelFacts | None:
        facts = _facts_from(session, fingerprint)
        if facts is not None:
            with _STATE_LOCK:
                _cache_put(_MODEL_FACTS, requested, facts)
        return facts

    def _resolve_model(self, model: str | None) -> str:
        requested = str(model or "").strip()
        if requested in ("", self.placeholder_model, "mistral-acp", "vibe-acp"):
            return ""
        return config.MODEL_ALIASES.get(requested, requested)

    def auth_status(self, *, timeout_seconds: float = 30.0) -> dict[str, Any]:
        """Vibe's own sign-in report (``_auth/status``): whether a credential is configured. It does
        not prove the credential is still valid; the first request does."""
        deadline = time.monotonic() + timeout_seconds
        with self._lease(timeout_seconds) as conn:
            result = conn.request("_auth/status", {}, timeout=_remaining(deadline))
        return result if isinstance(result, dict) else {}

    @property
    def cwd(self) -> str:
        raw = self._cwd or (self._cwd_resolver() if self._cwd_resolver else None) or os.getcwd()
        return str(Path(raw).expanduser().resolve())

    # ── plumbing ─────────────────────────────────────────────
    def _argv(self, raw_env: Mapping[str, str] | None = None) -> list[str]:
        return config.resolve_command(self._command, self._args, env=raw_env)

    def _child_env(
        self,
        model: str | None = None,
        thinking: tuple[ModelFacts, str] | None = None,
        *,
        raw_env: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        env = config.child_env(self._env_factory() if raw_env is None else raw_env)
        if model:
            # Vibe's ACP model switch (session/set_config_option) saves the pick as the user's default
            # model in ~/.vibe/config.toml. Instead, the child is launched with the model through Vibe's
            # environment config layer, which is never written; each model gets its own warm process.
            env["VIBE_ACTIVE_MODEL"] = model
        if thinking is not None:
            # The thinking switch (set_config_option "thinking") is saved to config.toml as well, so a
            # non-default level is also set through the environment layer, as a process of its own.
            facts, level = thinking
            env["VIBE_MODELS"] = config.thinking_models_env(env, facts.alias, facts.name, level)
        return env

    def configuration_fingerprint(self) -> Any:
        try:
            raw_env = self._env_factory()
            argv, env = self._argv(raw_env), self._child_env(raw_env=raw_env)
            return launch_key(argv, env, str(Path.home())), config.install_fingerprint(argv, env)
        except (OSError, ValueError):
            return None

    def _lease(
        self,
        timeout: float,
        model: str | None = None,
        thinking: tuple[ModelFacts, str] | None = None,
        *,
        cancel: threading.Event | None = None,
    ):
        raw_env = self._env_factory()
        argv = self._argv(raw_env)
        env = self._child_env(model, thinking, raw_env=raw_env)
        self._pool.configure(
            idle_seconds=config.idle_seconds(self._pool.idle_seconds, raw_env),
            max_processes=config.max_processes(self._pool.max_processes, raw_env),
        )
        return self._pool.lease(
            argv,
            env,
            cwd=str(Path.home()),
            timeout=min(timeout, START_TIMEOUT),
            warm=config.warm_enabled(raw_env),
            fingerprint=config.install_fingerprint(argv, env),
            cancel=cancel,
            on_cancel=lambda: TurnCancelled("Mistral Vibe turn cancelled"),
        )

    def _thinking_for(self, request: TurnRequest) -> tuple[ModelFacts, str] | None:
        """The process-level thinking override a request needs, or None for the model's default."""
        if not request.effort:
            return None
        try:
            facts = self.model_facts(request.model,
                                     timeout_seconds=min(30.0, _remaining(request.deadline)))
        except Exception as exc:  # noqa: BLE001 - the turn itself will report a broken Vibe
            logger.debug("Could not read Mistral Vibe's thinking levels: %s", exc)
            return None
        if facts is None:
            return None
        with _STATE_LOCK:
            fingerprint, rejected = _REJECTED_LEVELS.get(request.model or "", (None, set()))
            refused = set(rejected) if fingerprint == facts.fingerprint else set()
        level = config.pick_level(request.effort, [lvl for lvl in facts.levels if lvl not in refused])
        if level is None or level == facts.default:
            return None
        return facts, level

    def _run(self, request: TurnRequest) -> TurnResult:
        _check_plugin_code()
        with self._inflight_lock:
            if self.is_closed or request.cancel.is_set():
                raise TurnCancelled("Mistral Vibe turn cancelled")
            self._inflight.add(request.cancel)
        slot: concurrency.Slot | None = None
        try:
            raw_env = self._env_factory()
            limit = config.max_concurrent(raw_env)
            slot = concurrency.acquire(
                limit,
                cancel=request.cancel,
                deadline=request.deadline,
                on_beat=request.on_progress,
                cancel_error=lambda running, cap: (
                    SlotCapacityCancelled(running, cap) if cap > 0 and running >= cap
                    else TurnCancelled("Mistral Vibe turn cancelled")
                ),
            )
            thinking = self._thinking_for(request)
            with _STATE_LOCK:
                _cache_put(_LAST_THINKING, request.model or "", thinking[1] if thinking else None)
            request.stall_seconds = config.stall_seconds(raw_env)
            try:
                return self._attempt(request, thinking)
            except VibeTurnError as exc:
                if thinking is None or "reasoning_effort" not in str(exc) or request.cancel.is_set():
                    raise
                # The model API refused the level (e.g. "off" on a model that always reasons, listed
                # in a hand-written thinking_levels). Remember it and answer at the model's default.
                facts, level = thinking
                with _STATE_LOCK:
                    fingerprint, rejected = _REJECTED_LEVELS.get(request.model or "", (None, set()))
                    updated = set(rejected) if fingerprint == facts.fingerprint else set()
                    updated.add(level)
                    _cache_put(_REJECTED_LEVELS, request.model or "", (facts.fingerprint, updated))
                logger.warning("Mistral Vibe model %s refused thinking %r; using its default (%s) instead",
                               facts.alias, level, facts.default or "?")
                return self._attempt(request, None)
        except ConnectionLost as exc:
            raise VibeTurnError(str(exc), status_code=503) from exc
        except AcpError as exc:  # a control request outside run_turn's own mapping
            raise self._explain_model(request, classify_acp_error(exc)) from exc
        except VibeTurnError as exc:
            explained = self._explain_model(request, exc)
            if explained is exc:
                raise
            raise explained from exc
        finally:
            if slot is not None:
                slot.release()
            with self._inflight_lock:
                self._inflight.discard(request.cancel)

    def _attempt(self, request: TurnRequest, thinking: tuple[ModelFacts, str] | None) -> TurnResult:
        request.thinking = thinking[1] if thinking else None
        requested = request.model or ""
        # Sessions of the default-thinking process tell the model's levels and default.
        fingerprint = None if thinking else self.configuration_fingerprint()
        request.on_session = None if thinking else (
            lambda session: self._learn(requested, session, fingerprint)
            if not requested or model_matches(session, requested) else None)
        for attempt in range(2):
            if request.cancel.is_set():
                raise TurnCancelled("Mistral Vibe turn cancelled")
            with self._lease(_remaining(request.deadline), request.model, thinking, cancel=request.cancel) as conn:
                try:
                    return run_turn(conn, request)
                except ConnectionLost as exc:
                    self._pool.discard(conn)
                    # A warm process that silently died between requests (before session/prompt) can
                    # be replaced once cleanly with zero risk of duplicating inference.
                    if attempt == 0 and getattr(exc, "before_prompt", False) and not request.cancel.is_set():
                        logger.info("Warm Mistral Vibe process died before prompt; retrying on a fresh process")
                        continue
                    raise
                except TimeoutError as exc:
                    # A wedged child must not poison the next request: start a fresh one. A stall the
                    # child still answered (cancel acknowledged) leaves a healthy process.
                    if not request.cancel.is_set() and not (isinstance(exc, VibeStalled) and exc.process_ok):
                        self._pool.discard(conn)
                    raise
        raise AssertionError("unreachable")

    def _explain_model(self, request: TurnRequest, error: VibeTurnError) -> VibeTurnError:
        """After a failure with an explicit model, check (on the default-model process) whether the
        account offers that model at all: Vibe silently falls back to its default for an unknown one."""
        if (not request.model or error.status_code in (404, 429) or error.context_overflow
                or request.cancel.is_set()):
            return error
        try:
            rows = self.discover_models(timeout_seconds=min(30.0, _remaining(request.deadline)))
        except Exception:  # noqa: BLE001 - keep the original error
            return error
        ids = [row["id"] for row in rows]
        targets = {row["note"].removeprefix("→ ").strip() for row in rows if row.get("note")}
        if not ids or request.model in ids or request.model in targets:
            return error
        return VibeTurnError(
            f"Model not found: Mistral Vibe does not offer model {request.model!r} for this account "
            f"(available: {', '.join(ids)}).", status_code=404, retryable=False)

    async def _acreate(self, **kwargs: Any) -> Any:
        cancel = threading.Event()
        try:
            result = await asyncio.to_thread(self._create_chat_completion, _cancel=cancel, **kwargs)
            return _AsyncStream(result) if kwargs.get("stream") else result
        except asyncio.CancelledError:
            # Cancel only this call; sibling turns on the shared client keep running.
            cancel.set()
            raise

    def _create_chat_completion(self, *, model: str | None = None, messages: list[Any] | None = None,
                                tools: list[Any] | None = None, tool_choice: Any = None, timeout: Any = None,
                                stream: bool = False, _cancel: threading.Event | None = None, **kwargs: Any) -> Any:
        requested = self._resolve_model(model)
        if self.is_closed:
            raise RuntimeError("Mistral Vibe client is closed")
        rendered = render_request(messages, tools, tool_choice)
        reserved = {str(getattr(c, "id", None) or (c.get("id") if isinstance(c, dict) else ""))
                    for m in messages or () for c in ((m.get("tool_calls") if isinstance(m, dict)
                                                       else getattr(m, "tool_calls", None)) or ())}
        schemas = {spec["name"]: spec["parameters"] for spec in rendered.specs}
        request = TurnRequest(
            cwd=self.cwd, prompt=rendered.blocks(), deadline=time.monotonic() + _seconds(timeout),
            model=requested or None,
            translate=(lambda name, raw: native.translate(name, raw, schemas)) if schemas else None,
            effort=requested_effort(kwargs), require_tool=rendered.require_tool,
            cancel=_cancel if _cancel is not None else threading.Event(),
        )
        names = [spec["name"] for spec in rendered.specs]
        if stream:
            return _LiveStream(self, request, names, reserved, requested or self.placeholder_model)
        result, parsed = self._run_parsed(request, names, reserved)
        return self._completion(result, parsed, reserved, requested)

    def _run_parsed(self, request: TurnRequest, names: list[str], reserved: set[str]):
        """Run the turn and parse it. A reply that lost its call is run once more, with a note,
        rather than handed to Hermes as a final answer: a cut-off or malformed ``hermes`` block, or a
        call of one of Vibe's own functions that Hermes has no equivalent for (Vibe refuses it and,
        with one model request per session, ends the turn there)."""
        result = self._run(request)
        parsed = parse_reply(result.text, names, reserved)
        if (parsed.calls or result.native_calls) and not parsed.malformed:
            return result, parsed
        note = ""
        if parsed.malformed:
            logger.warning("Vibe reply had a malformed tool call block; asking the model once more")
            note = RETRY_NOTE
        elif result.refused_names:
            logger.warning("Model called Vibe's %s, which Hermes has no equivalent for; asking it once more",
                           ", ".join(result.refused_names))
            note = REFUSED_NOTE.format(names=", ".join(f"`{n}`" for n in result.refused_names))
        elif request.require_tool:
            note = "\n\n<hermes_note>This turn requires a tool call. Use an offered tool.</hermes_note>"
        if note:
            if not names:
                note = "\n\n<hermes_note>No tools are available. Answer directly without any calls.</hermes_note>"
            retry = replace(request, prompt=_with_note(request.prompt, note), on_text=None, on_reasoning=None)
            first = result
            result = self._run(retry)
            result.prompt_tokens += first.prompt_tokens
            result.completion_tokens += first.completion_tokens
            result.cached_tokens += first.cached_tokens
            parsed = parse_reply(result.text, names, reserved)
            if result.refused_names and not parsed.calls and not result.native_calls:
                raise VibeTurnError(
                    "The model kept calling Mistral Vibe's built-in tools, which are disabled when Vibe "
                    "runs as a Hermes provider.", status_code=502)
            if parsed.malformed or (request.require_tool and not (parsed.calls or result.native_calls)):
                raise VibeTurnError("Mistral Vibe failed to produce a valid, permitted tool call.", status_code=502)
        return result, parsed

    def _tool_calls(self, parsed_calls: list[ParsedCall], result: TurnResult, reserved: set[str]) -> list[Any]:
        """The reply's text calls, then the model's calls of Vibe's tools translated for Hermes."""
        calls = list(parsed_calls)
        used = set(reserved) | {c.id for c in calls}
        for name, arguments in result.native_calls:
            call_id = f"call_{uuid.uuid4().hex[:24]}"
            while call_id in used:
                call_id = f"call_{uuid.uuid4().hex[:24]}"
            used.add(call_id)
            calls.append(ParsedCall(call_id, name, arguments))
        return [self._tool_call(call_id=c.id, name=c.name, arguments=c.arguments) for c in calls]

    @staticmethod
    def _finish_reason(result: TurnResult, has_calls: bool) -> str:
        if has_calls:
            return "tool_calls"
        if result.stop_reason == "max_tokens":
            return "length"
        if result.stop_reason == "refusal":
            return "content_filter"
        return "stop"

    @staticmethod
    def _usage(result: TurnResult) -> Any:
        return NS(prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                  total_tokens=result.prompt_tokens + result.completion_tokens,
                  prompt_tokens_details=NS(cached_tokens=result.cached_tokens))

    def _completion(self, result: TurnResult, parsed: ParsedReply, reserved: set[str], requested: str) -> Any:
        calls = self._tool_calls(parsed.calls, result, reserved)
        # A turn of thinking alone (no text, no tool call) is the model stalling, not answering.
        # Hermes promotes a reasoning-only `stop` to the final answer and ends the tool loop;
        # leaving reasoning empty lets Hermes' empty-response recovery nudge the model on.
        has_output = bool(parsed.content or calls)
        if not has_output and result.reasoning and result.stop_reason != "refusal":
            logger.debug("Suppressing reasoning-only empty stop turn so Hermes can recover")
        reasoning = (result.reasoning or None) if has_output else None
        message = NS(role="assistant", content=parsed.content or None, tool_calls=calls or None,
                     reasoning=reasoning, reasoning_content=reasoning, reasoning_details=None)
        return NS(id=f"vibe-{int(time.time() * 1000)}", object="chat.completion",
                  model=result.model or requested or self.placeholder_model,
                  choices=[NS(index=0, message=message, finish_reason=self._finish_reason(result, bool(calls)))],
                  usage=self._usage(result))


_END = object()


class _StreamProducer:
    """Keep the worker and its callbacks independent of the consumer's lifetime."""

    def __init__(self, client: VibeBridgeClient, request: TurnRequest, names: list[str], reserved: set[str],
                 model: str) -> None:
        self._client, self._request, self._names, self._reserved = client, request, names, reserved
        self._model = model
        self._queue: queue.Queue[Any] = queue.Queue()
        self._closed = threading.Event()
        self._filter = StreamFilter(hold_json=bool(names))
        self._id = f"vibe-{int(time.time() * 1000)}"
        self._last_emit = time.monotonic()
        self._emit_lock = threading.Lock()
        request.on_text = self._on_text
        request.on_reasoning = self._on_reasoning
        request.on_progress = self._on_progress

    # producer side
    def _chunk(self, delta: Any, finish_reason: str | None = None, usage: Any = None) -> Any:
        choices = [] if delta is None else [NS(index=0, delta=delta, finish_reason=finish_reason, logprobs=None)]
        return NS(id=self._id, object="chat.completion.chunk", model=self._model, choices=choices, usage=usage)

    def _put(self, item: Any) -> None:
        if not self._closed.is_set():
            if item is not _END and not isinstance(item, BaseException):
                with self._emit_lock:
                    self._last_emit = time.monotonic()
            self._queue.put(item)

    def _on_progress(self) -> None:
        """Emit a content-free liveness chunk at most once per second while real work is held back
        (e.g. a long `` ```hermes `` tool call, native tool call, retry, or concurrency queue wait),
        so Hermes' stale-call watchdog never kills a healthy stream."""
        now = time.monotonic()
        with self._emit_lock:
            if now - self._last_emit < _HEARTBEAT_SECONDS:
                return
            self._last_emit = now
        if not self._closed.is_set():
            self._queue.put(self._chunk(NS(role="assistant", content=None, tool_calls=None,
                                           reasoning_content=None, reasoning=None)))

    def _on_text(self, text: str) -> None:
        if visible := self._filter.feed(text):
            self._put(self._chunk(NS(role="assistant", content=visible, tool_calls=None,
                                     reasoning_content=None, reasoning=None)))
        elif self._filter.held:
            self._on_progress()

    def _on_reasoning(self, text: str) -> None:
        self._put(self._chunk(NS(role="assistant", content=None, tool_calls=None,
                                 reasoning_content=text, reasoning=text)))

    def produce(self) -> None:
        try:
            result, parsed = self._client._run_parsed(self._request, self._names, self._reserved)
            if result.model:
                self._model = result.model
            calls = self._client._tool_calls(parsed.calls, result, self._reserved)
            remainder = self._filter.remainder(parsed.content)
            if remainder is None:
                # Only after a retry: the second reply does not continue the text already shown.
                remainder = ("\n\n" + parsed.content) if parsed.content else ""
            deltas = [NS(index=i, id=c.id, type="function",
                         function=NS(name=c.function.name, arguments=c.function.arguments))
                      for i, c in enumerate(calls)] or None
            finish = self._client._finish_reason(result, bool(calls))
            self._put(self._chunk(NS(role="assistant", content=remainder or None, tool_calls=deltas,
                                     reasoning_content=None, reasoning=None), finish_reason=finish))
            self._put(self._chunk(None, usage=self._client._usage(result)))
        except TurnCancelled:
            pass
        except BaseException as exc:  # noqa: BLE001 - delivered to the consumer
            self._put(exc)
        finally:
            self._request.on_text = self._request.on_reasoning = self._request.on_progress = None
            self._put(_END)


class _LiveStream:
    """An OpenAI-style iterator. Closing or dropping it cancels only this turn."""

    def __init__(self, client: VibeBridgeClient, request: TurnRequest, names: list[str], reserved: set[str],
                 model: str) -> None:
        worker = _StreamProducer(client, request, names, reserved, model)
        self._request = request
        self._queue = worker._queue
        self._closed = worker._closed
        self.response = None  # No underlying HTTP response.
        threading.Thread(target=worker.produce, name="vibe-acp-stream", daemon=True).start()

    def __iter__(self) -> _LiveStream:
        return self

    def __next__(self) -> Any:
        while True:
            if self._closed.is_set():
                raise StopIteration
            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is _END:
                self._closed.set()
                raise StopIteration
            if isinstance(item, BaseException):
                self._closed.set()
                raise item
            return item

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._request.cancel.set()

    def __enter__(self) -> _LiveStream:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # an abandoned stream must not leave its turn running
        if hasattr(self, "_closed"):
            self.close()


class _AsyncStream:
    """Async iterator wrapper over :class:`_LiveStream` for coroutine callers."""

    def __init__(self, stream: _LiveStream) -> None:
        self._stream = stream

    def __aiter__(self) -> _AsyncStream:
        return self

    async def __anext__(self) -> Any:
        def advance() -> tuple[bool, Any]:
            try:
                return True, next(self._stream)
            except StopIteration:
                return False, None

        try:
            present, item = await asyncio.to_thread(advance)
        except asyncio.CancelledError:
            self._stream.close()
            raise
        if not present:
            raise StopAsyncIteration
        return item

    async def aclose(self) -> None:
        self._stream.close()

    async def __aenter__(self) -> _AsyncStream:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()
