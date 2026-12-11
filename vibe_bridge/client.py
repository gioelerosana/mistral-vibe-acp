"""The OpenAI-client facade Hermes talks to: ``client.chat.completions.create(...)``.

Hermes-independent: ``client_base`` (Hermes' ``ACPClient`` when available) is only used for
its constructor conventions, and ``tool_call_factory`` builds Hermes' tool-call objects.
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

from . import config, native
from .pool import POOL, VibePool
from .rpc import AcpError, ConnectionLost
from .transcript import ParsedCall, ParsedReply, StreamFilter, parse_reply, render_request, tool_specs
from .turn import (TurnCancelled, TurnRequest, TurnResult, VibeTurnError, classify_acp_error, close_session,
                   model_entries, model_matches, open_session, run_turn)

logger = logging.getLogger("hermes.mistral_vibe_acp")

PLACEHOLDER_MODEL = "mistral-vibe-acp"
MARKER_BASE_URL = "acp://mistral-vibe"
DEFAULT_TIMEOUT = 900.0
#: Room for Vibe's own system prompt and tool declarations (about 4.7k tokens in Vibe 3.1) in the window.
VIBE_OVERHEAD_TOKENS = 8192
#: Model -> usable context, learned from Vibe. Keyed by resolved model ("" for Vibe's default).
_CONTEXT_SIZES: dict[str, int | None] = {}
RETRY_NOTE = (
    "\n\n<hermes_note>Your previous attempt at this turn contained a ```hermes block that was cut "
    "off or was not valid JSON, so it was discarded. Write the turn again; give each tool call as one "
    "complete block.</hermes_note>"
)
START_TIMEOUT = 60.0


def _seconds(timeout: Any, default: float = DEFAULT_TIMEOUT) -> float:
    if isinstance(timeout, (int, float)) and timeout > 0:
        return float(timeout)
    values = [getattr(timeout, name, None) for name in ("read", "write", "connect", "pool", "timeout")]
    numbers = [float(v) for v in values if isinstance(v, (int, float)) and v > 0]
    return max(numbers) if numbers else default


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
    def close(self) -> None:
        """Cancel this client's in-flight turns. The shared Vibe process stays up for other clients."""
        with self._inflight_lock:
            events = list(self._inflight)
        for event in events:
            event.set()
        self.is_closed = True

    def list_models(self, *, timeout_seconds: float = 30.0) -> list[str]:
        return [row["id"] for row in self.discover_models(timeout_seconds=timeout_seconds)]

    def discover_models(self, *, timeout_seconds: float = 30.0) -> list[dict[str, str]]:
        """The account's models, read from a session's config options (no inference)."""
        deadline = time.monotonic() + timeout_seconds
        with self._lease(timeout_seconds) as conn:
            session = open_session(conn, self.cwd, max(1.0, deadline - time.monotonic()))
            try:
                return model_entries(session)
            finally:
                close_session(conn, str(session["sessionId"]))

    def context_length(self, model: str | None = None, *, timeout_seconds: float = 30.0) -> int | None:
        """Tokens of Hermes conversation that fit ``model`` (Vibe's default when None): the window
        Vibe enforces, less what Vibe's own prompt and tool declarations take. Costs no inference."""
        requested = self._resolve_model(model)
        if requested in _CONTEXT_SIZES:
            return _CONTEXT_SIZES[requested]
        deadline = time.monotonic() + timeout_seconds
        with self._lease(timeout_seconds, requested or None) as conn:
            session = open_session(conn, self.cwd, max(1.0, deadline - time.monotonic()))
            close_session(conn, str(session["sessionId"]))
            size = conn.context_size
        if requested and not model_matches(session, requested):
            _CONTEXT_SIZES[requested] = None  # an unknown model runs as Vibe's default: says nothing
            return None
        if not size:
            return None
        _CONTEXT_SIZES[requested] = max(size - VIBE_OVERHEAD_TOKENS, size // 2)
        return _CONTEXT_SIZES[requested]

    def _resolve_model(self, model: str | None) -> str:
        requested = str(model or "").strip()
        if requested in ("", self.placeholder_model, "mistral-acp", "vibe-acp"):
            return ""
        return config.MODEL_ALIASES.get(requested, requested)

    def auth_status(self, *, timeout_seconds: float = 30.0) -> dict[str, Any]:
        """Vibe's own sign-in report (``_auth/status``): whether a credential is configured. It does
        not prove the credential is still valid; the first request does."""
        with self._lease(timeout_seconds) as conn:
            result = conn.request("_auth/status", {}, timeout=timeout_seconds)
        return result if isinstance(result, dict) else {}

    @property
    def cwd(self) -> str:
        raw = self._cwd or (self._cwd_resolver() if self._cwd_resolver else None) or os.getcwd()
        return str(Path(raw).expanduser().resolve())

    # ── plumbing ─────────────────────────────────────────────
    def _argv(self) -> list[str]:
        return config.resolve_command(self._command, self._args)

    def _lease(self, timeout: float, model: str | None = None):
        argv = self._argv()
        env = config.child_env(self._env_factory())
        if model:
            # Vibe's ACP model switch (session/set_config_option) saves the pick as the user's default
            # model in ~/.vibe/config.toml. Instead, the child is launched with the model through Vibe's
            # environment config layer, which is never written; each model gets its own warm process.
            env["VIBE_ACTIVE_MODEL"] = model
        self._pool.idle_seconds = config.env_float(config.IDLE_ENV, self._pool.idle_seconds)
        self._pool.max_processes = int(config.env_float(config.MAX_PROCESSES_ENV, self._pool.max_processes))
        return self._pool.lease(argv, env, cwd=str(Path.home()), timeout=min(timeout, START_TIMEOUT),
                                warm=config.env_flag(config.WARM_ENV, True))

    def _run(self, request: TurnRequest) -> TurnResult:
        with self._inflight_lock:
            self._inflight.add(request.cancel)
        try:
            with self._lease(max(1.0, request.deadline - time.monotonic()), request.model) as conn:
                try:
                    return run_turn(conn, request)
                except TimeoutError:
                    # A wedged child must not poison the next request: start a fresh one.
                    if not request.cancel.is_set():
                        self._pool.discard(conn)
                    raise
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
            with self._inflight_lock:
                self._inflight.discard(request.cancel)

    def _explain_model(self, request: TurnRequest, error: VibeTurnError) -> VibeTurnError:
        """After a failure with an explicit model, check (on the default-model process) whether the
        account offers that model at all: Vibe silently falls back to its default for an unknown one."""
        if not request.model or error.status_code == 404 or request.cancel.is_set():
            return error
        try:
            rows = self.discover_models(timeout_seconds=min(30.0, max(5.0, request.deadline - time.monotonic())))
        except Exception:  # noqa: BLE001 - keep the original error
            return error
        ids = [row["id"] for row in rows]
        targets = {row["note"].removeprefix("→ ").strip() for row in rows if row.get("note")}
        if not ids or request.model in ids or request.model in targets:
            return error
        return VibeTurnError(
            f"Model not found: Mistral Vibe does not offer model {request.model!r} for this account "
            f"(available: {', '.join(ids)}).", status_code=404, retryable=False)

    def _create_chat_completion(self, *, model: str | None = None, messages: list[Any] | None = None,
                                tools: list[Any] | None = None, tool_choice: Any = None, timeout: Any = None,
                                stream: bool = False, **kwargs: Any) -> Any:
        requested = self._resolve_model(model)
        specs = tool_specs(tools)
        rendered = render_request(messages, tools, tool_choice)
        reserved = {str(getattr(c, "id", None) or (c.get("id") if isinstance(c, dict) else ""))
                    for m in messages or () for c in ((m.get("tool_calls") if isinstance(m, dict)
                                                       else getattr(m, "tool_calls", None)) or ())}
        schemas = {spec["name"]: spec["parameters"] for spec in specs}
        request = TurnRequest(
            cwd=self.cwd, prompt=rendered.blocks(), deadline=time.monotonic() + _seconds(timeout),
            model=requested or None,
            translate=(lambda name, raw: native.translate(name, raw, schemas)) if schemas else None,
        )
        names = [spec["name"] for spec in specs]
        if stream:
            return _LiveStream(self, request, names, reserved, requested or self.placeholder_model)
        result, parsed = self._run_parsed(request, names, reserved)
        return self._completion(result, parsed, reserved, requested)

    def _run_parsed(self, request: TurnRequest, names: list[str], reserved: set[str]):
        """Run the turn and parse it. A reply whose only tool call was cut off or malformed is run once
        more, with a note, rather than handed to Hermes as a final answer that lost its call."""
        result = self._run(request)
        parsed = parse_reply(result.text, names, reserved)
        if parsed.malformed and not parsed.calls and not result.native_calls:
            logger.warning("Vibe reply had a malformed tool call block; asking the model once more")
            retry = replace(request, prompt=_with_note(request.prompt, RETRY_NOTE), on_text=None,
                            on_reasoning=None)
            result = self._run(retry)
            parsed = parse_reply(result.text, names, reserved)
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
        if result.stop_reason in ("max_tokens", "max_turn_requests"):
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
        reasoning = result.reasoning or None
        message = NS(role="assistant", content=parsed.content or None, tool_calls=calls or None,
                     reasoning=reasoning, reasoning_content=reasoning, reasoning_details=None)
        return NS(id=f"vibe-{int(time.time() * 1000)}", object="chat.completion",
                  model=result.model or requested or self.placeholder_model,
                  choices=[NS(index=0, message=message, finish_reason=self._finish_reason(result, bool(calls)))],
                  usage=self._usage(result))


_END = object()


class _LiveStream:
    """OpenAI-style chunk iterator fed live from the Vibe turn. ``close()`` (from any thread)
    cancels the turn; the shared Vibe process keeps running."""

    def __init__(self, client: VibeBridgeClient, request: TurnRequest, names: list[str], reserved: set[str],
                 model: str) -> None:
        self._client, self._request, self._names, self._reserved = client, request, names, reserved
        self._model = model
        self._queue: queue.Queue[Any] = queue.Queue()
        self._closed = threading.Event()
        self._filter = StreamFilter(hold_json=bool(names))
        self._id = f"vibe-{int(time.time() * 1000)}"
        request.on_text = self._on_text
        request.on_reasoning = self._on_reasoning
        self.response = None  # Hermes looks for an underlying HTTP response; there is none
        self._thread = threading.Thread(target=self._produce, name="vibe-acp-stream", daemon=True)
        self._thread.start()

    # producer side
    def _chunk(self, delta: Any, finish_reason: str | None = None, usage: Any = None) -> Any:
        choices = [] if delta is None else [NS(index=0, delta=delta, finish_reason=finish_reason, logprobs=None)]
        return NS(id=self._id, object="chat.completion.chunk", model=self._model, choices=choices, usage=usage)

    def _put(self, item: Any) -> None:
        if not self._closed.is_set():
            self._queue.put(item)

    def _on_text(self, text: str) -> None:
        if visible := self._filter.feed(text):
            self._put(self._chunk(NS(role="assistant", content=visible, tool_calls=None,
                                     reasoning_content=None, reasoning=None)))

    def _on_reasoning(self, text: str) -> None:
        self._put(self._chunk(NS(role="assistant", content=None, tool_calls=None,
                                 reasoning_content=text, reasoning=text)))

    def _produce(self) -> None:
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
            self._put(_END)

    # consumer side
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
        try:
            self._request.cancel.set()
        except Exception:  # noqa: BLE001
            pass
