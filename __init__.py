"""Hermes Agent model provider: Mistral Vibe over the Agent Client Protocol (ACP).

Hermes owns the conversation, the tools and their execution; a local, signed-in
``vibe-acp`` process is used as the model. See README.md.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

# Resolve eagerly at module import: plugin re-discovery or frozen temp-copy cleanup can evict this
# package from sys.modules, making lazy relative imports inside methods fail later.
from .vibe_bridge import config as _config
from .vibe_bridge.client import MARKER_BASE_URL, NS as _NS, PLACEHOLDER_MODEL, VibeBridgeClient

try:
    from openai.types.chat.chat_completion_message_tool_call import (
        ChatCompletionMessageToolCall as _OpenAIToolCall,
        Function as _OpenAIFunction,
    )
except Exception:  # noqa: BLE001
    _OpenAIToolCall = None
    _OpenAIFunction = None

logger = logging.getLogger("hermes.mistral_vibe_acp")

PROVIDER_NAME = "mistral-vibe-acp"
_MODEL_CACHE_SECONDS = 600.0

# Core checks `process_command` with a PATH-only `shutil.which` before asking this plugin, so a
# `vibe-acp` found only in uv's tool dir or an install prefix is handed over as its absolute path.
try:
    _resolved_binary: str | None = _config.resolve_command()[0]
except FileNotFoundError:
    _resolved_binary = None
_process_command = "vibe-acp" if _resolved_binary is None or shutil.which("vibe-acp") else _resolved_binary


def _hermes_cwd() -> str:
    try:
        from agent.runtime_cwd import resolve_agent_cwd

        return str(resolve_agent_cwd())
    except Exception:  # noqa: BLE001
        return os.getcwd()


def _hermes_tool_call(*, call_id: str, name: str, arguments: str) -> Any:
    """The OpenAI SDK's tool-call type, as Hermes' own ACP clients return it."""
    if _OpenAIToolCall is not None and _OpenAIFunction is not None:
        return _OpenAIToolCall(id=call_id, call_id=call_id, response_item_id=None, type="function",
                               function=_OpenAIFunction(name=name, arguments=arguments))
    return _NS(id=call_id, call_id=call_id, response_item_id=None, type="function",
               function=_NS(name=name, arguments=arguments))


class MistralVibeACPClient(VibeBridgeClient):
    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("cwd_resolver", _hermes_cwd)
        kwargs.setdefault("tool_call_factory", _hermes_tool_call)
        super().__init__(**kwargs)


def _setup_reasoning_efforts(model: str) -> tuple[str, ...] | None:
    """The thinking levels Vibe offers for ``model``, in Hermes' names, for ``hermes model``'s picker."""
    try:
        facts = MistralVibeACPClient().model_facts(model or None, timeout_seconds=30.0)
    except Exception:  # noqa: BLE001 - the generic ladder
        return None
    if facts is None:
        return None
    return tuple("none" if level == "off" else level for level in facts.levels)


def classify_api_error(error: BaseException, **_: Any) -> dict[str, Any] | None:
    """Map bridge exceptions to Hermes' retry/fallback taxonomy.

    Matched by class name because Hermes' plugin loader can import the plugin as a package or
    re-import a copy under another module name.
    """
    kind = type(error).__name__
    # Hermes' stale-call watchdog cancels hung calls via Client.cancel(), which raises TurnCancelled
    # (or SlotCapacityCancelled when queued behind max_concurrent): classify as timeout, not unknown.
    if kind in ("TurnCancelled", "SlotCapacityCancelled"):
        return {"reason": "timeout"}
    if kind == "VibeStalled":
        return {"reason": "timeout", "retryable": True}
    if kind in ("VibeCommandMissing", "VibeVersionTooOld"):
        return {
            "reason": "auth_permanent",
            "retryable": False,
            "should_fallback": True,
            "error_context": {"display_message": str(error)},
        }
    if kind == "VibeTurnError":
        status = getattr(error, "status_code", None)
        if status == 401:
            return {
                "reason": "auth",
                "retryable": False,
                "should_fallback": True,
                "error_context": {"display_message": str(error)},
            }
        if status == 404:
            return {"reason": "model_not_found", "retryable": False, "should_fallback": True}
        if status == 429:
            return {"reason": "rate_limit", "retryable": True, "should_fallback": True}
        if status == 400:
            if getattr(error, "context_overflow", False):
                return {"reason": "context_length", "retryable": False, "should_fallback": False}
            return {"reason": "format_error", "retryable": False, "should_fallback": True}
        if status == 503:
            return {"reason": "server_error", "retryable": True}
    if isinstance(error, ValueError) and "tool_choice" in str(error):
        return {"reason": "format_error", "retryable": False, "should_fallback": True}
    return None


class MistralVibeACPProfile(ProviderProfile):
    """``auth_type="external_process"``: Vibe keeps its own sign-in; Hermes stores no credential."""

    _models_lock = threading.Lock()
    _models_cache: tuple[float, Any, list[dict[str, str]]] | None = None

    def create_client(self, **client_kwargs: Any) -> Any:
        return MistralVibeACPClient(**client_kwargs)

    def missing_command_hint(self) -> str:
        return _config.INSTALL_HINT

    def build_api_kwargs_extras(self, *, reasoning_config: dict | None = None,
                                **context: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        """Hermes' reasoning setting (``agent.reasoning_effort``, ``/reasoning``, per-model overrides)
        as ``reasoning_effort`` for the client. Unset leaves the level in your Vibe config."""
        if not isinstance(reasoning_config, dict):
            return {}, {}
        if reasoning_config.get("enabled") is False:
            return {}, {"reasoning_effort": "none"}
        effort = str(reasoning_config.get("effort") or "").strip()
        return ({}, {"reasoning_effort": effort}) if effort else ({}, {})

    def setup_status(self, **kwargs: Any) -> dict[str, Any] | None:
        try:
            argv = _config.resolve_command()
        except FileNotFoundError as exc:
            return {"available": False, "logged_in": False, "plan": "", "detail": str(exc), "login_command": []}
        login = [argv[0], "--setup"]
        try:
            report = MistralVibeACPClient().auth_status(timeout_seconds=float(kwargs.get("timeout", 30.0)))
        except _config.VibeVersionTooOld as exc:
            return {"available": False, "logged_in": False, "plan": "", "detail": str(exc), "login_command": []}
        except Exception as exc:  # noqa: BLE001
            return {"available": True, "logged_in": False, "plan": "",
                    "detail": f"Could not ask Mistral Vibe for its sign-in state: {exc}", "login_command": login}
        logged_in = bool(report.get("authenticated"))
        detail = (f"Mistral Vibe is signed in ({report.get('authState') or 'configured'})." if logged_in
                  else f"Mistral Vibe is not signed in. {_config.LOGIN_HINT}")
        if report.get("configError"):
            detail += f" Vibe config error: {report['configError']}"
        return {"available": True, "logged_in": logged_in, "plan": "", "detail": detail, "login_command": login}

    def discover_models(self, **kwargs: Any) -> list[dict[str, str]] | None:
        client = MistralVibeACPClient()
        fingerprint = client.configuration_fingerprint()
        with self._models_lock:
            cached = type(self)._models_cache
            if cached is not None and cached[1] == fingerprint and time.monotonic() - cached[0] < _MODEL_CACHE_SECONDS:
                return [dict(row) for row in cached[2]]
        try:
            rows = client.discover_models(timeout_seconds=float(kwargs.get("timeout", 30.0)))
        except Exception as exc:  # noqa: BLE001 - fall back to fallback_models
            logger.debug("Mistral Vibe model discovery failed: %s", exc)
            return None
        if rows:
            with self._models_lock:
                type(self)._models_cache = (time.monotonic(), fingerprint, [dict(row) for row in rows])
        return rows or None

    def get_model_context_length(self, model: str) -> int | None:
        """The window Vibe enforces for ``model`` (from the session it opens; no inference).

        Hermes asks for it when it sets up an agent, just before the first request: a process that
        was stopped for being idle is started again in the background then.
        """
        try:
            client = MistralVibeACPClient()
            client.prewarm(model or None)
            return client.context_length(model or None, timeout_seconds=30.0)
        except Exception as exc:  # noqa: BLE001 - Hermes falls back to its own default
            logger.debug("Mistral Vibe context length for %r unavailable: %s", model, exc)
            return None

    def fetch_models(self, *, api_key: str | None = None, base_url: str | None = None,
                     timeout: float = 8.0) -> list[str] | None:
        rows = self.discover_models(timeout=timeout)
        return [row["id"] for row in rows] if rows else None


profile = MistralVibeACPProfile(
    name=PROVIDER_NAME,
    aliases=("mistral-vibe",),
    api_mode="chat_completions",
    display_name="Mistral Vibe (ACP)",
    description="Your signed-in Mistral Vibe CLI as the model, over ACP; Hermes runs the tools",
    signup_url="https://mistral.ai/products/vibe",
    env_vars=(),
    base_url=MARKER_BASE_URL,
    auth_type="external_process",
    process_command=_process_command,
    process_args=(),
    process_command_env_vars=(_config.COMMAND_ENV,),
    process_args_env_var=_config.ARGS_ENV,
    login_args=("--setup",),
    supports_health_check=False,
    supports_vision=True,
    supports_streaming=True,
    fallback_models=_config.FALLBACK_MODELS,
    model_aliases=dict(_config.MODEL_ALIASES),
    setup_reasoning_efforts=_setup_reasoning_efforts,
    classify_api_error=classify_api_error,
)
register_provider(profile)

if _resolved_binary is None:
    logger.warning("Mistral Vibe (ACP): `vibe-acp` was not found. %s", _config.INSTALL_HINT)

__all__ = [
    "MistralVibeACPClient",
    "MistralVibeACPProfile",
    "PLACEHOLDER_MODEL",
    "PROVIDER_NAME",
    "classify_api_error",
]
