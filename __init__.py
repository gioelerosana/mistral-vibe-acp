"""Hermes Agent model provider: Mistral Vibe over the Agent Client Protocol (ACP).

Hermes owns the conversation, the tools and their execution; a local, signed-in
``vibe-acp`` process is used as the model. See README.md.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

from .vibe_bridge import config as _config
from .vibe_bridge.client import MARKER_BASE_URL, PLACEHOLDER_MODEL, VibeBridgeClient

logger = logging.getLogger("hermes.mistral_vibe_acp")

PROVIDER_NAME = "mistral-vibe-acp"
_MODEL_CACHE_SECONDS = 600.0


def _hermes_cwd() -> str:
    try:
        from agent.runtime_cwd import resolve_agent_cwd

        return str(resolve_agent_cwd())
    except Exception:  # noqa: BLE001
        import os

        return os.getcwd()


def _hermes_tool_call(*, call_id: str, name: str, arguments: str) -> Any:
    """The OpenAI SDK's tool-call type, as Hermes' own ACP clients return it."""
    try:
        from openai.types.chat.chat_completion_message_tool_call import ChatCompletionMessageToolCall, Function

        return ChatCompletionMessageToolCall(id=call_id, call_id=call_id, response_item_id=None, type="function",
                                             function=Function(name=name, arguments=arguments))
    except Exception:  # noqa: BLE001
        from types import SimpleNamespace as NS

        return NS(id=call_id, call_id=call_id, response_item_id=None, type="function",
                  function=NS(name=name, arguments=arguments))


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


class MistralVibeACPProfile(ProviderProfile):
    """``auth_type="external_process"``: Vibe keeps its own sign-in; Hermes stores no credential."""

    _models_lock = threading.Lock()
    _models_cache: tuple[float, Any, list[dict[str, str]]] | None = None

    def create_client(self, **client_kwargs: Any) -> Any:
        return MistralVibeACPClient(**client_kwargs)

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


register_provider(MistralVibeACPProfile(
    name=PROVIDER_NAME,
    aliases=("mistral-vibe",),
    api_mode="chat_completions",
    display_name="Mistral Vibe (ACP)",
    description="Your signed-in Mistral Vibe CLI as the model, over ACP; Hermes runs the tools",
    signup_url="https://mistral.ai/products/vibe",
    env_vars=(),
    base_url=MARKER_BASE_URL,
    auth_type="external_process",
    process_command="vibe-acp",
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
))

__all__ = ["MistralVibeACPClient", "MistralVibeACPProfile", "PLACEHOLDER_MODEL", "PROVIDER_NAME"]
