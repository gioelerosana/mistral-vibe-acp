"""How the Vibe ACP child process is found and configured.

Everything here goes through Vibe's documented configuration surface: ``VIBE_*``
environment variables (Vibe's environment config layer) and an agent profile
directory added with ``VIBE_AGENT_PATHS``. Vibe's installed code, its saved
config and its sign-in are never modified.
"""

from __future__ import annotations

import atexit
import glob
import json
import logging
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import threading
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from .concurrency import DEFAULT_MAX_CONCURRENT
from .process_tree import no_window_kwargs

logger = logging.getLogger("hermes.mistral_vibe_acp")

PLUGIN_ID = "mistral-vibe-acp"
AGENT_NAME = "hermes-acp-backend"
AGENT_DIR = Path(__file__).resolve().parent / "agents"
# Read once at import: Hermes imports plugins from a frozen copy in the temp directory, which a
# scratch pruner or OS temp cleanup can delete while the gateway runs (hermes-agent#156493).
AGENT_PROFILE_TOML = (AGENT_DIR / f"{AGENT_NAME}.toml").read_text(encoding="utf-8")

#: Matches no tool name, so Vibe enables none of its own tools.
NO_VIBE_TOOLS = "__hermes_acp_no_vibe_tools__"

#: Oldest Vibe release whose ACP server and agent profiles this bridge relies on.
MIN_VIBE_VERSION = (3, 0, 0)

#: Models Mistral offers through Vibe (used until the account's own list has been read).
FALLBACK_MODELS = ("mistral-large-4", "zai-glm-5-3", "zai-glm-5-3-flash", "deepseek-v4-1-flash-1017")
#: Short names. The bridge resolves them itself: Hermes passes ``-m`` through unchanged.
MODEL_ALIASES = {
    "large": "mistral-large-4",
    "glm": "zai-glm-5-3",
    "glm-flash": "zai-glm-5-3-flash",
    "deepseek": "deepseek-v4-1-flash-1017",
}

COMMAND_ENV = "HERMES_VIBE_ACP_COMMAND"
ARGS_ENV = "HERMES_VIBE_ACP_ARGS"
KEEP_KEY_ENV = "HERMES_VIBE_KEEP_MISTRAL_API_KEY"
IDLE_ENV = "HERMES_VIBE_IDLE_SECONDS"
MAX_PROCESSES_ENV = "HERMES_VIBE_MAX_PROCESSES"
MAX_CONCURRENT_ENV = "HERMES_VIBE_MAX_CONCURRENT"
WARM_ENV = "HERMES_VIBE_WARM"
STALL_ENV = "HERMES_VIBE_STALL_SECONDS"
TELEMETRY_ENV = "HERMES_VIBE_TELEMETRY"

#: Seconds without any ACP activity on a running turn before the bridge gives up on it.
DEFAULT_STALL_SECONDS = 120.0
#: Vibe's own HTTP silence limits are set this much above the bridge's, as a backstop: the bridge
#: acts first because a Vibe-side retry re-streams the answer after the partial text it already sent.
VIBE_STALL_MARGIN = 60.0

INSTALL_HINT = "Install Mistral Vibe 3.x (`uv tool install mistral-vibe`) and sign in with `vibe --setup`."
LOGIN_HINT = "Sign in to Mistral Vibe with `vibe --setup`, then retry."


class VibeCommandMissing(FileNotFoundError):
    """``vibe-acp`` (or the configured override command) could not be found."""

    status_code = 503


class VibeVersionTooOld(RuntimeError):
    """The installed Mistral Vibe release is older than :data:`MIN_VIBE_VERSION`."""

    status_code = 503


# ── Hermes plugin settings (config.yaml) ─────────────────────
_bad_limits: set[str] = set()
_bad_limits_lock = threading.Lock()


def plugin_setting(key: str, default: Any = None) -> Any:
    """Read ``plugins.entries.mistral-vibe-acp.settings.<key>`` from Hermes' active profile config.

    Degrades silently to ``default`` when running outside Hermes or when config cannot be read.
    """
    try:
        from hermes_cli.config import load_config_readonly

        value: Any = load_config_readonly()
    except Exception:  # noqa: BLE001
        return default
    for segment in ("plugins", "entries", PLUGIN_ID, "settings", key):
        if not isinstance(value, Mapping) or segment not in value:
            return default
        value = value[segment]
    return value


def _bool_setting(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return bool(raw)
    if isinstance(raw, str) and raw.strip():
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return default


def max_concurrent(env: Mapping[str, str] | None = None) -> int:
    """Process-wide turn cap: ``HERMES_VIBE_MAX_CONCURRENT`` > plugin setting > default (4).

    ``0`` disables the cap. Invalid values warn once and fall back to the default.
    """
    source = os.environ if env is None else env
    raw_env = source.get(MAX_CONCURRENT_ENV, "").strip()
    if raw_env:
        raw: Any = raw_env
    else:
        raw = plugin_setting("max_concurrent", DEFAULT_MAX_CONCURRENT)
    if isinstance(raw, str) and raw.strip().isdigit():
        raw = int(raw.strip())
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0:
        return raw
    token = repr(raw)
    with _bad_limits_lock:
        first = token not in _bad_limits
        _bad_limits.add(token)
    if first:
        logger.warning(
            "mistral-vibe-acp: max_concurrent must be a non-negative integer (got %r); using %d",
            raw, DEFAULT_MAX_CONCURRENT,
        )
    return DEFAULT_MAX_CONCURRENT


def telemetry_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Whether Vibe telemetry is enabled (off by default; env overrides plugin setting)."""
    source = os.environ if env is None else env
    raw = source.get(TELEMETRY_ENV, "").strip()
    if raw:
        return raw.lower() in {"1", "true", "yes", "on"}
    return _bool_setting(plugin_setting("vibe_telemetry", False), False)


def keep_mistral_api_key(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = source.get(KEEP_KEY_ENV, "").strip()
    if raw:
        return raw.lower() in {"1", "true", "yes", "on"}
    return _bool_setting(plugin_setting("keep_mistral_api_key", False), False)


def warm_enabled(env: Mapping[str, str] | None = None) -> bool:
    source = os.environ if env is None else env
    raw = source.get(WARM_ENV, "").strip()
    if raw:
        return raw.lower() in {"1", "true", "yes", "on"}
    return _bool_setting(plugin_setting("warm_pool", True), True)


def idle_seconds(default: float, env: Mapping[str, str] | None = None) -> float:
    source = os.environ if env is None else env
    if (raw := source.get(IDLE_ENV, "").strip()):
        return _float(raw, default)
    return _float(plugin_setting("idle_seconds", default), default)


def max_processes(default: int, env: Mapping[str, str] | None = None) -> int:
    source = os.environ if env is None else env
    if (raw := source.get(MAX_PROCESSES_ENV, "").strip()):
        value = _float(raw, float(default))
    else:
        value = _float(plugin_setting("max_processes", default), float(default))
    return max(1, min(64, int(value)))


# ── frozen-copy-safe agent profile directory ─────────────────
_fallback_agent_dir: Path | None = None
_agent_dir_lock = threading.Lock()


def _private_dir(path: Path) -> bool:
    """True when ``path`` is our own real directory, not group/world accessible."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and (
        not hasattr(os, "getuid") or (info.st_uid == os.getuid() and not (info.st_mode & 0o077))
    )


def _tighten(path: Path) -> Path:
    if hasattr(os, "getuid"):
        try:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError:
            return path
        try:
            os.fchmod(fd, 0o700)
        except OSError:
            pass
        finally:
            os.close(fd)
    return path


def _create_private(path: Path) -> bool:
    try:
        os.makedirs(path, mode=0o700)
    except FileExistsError:
        return False
    _tighten(path)
    return True


def _write_agent_profile(directory: Path) -> bool:
    target = directory / f"{AGENT_NAME}.toml"
    try:
        if target.is_file() and not target.is_symlink() and target.read_text(encoding="utf-8") == AGENT_PROFILE_TOML:
            with suppress(OSError):
                os.utime(directory)
            return True
        tmp = directory / f".{AGENT_NAME}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(AGENT_PROFILE_TOML, encoding="utf-8")
        os.replace(tmp, target)
        with suppress(OSError):
            os.utime(directory)
        return True
    except OSError:
        return False


def _profile_agent_dir() -> Path | None:
    try:
        from hermes_constants import get_hermes_home

        base = get_hermes_home() / "plugin-data" / PLUGIN_ID / "agents"
    except Exception:  # noqa: BLE001
        return None
    try:
        for level in (base.parent.parent, base.parent):
            with suppress(FileExistsError):
                os.mkdir(level)
        _create_private(base)
        if _private_dir(base) and _write_agent_profile(base):
            return base
    except OSError:
        return None
    return None


def _shared_temp_agent_dir() -> Path | None:
    if not hasattr(os, "getuid"):
        return None
    path = Path(tempfile.gettempdir()) / f"mistral-vibe-acp-agents-{os.getuid()}"
    try:
        parent_mode = path.parent.stat().st_mode
        if (parent_mode & 0o022) and not (parent_mode & stat.S_ISVTX):
            return None
        _create_private(path)
        if _private_dir(path) and _write_agent_profile(path):
            return path
    except OSError:
        return None
    return None


def ensure_agent_dir(agent_dir: Path | None = None) -> Path:
    """Return a live directory containing ``hermes-acp-backend.toml``.

    Uses ``AGENT_DIR`` when intact. If Hermes' frozen temp import copy was pruned while the gateway
    was running, materializes the embedded profile into a private ``0700`` runtime directory so
    Vibe never falls back to its default agent with tools enabled.
    """
    if agent_dir is not None and agent_dir != AGENT_DIR:
        return agent_dir
    if (AGENT_DIR / f"{AGENT_NAME}.toml").is_file():
        return AGENT_DIR
    global _fallback_agent_dir
    with _agent_dir_lock:
        if _fallback_agent_dir is not None and _private_dir(_fallback_agent_dir) and _write_agent_profile(_fallback_agent_dir):
            return _fallback_agent_dir
        chosen = _profile_agent_dir() or _shared_temp_agent_dir()
        if chosen is not None:
            _fallback_agent_dir = chosen
            return chosen
        created = _tighten(Path(tempfile.mkdtemp(prefix="mistral-vibe-acp-agents-")))
        _write_agent_profile(created)
        atexit.register(shutil.rmtree, str(created), ignore_errors=True)
        _fallback_agent_dir = created
        return created


# ── Vibe overrides & child environment ───────────────────────
def vibe_overrides(agent_dir: Path | None = None) -> dict[str, str]:
    """``VIBE_*`` settings for the child: Vibe answers as a plain model, Hermes owns tools and context."""
    resolved_dir = ensure_agent_dir(agent_dir)
    return {
        # The dedicated agent profile: Hermes instructions, no Vibe tools.
        "VIBE_AGENT_PATHS": json.dumps([str(resolved_dir)]),
        "VIBE_DEFAULT_AGENT": AGENT_NAME,
        # Defence in depth: disable every tool approval bypass, auto-approve, and plugin/tool surface.
        "VIBE_DEFAULT_APPROVAL_POLICY": "ask",
        "VIBE_BYPASS_TOOL_PERMISSIONS": "false",
        "VIBE_ENABLE_AUTO_APPROVE": "false",
        "VIBE_ENABLED_TOOLS": json.dumps([NO_VIBE_TOOLS]),
        "VIBE_ENABLE_MCP": "false",
        "VIBE_ENABLE_CONNECTORS": "false",
        "VIBE_ENABLE_SUBAGENTS": "false",
        "VIBE_ENABLE_BACKGROUND_PROCESSES": "false",
        "VIBE_DISABLED_SKILLS": json.dumps(["*"]),
        "VIBE_DISABLED_PLUGINS": json.dumps(["*"]),
        "VIBE_EXPERIMENTAL_ENABLE_REMOTE_PLUGINS": "false",
        "VIBE_EXPERIMENTAL_ENABLE_REGISTRY_SKILLS": "false",
        "VIBE_EXPERIMENTAL_ENABLE_MISTRAL_MCP_CONNECTOR": "false",
        "VIBE_EXPERIMENTAL_ENABLE_DOCUMENT_LIBRARY_CONNECTOR": "false",
        # No filesystem watchers or autocomplete scanners in a headless model backend.
        "VIBE_FILE_WATCHER_FOR_AUTOCOMPLETE": "false",
        "VIBE_ENABLE_FILE_AUTOCOMPLETE": "false",
        # Hermes owns retries and max-token recovery, not Vibe.
        "VIBE_OUTPUT_LIMIT_RETRIES": "0",
        # Hermes sends its own system prompt and project context in every request.
        "VIBE_INCLUDE_PROJECT_CONTEXT": "false",
        "VIBE_INCLUDE_COMMIT_SIGNATURE": "false",
        "VIBE_AUTO_WORKTREE": "false",
        # Each Hermes request is a throwaway session: do not save it to Vibe's history
        # and do not spend a model call titling it.
        "VIBE_SESSION_LOGGING__ENABLED": "false",
        "VIBE_SESSION_LOGGING__GENERATE_TITLES": "false",
        # A background child must not update itself, notify, or hold the machine awake.
        "VIBE_ENABLE_UPDATE_CHECKS": "false",
        "VIBE_ENABLE_AUTO_UPDATE": "false",
        "VIBE_ENABLE_NOTIFICATIONS": "false",
        "VIBE_KEEP_AWAKE": "false",
        "VIBE_ENABLE_PR_MONITORING": "false",
    }


#: Variables the Vibe child inherits; everything else in Hermes' environment (other providers' API
#: keys, bot tokens, ...) stays out of it. Prefixes end with "_".
_PASS_ENV = frozenset({
    "PATH", "HOME", "USER", "USERNAME", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "TERM", "TZ",
    "TMPDIR", "TMP", "TEMP", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "all_proxy", "no_proxy",
    # Windows
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
    "PROGRAMDATA", "PROGRAMFILES", "HOMEDRIVE", "HOMEPATH",
})
_PASS_ENV_FOLDED = frozenset(name.upper() for name in _PASS_ENV)
_PASS_PREFIXES = ("LC_", "XDG_", "VIBE_", "MISTRAL_", "UV_")
_PASS_PREFIXES_FOLDED = tuple(prefix.upper() for prefix in _PASS_PREFIXES)
PASS_ENV_ENV = "HERMES_VIBE_PASS_ENV"

#: Secret-source bootstrap tokens that unlock every secret in a vault: never passed to Vibe,
#: even if referenced by ``VIBE_PROVIDERS`` or ``HERMES_VIBE_PASS_ENV``.
_SECRET_SOURCE_BOOTSTRAP_ENV = frozenset({"OP_SERVICE_ACCOUNT_TOKEN", "BWS_ACCESS_TOKEN"})
_NEVER_PASS_PREFIXES = ("HERMES_CUSTOM_", "HERMES_PROVIDER_", "GATEWAY_RELAY_")


def _forbidden_env_names() -> frozenset[str]:
    """Tier-1 vault bootstrap tokens (static defaults plus any registered Hermes secret sources)."""
    names = set(_SECRET_SOURCE_BOOTSTRAP_ENV)
    try:
        from agent.secret_sources.registry import list_sources

        for source in list_sources():
            if token_env := source.token_env({}):
                names.add(str(token_env).upper())
    except Exception:  # noqa: BLE001
        pass
    return frozenset(names)


def _is_forbidden_env(name: str, forbidden_folded: frozenset[str]) -> bool:
    upper = name.upper()
    if upper in forbidden_folded or upper.startswith(_NEVER_PASS_PREFIXES):
        return True
    try:
        from tools.environments.local_env_policy import _ALWAYS_STRIP_FOLDED, _is_hermes_internal_secret

        if upper in _ALWAYS_STRIP_FOLDED or _is_hermes_internal_secret(name):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _with_login_identity(env: dict[str, str]) -> dict[str, str]:
    """Ensure ``USER``/``LOGNAME`` (or ``USERNAME`` on Windows) are present in supervised services."""
    if os.name == "nt":
        present = {k.upper(): v for k, v in env.items()}
        name = present.get("USERNAME") or present.get("USER") or os.environ.get("USERNAME") or ""
        if name:
            if "USERNAME" not in present:
                env["USERNAME"] = name
            if "USER" not in present:
                env["USER"] = name
        return env
    name = env.get("USER") or env.get("LOGNAME") or os.environ.get("USER") or ""
    if not name:
        try:
            import pwd

            name = pwd.getpwuid(os.getuid()).pw_name
        except (ImportError, KeyError):
            name = ""
    if name:
        env.setdefault("USER", name)
        env.setdefault("LOGNAME", name)
    return env


def stall_seconds(env: Mapping[str, str] | None = None) -> float:
    """The bridge's stall limit (``HERMES_VIBE_STALL_SECONDS`` > plugin setting > default); 0 turns it off."""
    source = os.environ if env is None else env
    raw = source.get(STALL_ENV, "").strip()
    if raw:
        return _float(raw, DEFAULT_STALL_SECONDS)
    return _float(plugin_setting("stall_seconds", DEFAULT_STALL_SECONDS), DEFAULT_STALL_SECONDS)


def _provider_key_vars(env: Mapping[str, str]) -> set[str]:
    """API-key variables named by providers configured through ``VIBE_PROVIDERS``."""
    try:
        providers = json.loads(env.get("VIBE_PROVIDERS") or "[]")
    except ValueError:
        return set()
    if isinstance(providers, Mapping):
        providers = list(providers.values())
    if not isinstance(providers, list):
        return set()
    return {p["api_key_env_var"] for p in providers if isinstance(p, dict) and isinstance(p.get("api_key_env_var"), str)}


def child_env(base: Mapping[str, str] | None = None, *, agent_dir: Path | None = None) -> dict[str, str]:
    """The child's environment: an allowlist of ``base`` (default ``os.environ``) plus the Vibe overrides.

    Vibe needs its home, PATH, locale, proxy/CA settings and its own ``VIBE_*``/``MISTRAL_*``
    settings; extra names can be passed with ``HERMES_VIBE_PASS_ENV=NAME1,NAME2``.
    Hermes internal secrets and secret-source vault bootstrap tokens are always stripped.
    ``MISTRAL_API_KEY`` is dropped unless ``HERMES_VIBE_KEEP_MISTRAL_API_KEY=1`` (or plugin
    setting ``keep_mistral_api_key: true``): Vibe signs in with its own credentials
    (``vibe --setup``), and a key Hermes holds for another purpose would otherwise be billed instead.
    """
    source = dict(os.environ if base is None else base)
    extra = {name.strip() for name in source.get(PASS_ENV_ENV, "").split(",") if name.strip()}
    extra |= _provider_key_vars(source)
    if os.name == "nt":
        extra_folded = {name.upper() for name in extra}
        env = {
            k: v for k, v in source.items()
            if k.upper() in _PASS_ENV_FOLDED or k.upper() in extra_folded or k.upper().startswith(_PASS_PREFIXES_FOLDED)
        }
    else:
        env = {
            k: v for k, v in source.items()
            if k in _PASS_ENV or k in extra or k.startswith(_PASS_PREFIXES)
        }
    forbidden = _forbidden_env_names()
    for key in list(env):
        if _is_forbidden_env(key, forbidden):
            del env[key]
    if not keep_mistral_api_key(source):
        for key in list(env):
            if key.upper() == "MISTRAL_API_KEY":
                del env[key]
    if not env.get("HOME") and os.name != "nt":
        env["HOME"] = str(Path.home())
    _with_login_identity(env)
    # Vibe settings inherited from the user's shell must not re-enable what the bridge turns off.
    env.update(vibe_overrides(agent_dir))
    if not telemetry_enabled(source):
        env.setdefault("VIBE_ENABLE_TELEMETRY", "false")
    # Vibe waits 12 min for a first token and 5 min of silence mid-answer before retrying. The
    # bridge's own watchdog (``HERMES_VIBE_STALL_SECONDS``) acts sooner; these stay a backstop
    # just above it. Values the user set explicitly are kept.
    stall = stall_seconds(source)
    if stall > 0:
        for name in ("VIBE_API_TIMEOUT", "VIBE_API_STREAM_IDLE_TIMEOUT"):
            env.setdefault(name, str(int(stall + VIBE_STALL_MARGIN)))
    return env


# ── secret redaction ─────────────────────────────────────────
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)\S+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"(?i)((?:mistral_)?api[_-]?key\s*[:=]\s*['\"]?)[A-Za-z0-9._-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "[REDACTED]"),
)


def redact_secrets(text: str) -> str:
    """Scrub token-shaped credentials from error messages and stderr tails."""
    out = text
    for pattern, replacement in _SECRET_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


# ── thinking levels ──────────────────────────────────────────
#: Reasoning levels from least to most, in Vibe's names. Hermes's ``none`` is Vibe's ``off`` and its
#: ``ultra`` (an internal step above ``max``) is ``max``.
THINKING_LADDER = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
_EFFORT_ALIASES = {"none": "off", "disabled": "off", "false": "off", "ultra": "max"}


def normalize_effort(value: Any) -> str | None:
    """A Hermes reasoning request as a Vibe level name, or None when it asks for nothing.

    Accepts ``reasoning_effort`` strings, Hermes's ``{"enabled": bool, "effort": str}`` and the
    OpenRouter-style ``{"effort": str}``.
    """
    if isinstance(value, Mapping):
        if value.get("enabled") is False:
            return "off"
        value = value.get("effort")
    if value is False:
        return "off"
    if not isinstance(value, str) or not value.strip():
        return None
    level = value.strip().lower()
    level = _EFFORT_ALIASES.get(level, level)
    return level if level in THINKING_LADDER else None


def pick_level(requested: str | None, levels: Sequence[str]) -> str | None:
    """The model's level for ``requested``: the same level, else the nearest weaker one it offers
    (never more reasoning than asked), else its weakest. None when nothing was asked or the
    model offers no levels. Levels the ladder does not know are used only on an exact match."""
    if not requested or not levels:
        return None
    if requested in levels:
        return requested
    rank = {name: i for i, name in enumerate(THINKING_LADDER)}
    known = sorted((rank[level], level) for level in levels if level in rank)
    if not known or requested not in rank:
        return None
    weaker = [level for r, level in known if r <= rank[requested]]
    return weaker[-1] if weaker else known[0][1]


def _safe_home(env: Mapping[str, str]) -> Path:
    raw = (env.get("USERPROFILE") or env.get("HOME")) if os.name == "nt" else env.get("HOME")
    if raw and os.path.isabs(raw):
        return Path(raw)
    return Path.home()


def _vibe_home(env: Mapping[str, str]) -> Path:
    home = env.get("VIBE_HOME", "").strip()
    return Path(home).expanduser() if home else _safe_home(env) / ".vibe"


def _model_map(raw: Any) -> dict[str, dict[str, Any]]:
    """Vibe's ``models`` setting (a ``[[models]]`` list or an alias map) as ``{alias: entry}``."""
    if isinstance(raw, Mapping):
        return {str(k): dict(v) for k, v in raw.items() if isinstance(v, Mapping)}
    out: dict[str, dict[str, Any]] = {}
    for entry in raw if isinstance(raw, list) else ():
        if isinstance(entry, Mapping) and (entry.get("alias") or entry.get("name")):
            out[str(entry.get("alias") or entry.get("name"))] = dict(entry)
    return out


def _user_models(env: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    """The user's ``[[models]]`` from ``$VIBE_HOME/config.toml``, read only."""
    try:
        import tomllib

        with (_vibe_home(env) / "config.toml").open("rb") as handle:
            return _model_map(tomllib.load(handle).get("models"))
    except (OSError, ValueError, ImportError):
        return {}


def thinking_models_env(env: Mapping[str, str], alias: str, name: str, level: str) -> str:
    """A ``VIBE_MODELS`` value that sets ``level`` as the thinking of model ``alias`` (named ``name``).

    Vibe deep-merges the environment's ``models`` onto the user's and the account catalog's, keyed by
    alias, and requires ``name`` and ``provider`` in every entry, so the patch is
    ``{alias: {name, provider, thinking}}``: every other field (levels, context, prices) stays as
    the user's config and the catalog set it, and nothing is written to disk. The provider is the
    one the model already has (in ``VIBE_MODELS`` or the user's config), else Mistral's, which serves
    the account catalog. Models already in ``VIBE_MODELS`` are kept.
    """
    try:
        current = _model_map(json.loads(env.get("VIBE_MODELS") or "{}"))
    except ValueError:
        current = {}
    existing = current.get(alias) or _user_models(env).get(alias) or {}
    entry = {**current.get(alias, {}), "name": existing.get("name") or name,
             "provider": existing.get("provider") or "mistral", "thinking": level}
    current[alias] = entry
    return json.dumps(current, sort_keys=True, separators=(",", ":"))


# ── installation fingerprint ─────────────────────────────────
def _stat(path: str | Path) -> tuple[str, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return str(path), st.st_mtime_ns, st.st_size


def install_fingerprint(argv: Sequence[str], env: Mapping[str, str]) -> tuple[Any, ...]:
    """What a running ``vibe-acp`` was started from: its executable and installed package, the Vibe
    sign-in and config files, and the bridge's agent profile. A process whose fingerprint no longer
    matches is stale (Vibe upgraded, ``vibe --setup`` run again, config edited) and gets replaced."""
    parts: list[Any] = []
    if argv:
        exe = Path(argv[0])
        parts.append(_stat(exe))
        try:
            real = exe.resolve()
        except OSError:
            real = exe
        parts.append(_stat(real))
        # uv tool layout: <venv>/bin/vibe-acp and <venv>/lib/pythonX.Y/site-packages/mistral_vibe-*.dist-info
        venv = real.parent.parent
        parts.extend(_stat(p) for p in sorted(glob.glob(str(venv / "lib" / "python*" / "site-packages"
                                                           / "mistral_vibe-*.dist-info" / "RECORD"))))
        if len(argv) > 1 and argv[1].endswith(".py"):  # a script command (tests)
            parts.append(_stat(argv[1]))
    home = _vibe_home(env)
    parts.extend(_stat(home / name) for name in (".env", "config.toml"))
    agent_dir = ensure_agent_dir()
    parts.extend(_stat(p) for p in sorted(agent_dir.glob("*.toml")))
    return tuple(parts)


def plugin_fingerprint() -> tuple[Any, ...]:
    """The bridge's own Python files: when they change on disk, Hermes is running old code."""
    root = Path(__file__).resolve().parent
    return tuple(_stat(p) for p in sorted([*root.glob("*.py"), root.parent / "__init__.py"]))


def _float(raw: Any, default: float) -> float:
    if isinstance(raw, bool):
        return default
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value >= 0 else default


# Install prefixes probed when a service/GUI launch inherits a stripped PATH.
_HOME_BIN_PREFIXES = (
    ".local/bin",
    "bin",
    ".local/share/mise/command-wrappers/bin",
    ".local/share/mise/shims",
    ".asdf/shims",
    ".nix-profile/bin",
)
_SYSTEM_BIN_PREFIXES = ("/opt/homebrew/bin", "/usr/local/bin")


def _install_prefixes(env: Mapping[str, str] | None = None) -> list[str]:
    source = os.environ if env is None else env
    home = source.get("USERPROFILE" if os.name == "nt" else "HOME")
    # Never resolve a relative HOME against cwd: a binary planted in cwd must never be executed.
    prefixes = [os.path.join(home, rel) for rel in _HOME_BIN_PREFIXES] if home and os.path.isabs(home) else []
    if os.name != "nt":
        prefixes.extend(_SYSTEM_BIN_PREFIXES)
    return prefixes


def _uv_tool_bin(env: Mapping[str, str] | None = None) -> Path | None:
    source = os.environ if env is None else env
    roots: list[Path] = []
    if (tool_dir := source.get("UV_TOOL_DIR", "").strip()) and os.path.isabs(tool_dir):
        roots.append(Path(tool_dir))
    if uv := shutil.which("uv", path=source.get("PATH")):
        try:
            out = subprocess.run(
                [uv, "tool", "dir"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                **no_window_kwargs(),
            )
            if out.returncode == 0 and out.stdout.strip() and os.path.isabs(out.stdout.strip()):
                roots.append(Path(out.stdout.strip()))
        except (OSError, subprocess.SubprocessError):
            pass
    xdg = source.get("XDG_DATA_HOME", "").strip()
    if xdg and os.path.isabs(xdg):
        data_home = Path(xdg)
    else:
        data_home = _safe_home(source) / ".local" / "share"
    roots.append(data_home / "uv" / "tools")
    for root in roots:
        for name in ("vibe-acp", "vibe-acp.exe"):
            candidate = root / "mistral-vibe" / ("Scripts" if os.name == "nt" else "bin") / name
            if candidate.is_file():
                return candidate
    return None


def resolve_command(command: str | None = None, args: list[str] | tuple[str, ...] | None = None,
                    *, env: Mapping[str, str] | None = None) -> list[str]:
    """argv of the Vibe ACP server: explicit ``command``/``args``, else the env overrides, else
    ``vibe-acp`` on ``PATH``, else common install prefixes / uv's tool directory. Raises
    :class:`VibeCommandMissing` (a ``FileNotFoundError``) with an install hint when none resolves."""
    source = os.environ if env is None else env
    override_args = shlex.split(source.get(ARGS_ENV, "").strip())
    argv_tail = list(args) if args else override_args
    explicit = (command or "").strip()
    pinned = "" if explicit else source.get(COMMAND_ENV, "").strip()
    chosen = explicit or pinned
    if chosen:
        expanded = os.path.expanduser(chosen)
        resolved = shutil.which(expanded, path=source.get("PATH")) or (expanded if Path(expanded).is_file() else None)
        if resolved is None:
            if pinned:
                raise VibeCommandMissing(
                    f"{COMMAND_ENV} points at {pinned!r}, which was not found. {INSTALL_HINT}"
                )
            raise VibeCommandMissing(f"Mistral Vibe ACP command {chosen!r} was not found. {INSTALL_HINT}")
        return [os.path.abspath(resolved), *argv_tail]
    found = shutil.which("vibe-acp", path=source.get("PATH"))
    if found is None:
        prefixes = _install_prefixes(source)
        if prefixes:
            found = shutil.which("vibe-acp", path=os.pathsep.join(prefixes))
    if found is None and (path := _uv_tool_bin(source)):
        found = str(path)
    if found is None:
        raise VibeCommandMissing(f"`vibe-acp` was not found on PATH. {INSTALL_HINT}")
    return [os.path.abspath(found), *argv_tail]


def parse_version(text: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in str(text or "").split("."):
        match = re.match(r"\d+", piece.strip())
        if not match:
            break
        parts.append(int(match.group()))
        if len(parts) == 3 or match.end() < len(piece.strip()):
            break
    return tuple(parts)


def env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def env_float(name: str, default: float) -> float:
    return _float(os.environ.get(name, ""), default)
