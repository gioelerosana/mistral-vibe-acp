"""How the Vibe ACP child process is found and configured.

Everything here goes through Vibe's documented configuration surface: ``VIBE_*``
environment variables (Vibe's environment config layer) and an agent profile
directory added with ``VIBE_AGENT_PATHS``. Vibe's installed code, its saved
config and its sign-in are never modified.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

AGENT_NAME = "hermes-acp-backend"
AGENT_DIR = Path(__file__).resolve().parent / "agents"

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
WARM_ENV = "HERMES_VIBE_WARM"
STALL_ENV = "HERMES_VIBE_STALL_SECONDS"

#: Seconds without any ACP activity on a running turn before the bridge gives up on it.
DEFAULT_STALL_SECONDS = 120.0
#: Vibe's own HTTP silence limits are set this much above the bridge's, as a backstop: the bridge
#: acts first because a Vibe-side retry re-streams the answer after the partial text it already sent.
VIBE_STALL_MARGIN = 60.0

INSTALL_HINT = "Install Mistral Vibe 3.x (`uv tool install mistral-vibe`) and sign in with `vibe --setup`."
LOGIN_HINT = "Sign in to Mistral Vibe with `vibe --setup`, then retry."


def vibe_overrides(agent_dir: Path = AGENT_DIR) -> dict[str, str]:
    """``VIBE_*`` settings for the child: Vibe answers as a plain model, Hermes owns tools and context."""
    return {
        # The dedicated agent profile: Hermes instructions, no Vibe tools.
        "VIBE_AGENT_PATHS": json.dumps([str(agent_dir)]),
        "VIBE_DEFAULT_AGENT": AGENT_NAME,
        # Defence in depth: anything that still reached a tool would need an approval,
        # which this client always refuses.
        "VIBE_DEFAULT_APPROVAL_POLICY": "ask",
        "VIBE_ENABLED_TOOLS": json.dumps([NO_VIBE_TOOLS]),
        "VIBE_ENABLE_MCP": "false",
        "VIBE_ENABLE_CONNECTORS": "false",
        "VIBE_ENABLE_SUBAGENTS": "false",
        "VIBE_ENABLE_BACKGROUND_PROCESSES": "false",
        "VIBE_DISABLED_SKILLS": json.dumps(["*"]),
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
_PASS_PREFIXES = ("LC_", "XDG_", "VIBE_", "MISTRAL_", "UV_")
PASS_ENV_ENV = "HERMES_VIBE_PASS_ENV"


def stall_seconds(env: Mapping[str, str] | None = None) -> float:
    """The bridge's stall limit (``HERMES_VIBE_STALL_SECONDS``); 0 turns the watchdog off."""
    return _float((os.environ if env is None else env).get(STALL_ENV, ""), DEFAULT_STALL_SECONDS)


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


def child_env(base: Mapping[str, str] | None = None, *, agent_dir: Path = AGENT_DIR) -> dict[str, str]:
    """The child's environment: an allowlist of ``base`` (default ``os.environ``) plus the Vibe overrides.

    Vibe needs its home, PATH, locale, proxy/CA settings and its own ``VIBE_*``/``MISTRAL_*``
    settings; extra names can be passed with ``HERMES_VIBE_PASS_ENV=NAME1,NAME2``.
    ``MISTRAL_API_KEY`` is dropped unless ``HERMES_VIBE_KEEP_MISTRAL_API_KEY=1``: Vibe signs in
    with its own credentials (``vibe --setup``), and a key Hermes holds for another purpose would
    otherwise be billed instead.
    """
    source = dict(os.environ if base is None else base)
    extra = {name.strip() for name in source.get(PASS_ENV_ENV, "").split(",") if name.strip()}
    extra |= _provider_key_vars(source)
    env = {k: v for k, v in source.items()
           if k in _PASS_ENV or k in extra or k.startswith(_PASS_PREFIXES)}
    if source.get(KEEP_KEY_ENV, "").strip().lower() not in {"1", "true", "yes"}:
        env.pop("MISTRAL_API_KEY", None)
    if not env.get("HOME") and os.name != "nt":
        env["HOME"] = str(Path.home())
    # Vibe settings inherited from the user's shell must not re-enable what the bridge turns off.
    env.update(vibe_overrides(agent_dir))
    # Vibe waits 12 min for a first token and 5 min of silence mid-answer before retrying. The
    # bridge's own watchdog (``HERMES_VIBE_STALL_SECONDS``) acts sooner; these stay a backstop
    # just above it. Values the user set explicitly are kept.
    stall = _float(source.get(STALL_ENV, ""), DEFAULT_STALL_SECONDS)
    if stall > 0:
        for name in ("VIBE_API_TIMEOUT", "VIBE_API_STREAM_IDLE_TIMEOUT"):
            env.setdefault(name, str(int(stall + VIBE_STALL_MARGIN)))
    return env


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


def _vibe_home(env: Mapping[str, str]) -> Path:
    home = env.get("VIBE_HOME", "").strip()
    return Path(home).expanduser() if home else Path(env.get("HOME") or Path.home()) / ".vibe"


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
    parts.extend(_stat(p) for p in sorted(AGENT_DIR.glob("*.toml")))
    return tuple(parts)


def plugin_fingerprint() -> tuple[Any, ...]:
    """The bridge's own Python files: when they change on disk, Hermes is running old code."""
    root = Path(__file__).resolve().parent
    return tuple(_stat(p) for p in sorted([*root.glob("*.py"), root.parent / "__init__.py"]))


def _float(raw: Any, default: float) -> float:
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) and value >= 0 else default


def _uv_tool_bin() -> Path | None:
    roots: list[Path] = []
    if tool_dir := os.environ.get("UV_TOOL_DIR", "").strip():
        roots.append(Path(tool_dir))
    if uv := shutil.which("uv"):
        try:
            out = subprocess.run([uv, "tool", "dir"], capture_output=True, text=True, timeout=5, check=False)
            if out.returncode == 0 and out.stdout.strip():
                roots.append(Path(out.stdout.strip()))
        except (OSError, subprocess.SubprocessError):
            pass
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    roots.append(data_home / "uv" / "tools")
    for root in roots:
        for name in ("vibe-acp", "vibe-acp.exe"):
            candidate = root / "mistral-vibe" / ("Scripts" if os.name == "nt" else "bin") / name
            if candidate.is_file():
                return candidate
    return None


def resolve_command(command: str | None = None, args: list[str] | tuple[str, ...] | None = None) -> list[str]:
    """argv of the Vibe ACP server: explicit ``command``/``args``, else the env overrides, else
    ``vibe-acp`` on ``PATH``, else uv's tool directory. Raises ``FileNotFoundError`` with an
    install hint when none resolves."""
    override_args = shlex.split(os.environ.get(ARGS_ENV, "").strip())
    argv_tail = list(args) if args else override_args
    chosen = (command or "").strip() or os.environ.get(COMMAND_ENV, "").strip()
    if chosen:
        chosen = os.path.expanduser(chosen)
        resolved = shutil.which(chosen) or (chosen if Path(chosen).is_file() else None)
        if resolved is None:
            raise FileNotFoundError(f"Mistral Vibe ACP command {chosen!r} was not found. {INSTALL_HINT}")
        return [os.path.abspath(resolved), *argv_tail]
    found = shutil.which("vibe-acp") or (str(path) if (path := _uv_tool_bin()) else None)
    if found is None:
        raise FileNotFoundError(f"`vibe-acp` was not found on PATH. {INSTALL_HINT}")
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
