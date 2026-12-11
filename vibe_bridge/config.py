"""How the Vibe ACP child process is found and configured.

Everything here goes through Vibe's documented configuration surface: ``VIBE_*``
environment variables (Vibe's environment config layer) and an agent profile
directory added with ``VIBE_AGENT_PATHS``. Vibe's installed code, its saved
config and its sign-in are never modified.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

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


def _provider_key_vars(env: Mapping[str, str]) -> set[str]:
    """API-key variables named by providers configured through ``VIBE_PROVIDERS``."""
    try:
        providers = json.loads(env.get("VIBE_PROVIDERS") or "[]")
    except ValueError:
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
    return env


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
        resolved = shutil.which(chosen) or (chosen if Path(chosen).is_file() else None)
        if resolved is None:
            raise FileNotFoundError(f"Mistral Vibe ACP command {chosen!r} was not found. {INSTALL_HINT}")
        return [resolved, *argv_tail]
    found = shutil.which("vibe-acp") or (str(path) if (path := _uv_tool_bin()) else None)
    if found is None:
        raise FileNotFoundError(f"`vibe-acp` was not found on PATH. {INSTALL_HINT}")
    return [found, *argv_tail]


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
    try:
        value = float(os.environ.get(name, "").strip())
    except ValueError:
        return default
    return value if value >= 0 else default
