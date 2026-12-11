from __future__ import annotations

import json

from vibe_bridge import config


def test_child_env_is_an_allowlist():
    base = {
        "PATH": "/bin", "HOME": "/home/u", "LANG": "C.UTF-8", "LC_ALL": "C", "HTTPS_PROXY": "http://p",
        "OPENAI_API_KEY": "sk-secret", "TELEGRAM_BOT_TOKEN": "t", "GITHUB_TOKEN": "g", "PYTHONPATH": "/x",
        "MISTRAL_API_KEY": "hermes-key", "VIBE_ENABLE_MCP": "true", "VIBE_HOME": "/v",
        "VIBE_PROVIDERS": json.dumps([{"name": "x", "api_key_env_var": "MY_PROVIDER_KEY"}]),
        "MY_PROVIDER_KEY": "k", "HERMES_VIBE_PASS_ENV": "EXTRA_ONE, EXTRA_TWO", "EXTRA_ONE": "1",
    }
    env = config.child_env(base)
    for kept in ("PATH", "HOME", "LANG", "LC_ALL", "HTTPS_PROXY", "VIBE_HOME", "MY_PROVIDER_KEY", "EXTRA_ONE"):
        assert env[kept] == base[kept]
    for dropped in ("OPENAI_API_KEY", "TELEGRAM_BOT_TOKEN", "GITHUB_TOKEN", "PYTHONPATH", "MISTRAL_API_KEY"):
        assert dropped not in env
    # The bridge's own settings win over the user's shell.
    assert env["VIBE_ENABLE_MCP"] == "false"
    assert env["VIBE_DEFAULT_AGENT"] == config.AGENT_NAME
    assert json.loads(env["VIBE_AGENT_PATHS"]) == [str(config.AGENT_DIR)]


def test_mistral_key_can_be_kept():
    env = config.child_env({"MISTRAL_API_KEY": "k", config.KEEP_KEY_ENV: "1", "HOME": "/h"})
    assert env["MISTRAL_API_KEY"] == "k"


def test_agent_profile_exists():
    profile = config.AGENT_DIR / f"{config.AGENT_NAME}.toml"
    text = profile.read_text()
    assert config.NO_VIBE_TOOLS in text and "instructions" in text


def test_parse_version():
    assert config.parse_version("3.1.5") == (3, 1, 5)
    assert config.parse_version("3.2.0rc1") == (3, 2, 0)
    assert config.parse_version("") == ()
