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


def test_normalize_effort():
    assert config.normalize_effort("high") == "high"
    assert config.normalize_effort(" Medium ") == "medium"
    assert config.normalize_effort("none") == "off"
    assert config.normalize_effort("ultra") == "max"
    assert config.normalize_effort({"enabled": False}) == "off"
    assert config.normalize_effort({"enabled": True, "effort": "low"}) == "low"
    assert config.normalize_effort({"effort": "xhigh"}) == "xhigh"
    assert config.normalize_effort(False) == "off"
    for nothing in (None, "", "hgih", {"enabled": True}, 3):
        assert config.normalize_effort(nothing) is None


def test_pick_level_never_escalates():
    glm = ["low", "high", "max"]
    assert config.pick_level("high", glm) == "high"
    assert config.pick_level("medium", glm) == "low"  # nearest weaker
    assert config.pick_level("xhigh", glm) == "high"
    assert config.pick_level("max", glm) == "max"
    assert config.pick_level("off", glm) == "low"  # cannot turn off: its weakest
    large = ["off", "high"]
    assert config.pick_level("off", large) == "off"
    assert config.pick_level("low", large) == "off"
    assert config.pick_level("max", large) == "high"
    assert config.pick_level(None, large) is None
    assert config.pick_level("high", []) is None
    assert config.pick_level("turbo", ["turbo", "high"]) == "turbo"  # unknown to the ladder: exact match only
    assert config.pick_level("medium", ["turbo"]) is None


def test_thinking_patch_keeps_models_and_reads_provider(tmp_path):
    home = tmp_path / "vh"
    home.mkdir()
    (home / "config.toml").write_text('[[models]]\nname = "m-1"\nprovider = "my-proxy"\nalias = "m"\n')
    env = {"VIBE_HOME": str(home), "VIBE_MODELS": json.dumps([{"name": "other", "provider": "p", "alias": "o"}])}
    patch = json.loads(config.thinking_models_env(env, "m", "m-1", "low"))
    assert patch["m"] == {"name": "m-1", "provider": "my-proxy", "thinking": "low"}
    assert patch["o"] == {"name": "other", "provider": "p", "alias": "o"}
    # A catalog model (not in the user's config) is served by the Mistral provider.
    patch = json.loads(config.thinking_models_env({"VIBE_HOME": str(home)}, "zai-glm-5-3", "zai-glm-5-3", "max"))
    assert patch == {"zai-glm-5-3": {"name": "zai-glm-5-3", "provider": "mistral", "thinking": "max"}}


def test_stall_limit_sets_vibe_backstop():
    env = config.child_env({"HOME": "/h", config.STALL_ENV: "30"})
    assert env["VIBE_API_TIMEOUT"] == env["VIBE_API_STREAM_IDLE_TIMEOUT"] == "90"
    env = config.child_env({"HOME": "/h"})
    assert env["VIBE_API_STREAM_IDLE_TIMEOUT"] == str(int(config.DEFAULT_STALL_SECONDS + config.VIBE_STALL_MARGIN))
    # The user's own Vibe limits win; 0 turns the bridge's off and leaves Vibe's defaults.
    env = config.child_env({"HOME": "/h", "VIBE_API_STREAM_IDLE_TIMEOUT": "500"})
    assert env["VIBE_API_STREAM_IDLE_TIMEOUT"] == "500"
    env = config.child_env({"HOME": "/h", config.STALL_ENV: "0"})
    assert "VIBE_API_TIMEOUT" not in env and "VIBE_API_STREAM_IDLE_TIMEOUT" not in env


def test_install_fingerprint_tracks_login_and_config(tmp_path):
    import os
    import time

    home = tmp_path / "vh"
    home.mkdir()
    exe = tmp_path / "vibe-acp"
    exe.write_text("#!/bin/sh\n")
    env = {"VIBE_HOME": str(home)}
    first = config.install_fingerprint([str(exe)], env)
    assert config.install_fingerprint([str(exe)], env) == first
    (home / ".env").write_text("MISTRAL_API_KEY=x\n")  # vibe --setup
    second = config.install_fingerprint([str(exe)], env)
    assert second != first
    later = time.time() + 5
    os.utime(exe, (later, later))  # vibe upgraded
    assert config.install_fingerprint([str(exe)], env) != second


def test_provider_map_and_bad_environment_values():
    env = config.child_env({"VIBE_PROVIDERS": '{"proxy":{"api_key_env_var":"PROXY_TOKEN"}}',
                            "PROXY_TOKEN": "test", config.STALL_ENV: "inf"})
    assert env["PROXY_TOKEN"] == "test"
    assert env["VIBE_API_TIMEOUT"] == "180"
    assert "PROXY_TOKEN" not in config.child_env({"VIBE_PROVIDERS": "null", "PROXY_TOKEN": "test"})


def test_relative_command_is_anchored_before_changing_cwd(tmp_path, monkeypatch):
    command = tmp_path / "custom-acp"
    command.touch(mode=0o755)
    monkeypatch.chdir(tmp_path)
    assert config.resolve_command("./custom-acp")[0] == str(command)
