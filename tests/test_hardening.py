"""Hardening tests: env scrubbing, frozen-copy safety, concurrency gate, write watchdog, async, and classification."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from vibe_bridge import concurrency, config
from vibe_bridge.client import VibeBridgeClient, _seconds
from vibe_bridge.pool import VibePool
from vibe_bridge.process_tree import unreaped
from vibe_bridge.rpc import AcpError, ConnectionLost, VibeConnection
from vibe_bridge.transcript import render_request
from vibe_bridge.turn import SlotCapacityCancelled, TurnCancelled, TurnResult, VibeStalled, VibeTurnError, classify_acp_error

AGENT = str(Path(__file__).with_name("fake_acp_agent.py"))
MESSAGES = [{"role": "user", "content": "ping"}]


# ── security: env scrubbing, overrides, relative HOME, redaction ─────────
def test_bootstrap_and_internal_secrets_never_pass_even_when_requested():
    base = {
        "PATH": "/bin",
        "HOME": "/home/u",
        "OP_SERVICE_ACCOUNT_TOKEN": "ops_super_secret",
        "BWS_ACCESS_TOKEN": "bws_super_secret",
        "HERMES_CUSTOM_API_KEY": "custom_secret",
        "HERMES_PROVIDER_TOKEN": "prov_secret",
        "GATEWAY_RELAY_SECRET": "relay_secret",
        "VIBE_PROVIDERS": json.dumps([
            {"name": "bad", "api_key_env_var": "OP_SERVICE_ACCOUNT_TOKEN"},
            {"name": "ok", "api_key_env_var": "MY_VIBE_KEY"},
        ]),
        "MY_VIBE_KEY": "allowed-key",
        "HERMES_VIBE_PASS_ENV": "OP_SERVICE_ACCOUNT_TOKEN,BWS_ACCESS_TOKEN,HERMES_CUSTOM_API_KEY,GATEWAY_RELAY_SECRET,SAFE_VAR",
        "SAFE_VAR": "ok",
    }
    env = config.child_env(base)
    assert env["MY_VIBE_KEY"] == "allowed-key"
    assert env["SAFE_VAR"] == "ok"
    for forbidden in ("OP_SERVICE_ACCOUNT_TOKEN", "BWS_ACCESS_TOKEN", "HERMES_CUSTOM_API_KEY",
                      "HERMES_PROVIDER_TOKEN", "GATEWAY_RELAY_SECRET"):
        assert forbidden not in env


def test_defense_in_depth_vibe_overrides_and_telemetry_default():
    base = {
        "HOME": "/home/u",
        "VIBE_BYPASS_TOOL_PERMISSIONS": "true",
        "VIBE_ENABLE_AUTO_APPROVE": "true",
        "VIBE_FILE_WATCHER_FOR_AUTOCOMPLETE": "true",
        "VIBE_OUTPUT_LIMIT_RETRIES": "6",
        "VIBE_EXPERIMENTAL_ENABLE_REMOTE_PLUGINS": "true",
    }
    env = config.child_env(base)
    assert env["VIBE_BYPASS_TOOL_PERMISSIONS"] == "false"
    assert env["VIBE_ENABLE_AUTO_APPROVE"] == "false"
    assert json.loads(env["VIBE_DISABLED_PLUGINS"]) == ["*"]
    assert env["VIBE_FILE_WATCHER_FOR_AUTOCOMPLETE"] == "false"
    assert env["VIBE_ENABLE_FILE_AUTOCOMPLETE"] == "false"
    assert env["VIBE_OUTPUT_LIMIT_RETRIES"] == "0"
    assert env["VIBE_EXPERIMENTAL_ENABLE_REMOTE_PLUGINS"] == "false"
    assert env["VIBE_ENABLE_TELEMETRY"] == "false"
    # User opt-in is honored.
    assert "VIBE_ENABLE_TELEMETRY" not in config.child_env({"HOME": "/home/u", "HERMES_VIBE_TELEMETRY": "1"})
    assert config.child_env({"HOME": "/home/u", "VIBE_ENABLE_TELEMETRY": "true"})["VIBE_ENABLE_TELEMETRY"] == "true"


def test_relative_home_is_never_probed_for_binaries(tmp_path, monkeypatch):
    planted = tmp_path / ".local" / "bin"
    planted.mkdir(parents=True)
    fake_bin = planted / "vibe-acp"
    fake_bin.write_text("#!/bin/sh\n")
    fake_bin.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    prefixes = config._install_prefixes({"HOME": "."})
    assert all(os.path.isabs(p) for p in prefixes)
    assert str(planted) not in prefixes


def test_pinned_missing_command_names_env_var():
    with pytest.raises(config.VibeCommandMissing) as info:
        config.resolve_command(env={config.COMMAND_ENV: "/no/such/vibe-acp-binary", "PATH": ""})
    assert isinstance(info.value, FileNotFoundError)
    assert config.COMMAND_ENV in str(info.value)
    assert "/no/such/vibe-acp-binary" in str(info.value)


def test_redact_secrets_scrubs_tokens():
    raw = "Authorization: Bearer tok_secret_1234567890 failed with MISTRAL_API_KEY=abcdefgh1234 and sk-1234567890abcdef"
    redacted = config.redact_secrets(raw)
    assert "tok_secret_1234567890" not in redacted
    assert "abcdefgh1234" not in redacted
    assert "sk-1234567890abcdef" not in redacted
    assert "[REDACTED]" in redacted


# ── frozen-copy resilience ───────────────────────────────────────────────
def test_ensure_agent_dir_recovers_when_frozen_copy_vanishes(tmp_path, monkeypatch):
    missing = tmp_path / "pruned-copy" / "agents"
    monkeypatch.setattr(config, "AGENT_DIR", missing)
    monkeypatch.setattr(config, "_fallback_agent_dir", None)
    monkeypatch.setattr(config, "_profile_agent_dir", lambda: None)
    monkeypatch.setattr(config, "_shared_temp_agent_dir", lambda: None)

    recovered = config.ensure_agent_dir()
    profile_file = recovered / f"{config.AGENT_NAME}.toml"
    assert profile_file.is_file()
    assert profile_file.read_text(encoding="utf-8") == config.AGENT_PROFILE_TOML
    if hasattr(os, "getuid"):
        assert stat.S_IMODE(os.lstat(recovered).st_mode) & 0o077 == 0
    env = config.child_env({"HOME": "/home/u"})
    assert json.loads(env["VIBE_AGENT_PATHS"]) == [str(recovered)]


def test_pruned_frozen_copy_does_not_trigger_false_plugin_change_warning(monkeypatch, caplog):
    from vibe_bridge import client as client_module

    monkeypatch.setattr(config, "plugin_fingerprint", lambda: (None, None, None))
    monkeypatch.setattr(client_module, "_warned_plugin_change", False)
    with caplog.at_level("WARNING", logger="hermes.mistral_vibe_acp"):
        client_module._check_plugin_code()
    assert not caplog.records


# ── concurrency admission gate ───────────────────────────────────────────
def test_concurrency_cap_queues_and_prevents_late_start():
    cancel = threading.Event()
    slot1 = concurrency.acquire(1, cancel=cancel, deadline=time.monotonic() + 5)
    try:
        # Cancel while waiting behind a full cap -> SlotCapacityCancelled.
        cancel2 = threading.Event()
        threading.Timer(0.15, cancel2.set).start()
        with pytest.raises(SlotCapacityCancelled) as info:
            concurrency.acquire(
                1,
                cancel=cancel2,
                deadline=time.monotonic() + 5,
                cancel_error=lambda running, limit: SlotCapacityCancelled(running, limit),
            )
        assert info.value.running == 1 and info.value.limit == 1
        assert "max_concurrent=1" in str(info.value)

        # Deadline expiry while waiting -> TimeoutError.
        with pytest.raises(TimeoutError, match="max_concurrent=1"):
            concurrency.acquire(1, cancel=threading.Event(), deadline=time.monotonic() + 0.15)
    finally:
        slot1.release()
    # After release, pool is clean and immediately hands out a slot.
    slot_after = concurrency.acquire(1, cancel=threading.Event(), deadline=time.monotonic() + 1)
    slot_after.release()


def test_concurrency_emits_beats_while_queued():
    beats: list[float] = []
    slot1 = concurrency.acquire(1, cancel=threading.Event(), deadline=time.monotonic() + 5)
    threading.Timer(1.25, slot1.release).start()
    slot2 = concurrency.acquire(
        1,
        cancel=threading.Event(),
        deadline=time.monotonic() + 5,
        on_beat=lambda: beats.append(time.monotonic()),
    )
    slot2.release()
    assert len(beats) >= 1


def test_max_concurrent_invalid_value_falls_back(caplog):
    with caplog.at_level("WARNING", logger="hermes.mistral_vibe_acp"):
        assert config.max_concurrent({config.MAX_CONCURRENT_ENV: "not-a-number"}) == concurrency.DEFAULT_MAX_CONCURRENT
    assert config.max_concurrent({config.MAX_CONCURRENT_ENV: "0"}) == 0
    assert config.max_concurrent({config.MAX_CONCURRENT_ENV: "7"}) == 7


# ── RPC write watchdog, strict JSON, process_tree ────────────────────────
def test_stdin_write_watchdog_unblocks_wedged_pipe():
    unblock = threading.Event()
    killed = threading.Event()

    class BlockingPipe:
        closed = False

        def write(self, _data):
            unblock.wait(5)
            raise BrokenPipeError("killed")

        def flush(self):
            pass

        def close(self):
            self.closed = True

    conn = VibeConnection([], env={}, write_timeout=0.15)
    conn._proc = SimpleNamespace(stdin=BlockingPipe(), poll=lambda: None, pid=None)
    orig_stall = conn._on_write_stall

    def on_stall():
        killed.set()
        orig_stall()
        unblock.set()

    conn._stdin_watch._on_stall = on_stall
    started = time.monotonic()
    with pytest.raises(ConnectionLost):
        conn.notify("session/cancel", {"sessionId": "s1"})
    assert killed.is_set()
    assert time.monotonic() - started < 2.0


def test_rpc_write_rejects_nan():
    conn = VibeConnection([], env={})
    conn._proc = SimpleNamespace(stdin=BytesIO())
    with pytest.raises(ValueError):
        conn.notify("session/prompt", {"x": float("nan")})


@pytest.mark.skipif(os.name == "nt", reason="POSIX waitid check")
def test_unreaped_tracks_child_until_wait():
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        assert unreaped(proc, block=True)
    finally:
        proc.wait(timeout=5)
    assert not unreaped(proc)


def test_dead_warm_connection_before_prompt_recovers_once():
    pool = VibePool(idle_seconds=30)
    env = dict(os.environ, FAKE_ACP_MODE="ok", HERMES_VIBE_PASS_ENV="FAKE_ACP_MODE")
    client = VibeBridgeClient(command=sys.executable, args=[AGENT], pool=pool, env_factory=lambda: dict(env))
    try:
        # Warm up a process, then kill it silently before the next turn.
        assert client.chat.completions.create(messages=MESSAGES).choices[0].message.content == "pong"
        [slot] = pool._slots.values()
        old_pid = slot.conn.pid
        # Close only stdin/proc so alive might still look momentarily open or fail inside session/new.
        slot.conn._proc.kill()
        slot.conn._proc.wait(timeout=5)
        # Next request should recover transparently on a fresh process.
        reply = client.chat.completions.create(messages=MESSAGES)
        assert reply.choices[0].message.content == "pong"
        [new_slot] = pool._slots.values()
        assert new_slot.conn.pid != old_pid
    finally:
        pool.close()


# ── error classification (ACP + Hermes profile) ──────────────────────────
def test_classify_acp_error_categories():
    auth = classify_acp_error(AcpError("session/prompt", -32000, "Invalid api_key=sk-1234567890abcdef"))
    assert auth.status_code == 401 and not auth.retryable and "sk-1234567890abcdef" not in str(auth)

    rate = classify_acp_error(AcpError("session/prompt", -32001, "429 rate limit", {"resetsAt": 1800000000000}))
    assert rate.status_code == 429 and rate.body["resets_at"] == 1800000000

    ctx = classify_acp_error(AcpError("session/prompt", -32001, "prompt is too long: maximum context length"))
    assert ctx.status_code == 400 and not ctx.retryable and ctx.context_overflow

    transport = classify_acp_error(AcpError("session/prompt", -32001, "ConnectionResetError by peer"))
    assert transport.status_code == 503 and transport.retryable and "connection reset" in str(transport).lower()

    overload = classify_acp_error(AcpError("session/prompt", -32001, "529 server overloaded"))
    assert overload.status_code == 503 and overload.retryable


def test_hermes_classify_api_error_mapping():
    # Load classify_api_error without requiring Hermes' `providers` package.
    import ast

    source = (Path(__file__).resolve().parents[1] / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "classify_api_error")
    ns: dict = {"Any": object, "BaseException": BaseException}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "<__init__>", "exec"), ns)
    classify = ns["classify_api_error"]

    assert classify(TurnCancelled("stopped")) == {"reason": "timeout"}
    assert classify(SlotCapacityCancelled(4, 4)) == {"reason": "timeout"}
    assert classify(VibeStalled("stalled", process_ok=True)) == {"reason": "timeout", "retryable": True}
    assert classify(config.VibeCommandMissing("missing"))["reason"] == "auth_permanent"
    assert classify(config.VibeVersionTooOld("old"))["reason"] == "auth_permanent"
    assert classify(VibeTurnError("bad auth", status_code=401, retryable=False))["reason"] == "auth"
    assert classify(VibeTurnError("not found", status_code=404, retryable=False))["reason"] == "model_not_found"
    assert classify(VibeTurnError("limit", status_code=429))["reason"] == "rate_limit"
    assert classify(VibeTurnError("too big", status_code=400, retryable=False, context_overflow=True)) == {
        "reason": "context_length", "retryable": False, "should_fallback": False}
    assert classify(VibeTurnError("bad req", status_code=400, retryable=False)) == {
        "reason": "format_error", "retryable": False, "should_fallback": True}
    assert classify(VibeTurnError("down", status_code=503)) == {"reason": "server_error", "retryable": True}
    assert classify(ValueError("tool_choice requires an available function"))["reason"] == "format_error"
    assert classify(RuntimeError("unrelated")) is None


# ── client, streaming heartbeats, async, transcript hygiene ──────────────
def test_client_effective_output_cap_model_dump_and_reasoning_only_guard(monkeypatch):
    client = VibeBridgeClient()
    assert client.effective_output_cap(max_tokens=16) == 2**31
    assert _seconds(float("inf")) == 900.0
    assert _seconds(float("nan")) == 900.0
    assert _seconds(True) == 900.0

    # Reasoning-only empty stop turn suppresses reasoning so Hermes retries instead of ending the loop.
    monkeypatch.setattr(client, "_run", lambda _req: TurnResult("", "silent thoughts", "m", "end_turn", 10, 5))
    empty_reply = client.chat.completions.create(messages=MESSAGES)
    assert empty_reply.choices[0].message.content is None
    assert empty_reply.choices[0].message.reasoning_content is None
    dumped = empty_reply.model_dump()
    assert dumped["object"] == "chat.completion" and dumped["usage"]["total_tokens"] == 15

    # Normal reply with text keeps reasoning intact.
    monkeypatch.setattr(client, "_run", lambda _req: TurnResult("answer", "thoughts", "m", "end_turn", 10, 5))
    ok_reply = client.chat.completions.create(messages=MESSAGES)
    assert ok_reply.choices[0].message.reasoning_content == "thoughts"


def test_stream_emits_liveness_heartbeat_while_holding_long_tool_call(monkeypatch):
    client = VibeBridgeClient()
    tools = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}}]

    def slow_tool_run(request):
        request.on_text('```hermes\n{"name":"write_file","arguments":{"content":"')
        for _ in range(6):
            time.sleep(0.25)
            request.on_text("x" * 20)
        request.on_text('"}}\n```')
        full = '```hermes\n{"name":"write_file","arguments":{"content":"' + ("x" * 120) + '"}}\n```'
        return TurnResult(full, "", "m", "end_turn", 10, 20)

    monkeypatch.setattr(client, "_run", slow_tool_run)
    chunks = list(client.chat.completions.create(messages=MESSAGES, tools=tools, stream=True))
    heartbeats = [c for c in chunks if c.choices and c.choices[0].delta.content is None
                  and c.choices[0].delta.tool_calls is None and c.choices[0].finish_reason is None]
    assert len(heartbeats) >= 1
    assert any(c.choices and c.choices[0].delta.tool_calls for c in chunks)
    assert chunks[0].model_dump()["object"] == "chat.completion.chunk"


def test_async_create_and_stream_and_sync_inside_running_loop(monkeypatch):
    client = VibeBridgeClient()

    def run(request):
        if request.on_text:
            request.on_text("hello async")
        return TurnResult("hello async", "", "m", "end_turn", 5, 3)

    monkeypatch.setattr(client, "_run", run)

    def sync_helper():
        # A sync callback invoked inside a running loop must still get a synchronous result.
        return client.chat.completions.create(messages=MESSAGES)

    async def exercise():
        sync_resp = sync_helper()
        assert sync_resp.choices[0].message.content == "hello async"

        async_resp = await client.chat.completions.create(messages=MESSAGES)
        assert async_resp.choices[0].message.content == "hello async"

        stream = await client.chat.completions.create(messages=MESSAGES, stream=True)
        parts = [c.choices[0].delta.content async for c in stream if c.choices and c.choices[0].delta.content]
        assert "".join(parts) == "hello async"

    asyncio.run(exercise())


def test_async_cancellation_cancels_only_the_cancelled_turn(monkeypatch):
    client = VibeBridgeClient()
    started = threading.Event()
    cancelled = threading.Event()

    def run(request):
        started.set()
        if request.cancel.wait(5):
            cancelled.set()
            raise TurnCancelled("cancelled")
        return TurnResult("done", "", "m", "end_turn", 1, 1)

    monkeypatch.setattr(client, "_run", run)

    async def exercise():
        task = asyncio.create_task(client.chat.completions.create(messages=MESSAGES))
        await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(cancelled.wait, 2)

    asyncio.run(exercise())


def test_transcript_handles_malformed_history_args_images_and_xml_attributes():
    huge_broken = "{broken" + ("x" * 5000)
    prompt = render_request([
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": {"not": "a-string"}}},
            {"type": "image_url", "image_url": {"url": 123}},
        ]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": 'c"1', "type": "function", "function": {"name": "t<1>", "arguments": huge_broken}},
            {"id": "c2", "type": "function", "function": {"name": "t2", "arguments": "[1, 2, 3]"}},
        ]},
        {"role": "tool", "tool_call_id": 'c"1', "content": "result"},
    ])
    assert "[invalid inline image omitted]" in prompt.text
    assert "_unparsed_arguments" in prompt.text
    assert len(prompt.text) < 5000  # bounded, never dumps all 5000 broken chars
    assert 'id="c&quot;1" name="t&lt;1&gt;"' in prompt.text
