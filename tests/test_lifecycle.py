"""Stalls, stale processes after an update or a new sign-in, orphan-free children, spare sessions."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from vibe_bridge.client import VibeBridgeClient
from vibe_bridge.pool import VibePool
from vibe_bridge.turn import VibeStalled

AGENT = str(Path(__file__).with_name("fake_acp_agent.py"))
ROOT = Path(__file__).resolve().parents[1]
MESSAGES = [{"role": "user", "content": "ping"}]


def _pid(client) -> int:
    [slot] = client._pool._slots.values()
    return slot.conn.pid


def _gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:  # reap it if it is our own child
            if os.waitpid(pid, os.WNOHANG)[0] == pid:
                return True
        except ChildProcessError:
            pass
        time.sleep(0.1)
    return False


# ── stalls (real vibe-acp, scripted model) ───────────────────
@pytest.mark.parametrize("entry", [
    {"delay": 8, "content": "too late"},  # no first token
    {"content": "a partial answer that then stops", "chunk": 6, "stall": 8},  # silence mid-answer
], ids=["before-first-token", "mid-answer"])
def test_stalled_model_is_cut_short_and_retried(vibe, entry):
    client, llm = vibe([entry, {"content": "fresh answer"}], {"HERMES_VIBE_STALL_SECONDS": "2"})
    started = time.monotonic()
    with pytest.raises(VibeStalled) as info:
        client.chat.completions.create(model="fake", messages=MESSAGES)
    assert time.monotonic() - started < 6
    assert isinstance(info.value, TimeoutError)  # Hermes classifies it as a retryable timeout
    assert "HERMES_VIBE_STALL_SECONDS" in str(info.value)
    pid = _pid(client)
    # The process acknowledged the cancel: it stays warm and answers the retry cleanly, with no
    # text left over from the stalled attempt.
    response = client.chat.completions.create(model="fake", messages=MESSAGES)
    assert response.choices[0].message.content == "fresh answer"
    assert _pid(client) == pid


def test_stall_reaches_a_streaming_consumer(vibe):
    client, _ = vibe([{"delay": 8, "content": "late"}], {"HERMES_VIBE_STALL_SECONDS": "2"})
    with pytest.raises(TimeoutError):
        list(client.chat.completions.create(model="fake", messages=MESSAGES, stream=True))


def test_slow_but_steady_output_is_not_a_stall(vibe):
    client, _ = vibe([{"content": "x" * 60, "chunk": 2, "chunk_delay": 0.15}],
                     {"HERMES_VIBE_STALL_SECONDS": "2"})
    # 4.5 s in total, never 2 s of silence.
    assert client.chat.completions.create(model="fake", messages=MESSAGES).choices[0].message.content == "x" * 60


def test_vibe_gets_its_own_limits_above_the_bridges(vibe):
    client, _ = vibe([{"content": "ok"}], {"HERMES_VIBE_STALL_SECONDS": "45"})
    env = client._child_env("fake")
    assert env["VIBE_API_STREAM_IDLE_TIMEOUT"] == env["VIBE_API_TIMEOUT"] == "105"


# ── stale processes ──────────────────────────────────────────
def test_new_sign_in_or_config_replaces_the_warm_process(vibe):
    client, llm = vibe([{"content": "ok", "delay": 1.5}])
    client.chat.completions.create(model="fake", messages=MESSAGES)
    old_pid = _pid(client)
    results: list[str] = []
    running = threading.Thread(target=lambda: results.append(
        client.chat.completions.create(model="fake", messages=MESSAGES).choices[0].message.content))
    running.start()
    time.sleep(0.6)  # the turn is under way on the old process
    (client.vibe_home / ".env").write_text("MISTRAL_API_KEY=new\n")  # `vibe --setup` again
    client.chat.completions.create(model="fake", messages=MESSAGES)
    assert _pid(client) != old_pid
    running.join()
    assert results == ["ok"]  # the turn in flight was not interrupted
    assert _gone(old_pid, 5)  # and its process stopped once it was done


def test_plugin_code_change_is_reported(monkeypatch, caplog):
    from vibe_bridge import client as client_module

    monkeypatch.setattr(client_module, "_PLUGIN_FINGERPRINT", ("old",))
    monkeypatch.setattr(client_module, "_warned_plugin_change", False)
    with caplog.at_level("WARNING", logger="hermes.mistral_vibe_acp"):
        client_module._check_plugin_code()
        client_module._check_plugin_code()
    assert [r.message for r in caplog.records].count(
        "The mistral-vibe-acp plugin changed on disk; restart Hermes (and its gateway) to load the new version.") == 1


# ── sessions opened ahead of time ────────────────────────────
def test_next_session_is_opened_ahead_of_time(vibe):
    client, llm = vibe([{"content": "ok"}])
    client.chat.completions.create(model="fake", messages=MESSAGES)
    [slot] = client._pool._slots.values()
    deadline = time.monotonic() + 10
    while not slot.conn._spares and time.monotonic() < deadline:
        time.sleep(0.05)
    assert list(slot.conn._spares) == [client.cwd]
    spare_id = slot.conn._spares[client.cwd][1]["sessionId"]
    client.chat.completions.create(model="fake", messages=MESSAGES)
    assert spare_id not in [s[1]["sessionId"] for s in slot.conn._spares.values()]  # used, not reused


def test_prewarm_starts_the_process(vibe):
    client, _ = vibe([{"content": "ok"}])
    client.prewarm("fake")
    deadline = time.monotonic() + 20
    while not client._pool._slots and time.monotonic() < deadline:
        time.sleep(0.1)
    assert client._pool._slots
    [slot] = client._pool._slots.values()
    assert slot.conn.alive


# ── no orphans (scripted ACP agent) ──────────────────────────
_HOLDER = """
import os, sys, time
sys.path.insert(0, {root!r})
from vibe_bridge.client import VibeBridgeClient
from vibe_bridge.pool import VibePool
env = dict(os.environ, FAKE_ACP_MODE={mode!r}, HERMES_VIBE_PASS_ENV="FAKE_ACP_MODE")
client = VibeBridgeClient(command=sys.executable, args=[{agent!r}], pool=VibePool(), env_factory=lambda: dict(env),
                          acp_cwd={cwd!r})
client.chat.completions.create(messages=[{{"role": "user", "content": "ping"}}])
[slot] = client._pool._slots.values()
print(slot.conn.pid, flush=True)
time.sleep(60)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux-only")
@pytest.mark.parametrize("mode", ["ok", "deaf"])
def test_child_dies_with_hermes_even_on_sigkill(tmp_path, mode):
    # "ok" exits on stdin EOF; "deaf" ignores EOF and is stopped by the parent-death signal alone.
    script = _HOLDER.format(root=str(ROOT), mode=mode, agent=AGENT, cwd=str(tmp_path))
    holder = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        child = int(holder.stdout.readline())
        os.kill(child, 0)  # running
        holder.send_signal(signal.SIGKILL)
        holder.wait(5)
        assert _gone(child, 5), f"vibe child {child} outlived its parent"
    finally:
        holder.kill()


@pytest.mark.parametrize("mode", ["hang", "chatter"])
def test_stall_watchdog_on_a_silent_agent(tmp_path, monkeypatch, mode):
    # "chatter" keeps sending usage updates: bookkeeping is not model output and must not count.
    monkeypatch.setenv("HERMES_VIBE_STALL_SECONDS", "1")
    env = dict(os.environ, FAKE_ACP_MODE=mode, HERMES_VIBE_PASS_ENV="FAKE_ACP_MODE")
    pool = VibePool()
    client = VibeBridgeClient(command=sys.executable, args=[AGENT], pool=pool, env_factory=lambda: dict(env),
                              acp_cwd=str(tmp_path))
    try:
        started = time.monotonic()
        with pytest.raises(VibeStalled) as info:
            client.chat.completions.create(messages=MESSAGES, timeout=30)
        assert time.monotonic() - started < 4
        assert info.value.process_ok
        assert pool._slots  # the process answered the cancel, so it stays
    finally:
        pool.close()


def test_hermes_interrupt_cancels_the_turn(tmp_path):
    # Hermes interrupts non-HTTP providers by calling client.cancel() from another thread.
    env = dict(os.environ, FAKE_ACP_MODE="hang", HERMES_VIBE_PASS_ENV="FAKE_ACP_MODE")
    pool = VibePool()
    client = VibeBridgeClient(command=sys.executable, args=[AGENT], pool=pool, env_factory=lambda: dict(env),
                              acp_cwd=str(tmp_path))
    assert callable(getattr(type(client), "cancel", None))
    try:
        threading.Timer(1.0, client.cancel).start()
        started = time.monotonic()
        with pytest.raises(Exception):
            client.chat.completions.create(messages=MESSAGES, timeout=30)
        assert time.monotonic() - started < 5
        assert not client.is_closed  # cancel stops the turn, not the client
    finally:
        pool.close()
