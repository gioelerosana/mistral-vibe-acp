"""Failure paths against a scripted ACP agent (no Vibe needed)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

from vibe_bridge.client import VibeBridgeClient
from vibe_bridge.pool import VibePool
from vibe_bridge.turn import VibeTurnError

AGENT = str(Path(__file__).with_name("fake_acp_agent.py"))
MESSAGES = [{"role": "user", "content": "ping"}]


@pytest.fixture
def make(tmp_path):
    pools = []

    def build(mode: str) -> VibeBridgeClient:
        pool = VibePool(idle_seconds=30)
        pools.append(pool)
        env = dict(os.environ, FAKE_ACP_MODE=mode, HERMES_VIBE_PASS_ENV="FAKE_ACP_MODE")
        return VibeBridgeClient(command=sys.executable, args=[AGENT], pool=pool, env_factory=lambda: dict(env),
                                acp_cwd=str(tmp_path))

    yield build
    for pool in pools:
        pool.close()


def test_ok(make):
    response = make("ok").chat.completions.create(messages=MESSAGES)
    assert response.choices[0].message.content == "pong"
    assert response.usage.prompt_tokens == 3


def test_crash_mid_turn_is_reported_and_recovers(make):
    client = make("crash")
    started = time.monotonic()
    with pytest.raises(VibeTurnError) as info:
        client.chat.completions.create(messages=MESSAGES, timeout=30)
    assert time.monotonic() - started < 5
    assert info.value.status_code == 503
    assert "simulated crash" in str(info.value)
    # The dead process left the pool: the next call starts a new one (which crashes again, quickly).
    with pytest.raises(VibeTurnError):
        client.chat.completions.create(messages=MESSAGES, timeout=30)


def test_permissions_and_file_access_are_refused(make):
    content = make("permission").chat.completions.create(messages=MESSAGES).choices[0].message.content
    report = json.loads(content)
    assert report["permission"] == {"outcome": {"outcome": "selected", "optionId": "deny"}}
    assert report["fs_error"] == -32601


def test_old_vibe_is_rejected(make):
    with pytest.raises(RuntimeError) as info:
        make("old").chat.completions.create(messages=MESSAGES)
    assert "too old" in str(info.value)


def test_hang_times_out_and_cancels(make):
    client = make("hang")
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        client.chat.completions.create(messages=MESSAGES, timeout=1.0)
    assert time.monotonic() - started < 4


def test_missing_command(tmp_path):
    client = VibeBridgeClient(command=str(tmp_path / "nope"), pool=VibePool(), acp_cwd=str(tmp_path))
    with pytest.raises(FileNotFoundError) as info:
        client.chat.completions.create(messages=MESSAGES)
    assert "uv tool install mistral-vibe" in str(info.value)


def test_stream_error_reaches_consumer(make):
    stream = make("crash").chat.completions.create(messages=MESSAGES, stream=True, timeout=30)
    with pytest.raises(VibeTurnError):
        list(stream)


def test_unexpected_server_cancel_is_not_a_completed_answer(make):
    with pytest.raises(VibeTurnError, match="cancelled") as info:
        make("cancelled").chat.completions.create(messages=MESSAGES)
    assert info.value.status_code == 503


def test_short_pipe_writes_do_not_truncate_acp_messages():
    from io import BytesIO
    from types import SimpleNamespace

    from vibe_bridge.rpc import VibeConnection

    class ShortPipe(BytesIO):
        def write(self, data):
            return super().write(data[:7])

    conn = VibeConnection([], env={})
    pipe = ShortPipe()
    conn._proc = SimpleNamespace(stdin=pipe)
    params = {"sessionId": "s1", "prompt": [{"type": "text", "text": "é🙂" * 1000}]}
    conn.send_and_forget("session/prompt", params)
    assert pipe.getvalue().endswith(b"\n")
    assert json.loads(pipe.getvalue())["params"] == params
    assert not conn._waiters
