"""Tool policy at the OpenAI boundary, including the streaming and retry paths."""

import json

import pytest

from vibe_bridge.client import VibeBridgeClient
from vibe_bridge.turn import TurnResult, VibeTurnError

TOOLS = [{"type": "function", "function": {"name": name}} for name in ("terminal", "read_file")]
FORCED = {"type": "function", "function": {"name": "read_file"}}
CALL = '```hermes\n{"name":"terminal","arguments":{"command":"ls"}}\n```'


def scripted(monkeypatch, *replies):
    client = VibeBridgeClient()
    requests = []

    def run(request):
        text = replies[len(requests)]
        requests.append(request)
        if request.on_text:
            request.on_text(text)
        return TurnResult(text, "", "model", "end_turn", 10, 5, 2)

    monkeypatch.setattr(client, "_run", run)
    return client.chat.completions.create, requests


@pytest.mark.parametrize("tools,choice", [(TOOLS, "none"), ([], None)])
def test_disabled_tools_are_never_forwarded(monkeypatch, tools, choice):
    create, requests = scripted(monkeypatch, CALL, "Answer")
    chunks = list(create(tools=tools, tool_choice=choice, stream=True))
    assert all(r.translate is None and "<hermes_tools>" not in r.prompt[0]["text"] for r in requests)
    assert not any(c.choices and c.choices[0].delta.tool_calls for c in chunks)
    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == "Answer"
    assert chunks[-1].usage.total_tokens == 30
    assert chunks[-1].usage.prompt_tokens_details.cached_tokens == 4


def test_named_choice_restricts_both_kinds_of_calls(monkeypatch):
    create, requests = scripted(monkeypatch, CALL, '```hermes\n{"name":"read_file","path":"a"}\n```')
    response = create(tools=TOOLS, tool_choice=FORCED)
    assert requests[0].translate("bash", {"command": "ls"}) is None
    assert "terminal" not in requests[0].prompt[0]["text"]
    [call] = response.choices[0].message.tool_calls
    assert call.function.name == "read_file"
    assert json.loads(call.function.arguments) == {"path": "a"}


@pytest.mark.parametrize("reply", ["no call", CALL + '\n```hermes\n{"name":',
                                   '```hermes\n{"name":"terminal","arguments":"bad"}\n```'])
def test_invalid_or_partial_batch_fails_after_one_retry(monkeypatch, reply):
    create, requests = scripted(monkeypatch, reply, reply)
    with pytest.raises(VibeTurnError, match="valid, permitted"):
        create(tools=TOOLS, tool_choice="required")
    assert len(requests) == 2


def test_unknown_forced_tool_is_rejected_before_launch(monkeypatch):
    create, requests = scripted(monkeypatch)
    with pytest.raises(ValueError, match="tool_choice"):
        create(tools=TOOLS[:1], tool_choice=FORCED)
    assert not requests


def test_marker_base_url_does_not_disable_hermes_streaming():
    from vibe_bridge.client import MARKER_BASE_URL

    # Hermes's `_should_stream()` short-circuits to False for `acp://` and `acp+tcp://` URLs.
    assert not MARKER_BASE_URL.lower().startswith(("acp://", "acp+tcp://"))
