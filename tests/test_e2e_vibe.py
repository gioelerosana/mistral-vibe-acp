"""End-to-end: the bridge drives a real ``vibe-acp`` whose model is a scripted local server."""

from __future__ import annotations

import json
import threading
import time

import pytest

from vibe_bridge.turn import VibeTurnError

TOOLS = [
    {"type": "function", "function": {
        "name": "terminal", "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"},
                                                        "limit": {"type": "integer"}}, "required": ["path"]}}},
]
MESSAGES = [
    {"role": "system", "content": "You are Hermes. HERMES-SYSTEM-MARKER"},
    {"role": "user", "content": "List the files."},
]


def _prompt_of(request: dict) -> str:
    return "\n".join(str(m.get("content")) for m in request["messages"] if m["role"] == "user")


def test_plain_answer_and_usage(vibe):
    client, llm = vibe([{"content": "Hello from the fake model.", "reasoning": "thinking..."}])
    response = client.chat.completions.create(model="fake", messages=MESSAGES, tools=TOOLS)
    message = response.choices[0].message
    assert message.content == "Hello from the fake model."
    assert message.tool_calls is None
    assert message.reasoning_content == "thinking..."
    assert response.choices[0].finish_reason == "stop"
    assert response.usage.prompt_tokens == 100 and response.usage.completion_tokens == 20
    assert response.model == "fake"
    # What Vibe sent to the model: our prompt, our agent instructions, none of the user's project context.
    sent = llm.agent_requests()[-1]
    system = sent["messages"][0]["content"]
    assert "model backend for Hermes Agent" in system
    prompt = _prompt_of(sent)
    assert "HERMES-SYSTEM-MARKER" in prompt and '"name":"terminal"' in prompt


def test_text_tool_call_is_parsed(vibe):
    reply = 'Let me look.\n```hermes\n{"name": "terminal", "arguments": {"command": "ls -la"}}\n```'
    client, _ = vibe([{"content": reply}])
    response = client.chat.completions.create(model="fake", messages=MESSAGES, tools=TOOLS)
    message = response.choices[0].message
    assert message.content == "Let me look."
    assert response.choices[0].finish_reason == "tool_calls"
    [call] = message.tool_calls
    assert call.function.name == "terminal"
    assert json.loads(call.function.arguments) == {"command": "ls -la"}
    assert call.id


def test_streaming_hides_markup_and_matches_final(vibe):
    reply = 'Checking the directory now.\n```hermes\n{"name": "terminal", "arguments": {"command": "ls"}}\n```'
    client, _ = vibe([{"content": reply, "chunk": 3}])
    chunks = list(client.chat.completions.create(model="fake", messages=MESSAGES, tools=TOOLS, stream=True))
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == "Checking the directory now."
    assert "<tool" not in text
    calls = [tc for c in chunks if c.choices for tc in (c.choices[0].delta.tool_calls or [])]
    assert [tc.function.name for tc in calls] == ["terminal"]
    assert chunks[-1].usage.total_tokens == 120 and chunks[-1].choices == []
    finishes = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
    assert finishes == ["tool_calls"]


def test_streaming_is_incremental(vibe):
    client, _ = vibe([{"content": "one two three four five six seven", "chunk": 4, "chunk_delay": 0.05}])
    stream = client.chat.completions.create(model="fake", messages=MESSAGES, stream=True)
    stamps = [time.monotonic() for chunk in stream if chunk.choices and chunk.choices[0].delta.content]
    assert len(stamps) >= 3
    assert stamps[-1] - stamps[0] > 0.1  # deltas arrived over time, not in one burst


def test_conversation_with_tool_results_is_rendered(vibe):
    client, llm = vibe([{"content": "Done."}])
    messages = MESSAGES + [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_abc", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"ls"}'}}]},
        {"role": "tool", "tool_call_id": "call_abc", "content": "README.md\nsetup.py"},
    ]
    response = client.chat.completions.create(model="fake", messages=messages, tools=TOOLS)
    assert response.choices[0].message.content == "Done."
    prompt = _prompt_of(llm.agent_requests()[-1])
    assert '```hermes\n{"id": "call_abc", "name": "terminal", "arguments": {"command": "ls"}}\n```' in prompt
    assert '<tool_result id="call_abc" name="terminal">\nREADME.md\nsetup.py\n</tool_result>' in prompt


FILE_TOOLS = [
    {"type": "function", "function": {"name": name, "description": name, "parameters": {
        "type": "object", "properties": {k: {"type": "string"} for k in props}, "required": list(req)}}}
    for name, props, req in [
        ("read_file", ("path", "offset", "limit"), ("path",)),
        ("write_file", ("path", "content"), ("path", "content")),
        ("patch", ("path", "old_string", "new_string", "replace_all"), ("path", "old_string", "new_string")),
    ]
]
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def _calls(message) -> list[tuple[str, dict]]:
    return [(c.function.name, json.loads(c.function.arguments)) for c in message.tool_calls or ()]


def test_native_vibe_call_goes_to_hermes_and_never_runs_in_vibe(vibe, workspace):
    # The model uses Vibe's own bash tool: Vibe refuses it (nothing runs) and Hermes gets it as terminal.
    client, llm = vibe([
        {"tool_calls": [{"name": "bash", "arguments": {"command": "touch pwned.txt"}}]},
        {"content": "Vibe refused, so here is some text that must not reach Hermes."},
    ])
    response = client.chat.completions.create(model="fake", messages=MESSAGES, tools=TOOLS)
    time.sleep(0.5)
    assert not (workspace / "pwned.txt").exists()
    message = response.choices[0].message
    assert _calls(message) == [("terminal", {"command": "touch pwned.txt"})]
    assert message.content is None
    assert response.choices[0].finish_reason == "tool_calls"
    # One model request per session: Vibe refuses the call and stops, without a second request to
    # tell the model (which would resend the whole prompt).
    assert len(llm.agent_requests()) == 1


def test_parallel_native_file_calls_are_translated(vibe, workspace):
    client, llm = vibe([{"content": "Let me do that.", "tool_calls": [
        {"name": "read_file", "arguments": {"path": "a.txt", "offset": 4, "limit": 10}},
        {"name": "read_file", "arguments": {"path": "b.txt"}},
        {"name": "write_file", "arguments": {"path": "c.txt", "content": "one\ntwo"}},
        {"name": "edit", "arguments": {"file_path": "d.py", "old_string": "x = 1", "new_string": "x = 2"}},
    ]}])
    response = client.chat.completions.create(model="fake", messages=MESSAGES, tools=FILE_TOOLS)
    message = response.choices[0].message
    assert _calls(message) == [
        ("read_file", {"path": "a.txt", "offset": 5, "limit": 10}),  # Vibe's 0-based offset is 1-based in Hermes
        ("read_file", {"path": "b.txt"}),
        ("write_file", {"path": "c.txt", "content": "one\ntwo"}),
        ("patch", {"path": "d.py", "old_string": "x = 1", "new_string": "x = 2", "replace_all": False}),
    ]
    assert message.content == "Let me do that."
    assert len({c.id for c in message.tool_calls}) == 4
    assert not (workspace / "c.txt").exists()


def test_native_call_streams_as_tool_call(vibe):
    client, _ = vibe([{"tool_calls": [{"name": "bash", "arguments": {"command": "ls"}}]}])
    chunks = list(client.chat.completions.create(model="fake", messages=MESSAGES, tools=TOOLS, stream=True))
    deltas = [d for c in chunks if c.choices for d in (c.choices[0].delta.tool_calls or ())]
    assert [(d.function.name, json.loads(d.function.arguments)) for d in deltas] == [("terminal", {"command": "ls"})]
    assert [c.choices[0].finish_reason for c in chunks if c.choices][-1] == "tool_calls"


def test_native_call_without_hermes_equivalent_is_refused(vibe, workspace):
    client, llm = vibe([
        {"tool_calls": [{"name": "bash", "arguments": {"command": "touch pwned.txt"}}]},
        {"content": "I will not do that."},
    ])
    response = client.chat.completions.create(model="fake", messages=MESSAGES, tools=WEATHER)
    assert not (workspace / "pwned.txt").exists()
    assert response.choices[0].message.content == "I will not do that."
    assert response.choices[0].message.tool_calls is None
    assert response.choices[0].finish_reason == "stop"
    # The refused turn was asked again, in a fresh session, with a note naming the refused function.
    first, second = llm.agent_requests()
    assert "`bash`" in _prompt_of(second) and "`bash`" not in _prompt_of(first)


def test_model_that_keeps_calling_vibe_tools_is_stopped(vibe, workspace):
    client, llm = vibe([{"tool_calls": [{"name": "bash", "arguments": {"command": "ls"}}]}])
    with pytest.raises(VibeTurnError) as info:
        client.chat.completions.create(model="fake", messages=MESSAGES, tools=WEATHER)
    assert "built-in tools" in str(info.value)
    # The refused turn and its one retry.
    assert len(llm.agent_requests()) == 2


def test_model_selection_never_rewrites_vibe_config(vibe):
    client, llm = vibe([{"content": "hi"}])
    config_file = client.vibe_home / "config.toml"
    config_file.write_text('active_model = "fake"\n')
    before = config_file.read_bytes()
    response = client.chat.completions.create(model="fake-two", messages=MESSAGES)
    assert response.model == "fake-two"
    assert llm.agent_requests()[-1]["model"] == "fake-model-2"
    # Default model again, on its own warm process: still the user's default.
    response = client.chat.completions.create(model=None, messages=MESSAGES)
    assert llm.agent_requests()[-1]["model"] == "fake-model"
    assert config_file.read_bytes() == before


def test_unknown_model_fails_loudly(vibe):
    client, _ = vibe([{"content": "hi"}])
    with pytest.raises(VibeTurnError) as info:
        client.chat.completions.create(model="no-such-model", messages=MESSAGES)
    assert "no-such-model" in str(info.value) and "fake" in str(info.value)
    assert info.value.status_code == 404
    assert "model not found" in str(info.value).lower()  # Hermes then falls back instead of retrying


def test_model_alias_is_resolved_by_the_bridge(vibe, monkeypatch):
    from vibe_bridge import config
    monkeypatch.setitem(config.MODEL_ALIASES, "short", "fake-two")
    client, llm = vibe([{"content": "hi"}])
    response = client.chat.completions.create(model="short", messages=MESSAGES)
    assert response.model == "fake-two"
    assert llm.agent_requests()[-1]["model"] == "fake-model-2"


def test_list_models(vibe):
    client, _ = vibe([{"content": "hi"}])
    assert {"fake", "fake-two"} <= set(client.list_models())


def test_upstream_error_is_reported(vibe):
    client, _ = vibe([{"status": 401, "error": "Invalid API key"}])
    with pytest.raises(VibeTurnError) as info:
        client.chat.completions.create(model="fake", messages=MESSAGES)
    assert info.value.status_code == 401
    assert "vibe --setup" in str(info.value)


def test_warm_process_is_reused_and_concurrent(vibe):
    client, llm = vibe([{"content": "pong", "delay": 0.3}])
    first = client.chat.completions.create(model="fake", messages=MESSAGES)
    pid = next(iter(client._pool._slots.values())).conn.pid
    results: list[str] = []
    threads = [threading.Thread(target=lambda: results.append(
        client.chat.completions.create(model="fake", messages=MESSAGES).choices[0].message.content))
        for _ in range(3)]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert first.choices[0].message.content == "pong"
    assert results == ["pong"] * 3
    assert time.monotonic() - started < 3.0  # ran side by side on the warm process
    assert next(iter(client._pool._slots.values())).conn.pid == pid


def test_close_cancels_a_running_stream(vibe):
    client, llm = vibe([{"content": "x" * 400, "chunk": 2, "chunk_delay": 0.05}])
    stream = client.chat.completions.create(model="fake", messages=MESSAGES, stream=True)
    first = next(iter(stream))
    assert first.choices[0].delta.content
    started = time.monotonic()
    stream.close()
    assert list(stream) == []
    # The cancelled turn ends promptly and the warm process still serves the next request.
    assert time.monotonic() - started < 2.0
    llm.script = [{"content": "after cancel"}]
    llm._index = 0
    again = client.chat.completions.create(model="fake", messages=MESSAGES)
    assert again.choices[0].message.content == "after cancel"


def test_timeout_raises_and_recovers(vibe):
    client, llm = vibe([{"content": "slow", "delay": 5}])
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        client.chat.completions.create(model="fake", messages=MESSAGES, timeout=1.5)
    assert time.monotonic() - started < 10
    llm.script = [{"content": "fast"}]
    llm._index = 0
    assert client.chat.completions.create(model="fake", messages=MESSAGES).choices[0].message.content == "fast"


def test_context_length_comes_from_vibe(vibe):
    client, llm = vibe([{"content": "unused"}])
    size = client.context_length("fake")
    assert isinstance(size, int) and size > 8192
    # An unknown model never reports some other model's window (here Vibe's fallback even fails to sign in).
    try:
        assert client.context_length("no-such-model") is None
    except VibeTurnError:
        pass
    assert llm.agent_requests() == []  # no inference spent


def test_cut_off_tool_call_is_retried_once(vibe):
    client, llm = vibe([
        {"content": 'Running it now.\n```hermes\n{"name": "terminal", "arguments": '},
        {"content": '```hermes\n{"name": "terminal", "arguments": {"command": "ls"}}\n```'},
    ])
    response = client.chat.completions.create(model="fake", messages=MESSAGES, tools=TOOLS)
    assert _calls(response.choices[0].message) == [("terminal", {"command": "ls"})]
    requests = llm.agent_requests()
    assert len(requests) == 2 and "was cut off" in _prompt_of(requests[1])


def test_cut_off_tool_call_retry_when_streaming(vibe):
    client, _ = vibe([
        {"content": 'Running it now.\n```hermes\n{"name": "terminal", "arguments": '},
        {"content": 'Running it now.\n```hermes\n{"name": "terminal", "arguments": {"command": "ls"}}\n```'},
    ])
    chunks = list(client.chat.completions.create(model="fake", messages=MESSAGES, tools=TOOLS, stream=True))
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    deltas = [d for c in chunks if c.choices for d in (c.choices[0].delta.tool_calls or ())]
    assert text == "Running it now."
    assert [d.function.name for d in deltas] == ["terminal"]
