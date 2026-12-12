from __future__ import annotations

import json
import random

import pytest

from vibe_bridge.transcript import StreamFilter, parse_reply, render_request

NAMES = {"terminal", "read_file"}


def calls(reply):
    return [(c.name, json.loads(c.arguments)) for c in reply.calls]


@pytest.mark.parametrize("text", [
    '```hermes\n{"name": "terminal", "arguments": {"command": "ls"}}\n```',
    '```hermes\n\n{"name": "terminal", "arguments": {"command": "ls"}}\n\n```',
    '```hermes\n```json\n{"name": "terminal", "arguments": {"command": "ls"}}\n```\n```',
    '```hermes\n{"id": "x", "type": "function", "function": {"name": "terminal", "arguments": "{\\"command\\": \\"ls\\"}"}}\n```',
    '```hermes\n{"name": "terminal", "parameters": {"command": "ls"}}\n```',
    '```hermes\n{"name": "terminal", "arguments": {"command": "ls"}}',  # unterminated
])
def test_tagged_call_shapes(text):
    reply = parse_reply(text, NAMES)
    assert calls(reply) == [("terminal", {"command": "ls"})]
    assert reply.content == ""


def test_text_around_and_multiple_calls():
    text = ('First I check.\n```hermes\n{"name": "terminal", "arguments": {"command": "ls"}}\n```\n'
            '```hermes\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n```\nThen more.')
    reply = parse_reply(text, NAMES)
    assert calls(reply) == [("terminal", {"command": "ls"}), ("read_file", {"path": "a.txt"})]
    assert reply.content == "First I check.\n\nThen more."
    assert len({c.id for c in reply.calls}) == 2


def test_bare_json_only_when_names_match():
    bare = '{"name": "terminal", "arguments": {"command": "ls"}}'
    assert calls(parse_reply(bare, NAMES)) == [("terminal", {"command": "ls"})]
    fenced = '```json\n[{"name": "terminal", "arguments": {"command": "ls"}}]\n```'
    assert calls(parse_reply(fenced, NAMES)) == [("terminal", {"command": "ls"})]
    answer = '{"name": "Ada", "arguments": ["x"]}'
    assert parse_reply(answer, NAMES).calls == []
    assert parse_reply(answer, NAMES).content == answer
    assert parse_reply(bare, set()).calls == []


def test_ids_are_unique_and_do_not_reuse_history():
    text = ('```hermes\n{"id": "call_1", "name": "terminal", "arguments": {}}\n```'
            '```hermes\n{"id": "call_1", "name": "terminal", "arguments": {}}\n```')
    reply = parse_reply(text, NAMES, reserved_ids={"call_1"})
    ids = [c.id for c in reply.calls]
    assert len(set(ids)) == 2 and "call_1" not in ids


def test_malformed_block_is_dropped_but_text_kept():
    reply = parse_reply("Hi ```hermes\nnot json\n``` there", NAMES)
    assert reply.calls == []
    assert reply.content == "Hi\n\nthere"


def test_render_request_layout():
    prompt = render_request(
        [{"role": "system", "content": "SYS"},
         {"role": "user", "content": [{"type": "text", "text": "look"},
                                      {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]},
         {"role": "assistant", "content": None, "tool_calls": [
             {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"ls"}'}}]},
         {"role": "tool", "tool_call_id": "c1", "content": "out"},
         {"role": "system", "content": "mid-conversation note"}],
        [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}],
        "required",
    )
    text = prompt.text
    assert "<hermes_system_instructions>\nSYS\n</hermes_system_instructions>" in text
    assert "[image #1 attached below]" in text
    assert prompt.images == [{"mimeType": "image/png", "data": "iVBORw0KGgo="}]
    assert '```hermes\n{"id": "c1", "name": "terminal", "arguments": {"command": "ls"}}\n```' in text
    assert '<tool_result id="c1" name="terminal">\nout\n</tool_result>' in text
    assert "<system>\nmid-conversation note\n</system>" in text
    assert "must call at least one tool" in text
    blocks = prompt.blocks()
    assert blocks[0]["type"] == "text" and blocks[1] == {"type": "image", "mimeType": "image/png",
                                                          "data": "iVBORw0KGgo="}


def test_tool_choice_variants():
    tools = [{"type": "function", "function": {"name": "terminal"}}]
    assert "Do not call any tool" in render_request([], tools, "none").text
    assert "'terminal'" in render_request([], tools, {"type": "function", "function": {"name": "terminal"}}).text
    assert "No tools are available" in render_request([], None).text


def _stream(text, sizes, hold_json=True):
    f = StreamFilter(hold_json=hold_json)
    out, i = [], 0
    while i < len(text):
        n = sizes[len(out) % len(sizes)]
        out.append(f.feed(text[i:i + n]))
        i += n
    return f, "".join(out)


SAMPLES = [
    "Hello world, plain answer.",
    "  leading space and trailing   \n",
    'I will run it.\n```hermes\n{"name": "terminal", "arguments": {"command": "ls"}}\n```',
    'Text with < angle and <tool partial> but no call.',
    'Before ```hermes\n{"name":"terminal","arguments":{}}\n``` after text',
    '{"name": "terminal", "arguments": {"command": "ls"}}',
    '```json\n{"name": "terminal", "arguments": {}}\n```',
    '```python\nprint("hi")\n```\nDone.',
    "```\nplain fence\n```",
    "Unicode àèìòù 🙂 ```hermes\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"ü\"}}\n```",
]


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("sizes", [[1], [2, 5], [7], [1000]])
def test_stream_filter_released_text_is_prefix_of_final(text, sizes):
    f, released = _stream(text, sizes)
    content = parse_reply(text, NAMES).content
    assert "```hermes" not in released
    remainder = f.remainder(content)
    assert remainder is not None, (released, content)
    assert released + remainder == content


def test_stream_filter_random_fuzz():
    rng = random.Random(7)
    pieces = ["word ", "\n", "<", "tool", "_call>", '{"name": "terminal", "arguments": {}}', "\n```",
              "`", "{", "}", "  ", "x", "```hermes", "```her", "mes", "```python\n", "```json\n"]
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 15)))
        sizes = [rng.randint(1, 6) for _ in range(3)]
        f, released = _stream(text, sizes)
        content = parse_reply(text, NAMES).content
        assert f.remainder(content) is not None, (text, released, content)


def test_stream_releases_text_before_the_end():
    f = StreamFilter()
    assert f.feed("Hello ") == "Hello"
    assert f.feed("there") == " there"
    assert f.feed(" ```her") == ""
    assert f.feed('mes\n{"name":"x","arguments":{}}') == ""
    assert f.feed(" trailing") == ""


def test_call_tag_avoids_native_template_tokens():
    # <tool_call> is a special token for GLM/Qwen/Hermes-format models; served models swallow it.
    from vibe_bridge.transcript import OPEN_TAG, CLOSE_TAG
    rendered = render_request([{"role": "user", "content": "hi"}], [
        {"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}], None).text
    for token in ("<tool_call>", "</tool_call>", "[TOOL_CALLS]", "<|tool"):
        assert token not in rendered
        assert token not in (OPEN_TAG, CLOSE_TAG)


def test_malformed_blocks_are_counted():
    reply = parse_reply('Sure.\n```hermes\n{"name": "terminal", "arguments": ', ["terminal"])
    assert reply.calls == [] and reply.malformed == 1 and reply.content == "Sure."
    ok = parse_reply('```hermes\n{"name": "terminal", "arguments": {}}\n```', ["terminal"])
    assert ok.malformed == 0 and len(ok.calls) == 1


def test_fenced_call_format():
    text = ("Here is the code:\n```python\nprint('hi')\n```\nNow running it.\n"
            '```hermes\n{"name": "terminal", "arguments": {"command": "python3 x.py"}}\n```\n'
            '```hermes\n{"name": "terminal", "arguments": {"command": "ls"}}')  # closing fence cut off
    reply = parse_reply(text, ["terminal"])
    assert [json.loads(c.arguments)["command"] for c in reply.calls] == ["python3 x.py", "ls"]
    assert reply.content == "Here is the code:\n```python\nprint('hi')\n```\nNow running it."
    assert reply.malformed == 0


def test_history_calls_render_as_fences():
    text = render_request([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": '{"command": "ls"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
    ], [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object"}}}], None).text
    assert '```hermes\n{"id": "c1", "name": "terminal", "arguments": {"command": "ls"}}\n```' in text


def test_flattened_call_keeps_its_arguments():
    text = 'Writing it.\n```hermes\n{"name": "write_file", "path": "a.py", "content": "x = 1\\n"}\n```'
    reply = parse_reply(text, ["write_file"])
    [call] = reply.calls
    assert call.name == "write_file"
    assert json.loads(call.arguments) == {"path": "a.py", "content": "x = 1\n"}
    assert json.loads(parse_reply('```hermes\n{"name": "write_file"}\n```').calls[0].arguments) == {}


def test_invalid_inline_images_never_become_prompt_text():
    broken = "A" * 4096 + "!!!!"
    prompt = render_request([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + broken}},
        {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0K\nGgo="},
    ]}])
    assert broken not in prompt.text
    assert prompt.images == [{"mimeType": "image/png", "data": "iVBORw0KGgo="}]
