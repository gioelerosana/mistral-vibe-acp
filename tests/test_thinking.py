"""Hermes' reasoning setting reaches the model as Vibe's thinking level, without touching Vibe's config."""

from __future__ import annotations

import pytest

from vibe_bridge import client as client_module

MESSAGES = [{"role": "user", "content": "ping"}]


@pytest.fixture(autouse=True)
def _fresh_facts():
    client_module._MODEL_FACTS.clear()
    yield
    client_module._MODEL_FACTS.clear()


def _sent(llm) -> list:
    return [r.get("reasoning_effort") for r in llm.agent_requests()]


def test_effort_selects_the_thinking_level_per_request(vibe):
    client, llm = vibe([{"content": "ok", "reasoning": "thinking it over"}])
    config_file = client.vibe_home / "config.toml"
    config_file.write_text('active_model = "fake"\n')
    before = config_file.read_bytes()

    default = client.chat.completions.create(model="fake", messages=MESSAGES)
    low = client.chat.completions.create(model="fake", messages=MESSAGES, reasoning_effort="low")
    medium = client.chat.completions.create(model="fake", messages=MESSAGES,
                                            extra_body={"reasoning": {"enabled": True, "effort": "medium"}})
    again = client.chat.completions.create(model="fake", messages=MESSAGES)
    assert _sent(llm) == ["high", "low", "medium", "high"]
    assert low.choices[0].message.reasoning_content == "thinking it over"
    assert default.choices[0].message.content == again.choices[0].message.content == "ok"
    assert medium.choices[0].message.content == "ok"
    # Nothing was saved as the user's default, and each level is a warm process of its own.
    assert config_file.read_bytes() == before
    assert len(client._pool._slots) == 3


def test_effort_is_mapped_onto_the_models_levels(vibe):
    client, llm = vibe([{"content": "ok"}])
    client.chat.completions.create(model="fake", messages=MESSAGES, reasoning_effort="xhigh")  # -> high
    client.chat.completions.create(model="fake", messages=MESSAGES, reasoning_effort="minimal")  # -> off
    client.chat.completions.create(model="fake", messages=MESSAGES, reasoning_effort="none")  # -> off
    sent = _sent(llm)
    assert sent[0] == "high"
    assert sent[1] == sent[2] and sent[1] in (None, "none")  # "off": no reasoning requested
    # high is the configured default: it shares the default process (off is the only extra one).
    assert len(client._pool._slots) == 2


def test_levels_come_from_the_session(vibe):
    # fake-two sets no thinking: Vibe's defaults apply (off, with its standard levels on offer).
    client, llm = vibe([{"content": "ok"}])
    facts = client.model_facts("fake-two")
    assert facts.alias == "fake-two" and facts.name == "fake-model-2" and facts.default == "off"
    client.chat.completions.create(model="fake-two", messages=MESSAGES, reasoning_effort="high")
    assert _sent(llm) == ["high"]


def test_profile_passes_hermes_reasoning_config():
    pytest.importorskip("providers")
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("mistral_vibe_acp_plugin", root / "__init__.py",
                                                  submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    profile = module.MistralVibeACPProfile(name="mistral-vibe-acp-test", api_mode="chat_completions")
    assert profile.build_api_kwargs_extras(reasoning_config=None) == ({}, {})
    assert profile.build_api_kwargs_extras(reasoning_config={"enabled": True, "effort": "low"}) == (
        {}, {"reasoning_effort": "low"})
    assert profile.build_api_kwargs_extras(reasoning_config={"enabled": False}) == ({}, {"reasoning_effort": "none"})


def test_level_the_model_refuses_falls_back_to_the_default(vibe):
    # A thinking_levels list written by hand can offer a level the served model refuses.
    client, llm = vibe([
        {"status": 400, "error": "reasoning_effort none is not supported for this model"},
        {"content": "answered at the default level"},
    ])
    response = client.chat.completions.create(model="fake", messages=MESSAGES, reasoning_effort="none")
    assert response.choices[0].message.content == "answered at the default level"
    assert _sent(llm)[-1] == "high"
    # Remembered: the next request with that setting gets the weakest level the model accepts.
    llm.script, llm._index = [{"content": "again"}], 0
    client.chat.completions.create(model="fake", messages=MESSAGES, reasoning_effort="none")
    assert _sent(llm)[-1] == "low" and len(llm.agent_requests()) == 3


def test_prewarm_also_starts_the_last_used_level(vibe):
    client, llm = vibe([{"content": "ok"}])
    client.chat.completions.create(model="fake", messages=MESSAGES, reasoning_effort="low")
    assert len(client._pool._slots) == 2  # default (learned the levels) + low
    client._pool.close()
    client.prewarm("fake")
    import time

    deadline = time.monotonic() + 30
    while len(client._pool._slots) < 2 and time.monotonic() < deadline:
        time.sleep(0.1)
    assert len(client._pool._slots) == 2
    requests = len(llm.agent_requests())
    client.chat.completions.create(model="fake", messages=MESSAGES, reasoning_effort="low")
    assert len(client._pool._slots) == 2 and _sent(llm)[requests:] == ["low"]
