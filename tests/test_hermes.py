"""Load the installed plugin through Hermes' registry in an isolated home."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def test_hermes_provider_round_trip(vibe, tmp_path, workspace):
    pytest.importorskip("providers")
    client, llm = vibe([
        {"tool_calls": [{"name": "bash", "arguments": {"command": "ls"}}]},
        {"content": "Done."},
    ])
    root = Path(__file__).resolve().parents[1]
    home = tmp_path / "hermes"
    plugin = home / "plugins" / "mistral-vibe-acp"
    plugin.mkdir(parents=True)
    for name in ("__init__.py", "plugin.yaml"):
        shutil.copy(root / name, plugin)
    shutil.copytree(root / "vibe_bridge", plugin / "vibe_bridge", ignore=shutil.ignore_patterns("__pycache__"))
    (home / "config.yaml").write_text("plugins:\n  enabled: [mistral-vibe-acp]\n")
    env = dict(client._env_factory(), HERMES_HOME=str(home))
    subprocess.run([sys.executable, "-c", """
from providers import get_provider_profile
from hermes_cli.auth import get_external_process_provider_status

profile = get_provider_profile("mistral-vibe-acp")
assert profile is not None and get_provider_profile("mistral-vibe") is profile
status = get_external_process_provider_status(profile.name)
assert status["configured"]
client = profile.create_client(command=status["resolved_command"], args=status["args"])
messages = [{"role": "user", "content": "List the files."}]
tools = [{"type": "function", "function": {"name": "terminal", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
reply = client.chat.completions.create(model="fake", messages=messages, tools=tools)
[call] = reply.choices[0].message.tool_calls
assert call.function.name == "terminal" and call.id == call.call_id
messages.extend([{"role": "assistant", "tool_calls": [call.model_dump()]},
                 {"role": "tool", "tool_call_id": call.id, "content": "example.txt"}])
stream = client.chat.completions.create(model="fake", messages=messages, tools=tools, stream=True)
assert "".join(chunk.choices[0].delta.content or "" for chunk in stream if chunk.choices) == "Done."
client.close()
"""], cwd=workspace, env=env, check=True, timeout=60)
    first, second = llm.agent_requests()
    assert "example.txt" not in str(first["messages"])
    assert "example.txt" in str(second["messages"])
