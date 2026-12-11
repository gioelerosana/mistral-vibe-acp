from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_llm import FakeLLM  # noqa: E402
from vibe_bridge.client import VibeBridgeClient  # noqa: E402
from vibe_bridge.pool import VibePool  # noqa: E402

HAS_VIBE = shutil.which("vibe-acp") is not None


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "ws"
    path.mkdir()
    return path


@pytest.fixture
def vibe(tmp_path: Path, workspace: Path):
    """Factory: ``vibe(script)`` -> (client, fake_llm) wired to a real vibe-acp and a scripted model."""
    if not HAS_VIBE:
        pytest.skip("vibe-acp is not installed")
    servers: list[FakeLLM] = []
    pools: list[VibePool] = []

    def make(script: list[dict], extra_env: dict | None = None, **client_kwargs):
        server = FakeLLM(script, tmp_path / f"requests-{len(servers)}.jsonl").start()
        servers.append(server)
        pool = VibePool(idle_seconds=30)
        pools.append(pool)
        env = dict(os.environ)
        vibe_home = tmp_path / "vibe-home"
        vibe_home.mkdir(exist_ok=True)
        env.update({
            # Never touch the user's real ~/.vibe from tests.
            "VIBE_HOME": str(vibe_home),
            "VIBE_PROVIDERS": json.dumps([{"name": "fake", "api_base": server.base_url, "backend": "generic",
                                           "api_key_env_var": "FAKE_LLM_KEY"}]),
            "VIBE_MODELS": json.dumps([
                {"name": "fake-model", "provider": "fake", "alias": "fake", "thinking": "high",
                 "thinking_levels": ["off", "low", "medium", "high"]},
                {"name": "fake-model-2", "provider": "fake", "alias": "fake-two"},
            ]),
            "VIBE_ACTIVE_MODEL": "fake",
            "FAKE_LLM_KEY": "test",
        })
        env.update(extra_env or {})
        client = VibeBridgeClient(pool=pool, env_factory=lambda: dict(env), acp_cwd=str(workspace), **client_kwargs)
        client.vibe_home = vibe_home
        return client, server

    yield make
    for pool in pools:
        pool.close()
    for server in servers:
        server.stop()
