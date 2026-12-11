"""A scripted OpenAI-compatible chat server, used to drive a real ``vibe-acp`` without Mistral.

Each POST to ``/v1/chat/completions`` is logged as one JSON line and answered with the next
entry of the script (``{"content": str, "reasoning": str, "tool_calls": [...], "delay": float,
"stall": float}``: ``delay`` waits before the response starts, ``stall`` pauses after its first chunk);
the last entry repeats once the script runs out.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class FakeLLM:
    def __init__(self, script: list[dict], log_path: Path) -> None:
        self.script = list(script) or [{"content": "OK"}]
        self.log_path = log_path
        self._lock = threading.Lock()
        self._index = 0
        handler = self._handler()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> FakeLLM:
        self.thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def requests(self) -> list[dict]:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text().splitlines() if line.strip()]

    def agent_requests(self) -> list[dict]:
        """Requests that carry the agent's tools (title/utility calls have none)."""
        return [r for r in self.requests() if r.get("tools")]

    def _next(self) -> dict:
        with self._lock:
            entry = self.script[min(self._index, len(self.script) - 1)]
            self._index += 1
            return entry

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence
                pass

            def do_GET(self):  # /v1/models
                body = json.dumps({"object": "list", "data": [{"id": "fake-model", "object": "model"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
                with fake._lock, fake.log_path.open("a") as log:
                    log.write(json.dumps(request) + "\n")
                entry = fake._next()
                if entry.get("delay"):
                    time.sleep(entry["delay"])
                if entry.get("status"):
                    body = json.dumps({"error": {"message": entry.get("error", "boom")}}).encode()
                    self.send_response(entry["status"])
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                model = request.get("model")
                usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                def send(delta, finish=None, with_usage=False):
                    chunk = {"id": "fake", "object": "chat.completion.chunk", "created": 0, "model": model,
                             "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                    if with_usage:
                        chunk["usage"] = usage
                    try:
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                    except OSError:  # the client gave up on this response (stall tests)
                        pass

                if reasoning := entry.get("reasoning"):
                    send({"role": "assistant", "reasoning_content": reasoning})
                content = entry.get("content", "")
                step = int(entry.get("chunk", 9))
                for i in range(0, len(content), step):
                    send({"role": "assistant", "content": content[i:i + step]})
                    time.sleep(entry.get("chunk_delay", 0.005))
                    if i == 0 and entry.get("stall"):
                        time.sleep(entry["stall"])
                if calls := entry.get("tool_calls"):
                    send({"role": "assistant", "tool_calls": [
                        {"index": i, "id": c.get("id", f"call_{i}"), "type": "function",
                         "function": {"name": c["name"], "arguments": json.dumps(c.get("arguments", {}))}}
                        for i, c in enumerate(calls)]})
                send({}, "tool_calls" if calls else "stop", with_usage=True)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        return Handler


if __name__ == "__main__":  # manual use: python fake_llm.py script.json log.jsonl
    server = FakeLLM(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])).start()
    print(server.base_url, flush=True)
    server.thread.join()
