"""A tiny scripted ACP agent for failure-path tests. Behaviour is picked with FAKE_ACP_MODE:

- ``ok``: answers every prompt with "pong"
- ``crash``: exits in the middle of the first prompt
- ``permission``: asks the client for a permission and for a file read, then reports what it got
- ``old``: reports Vibe version 2.9.0
- ``hang``: never answers prompts (but honours session/cancel)
- ``chatter``: like ``hang``, but sends bookkeeping updates (no model output) while it waits
- ``deaf``: like ``ok``, but keeps running after its stdin closes and ignores SIGTERM, like a
  vibe-acp stuck on a hung model call (only SIGKILL stops it)
"""

import json
import os
import signal
import sys
import threading
import time

MODE = os.environ.get("FAKE_ACP_MODE", "ok")
pending_prompt = None
next_id = 1000


_lock = threading.Lock()


def send(msg):
    with _lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


def chatter():
    while True:
        time.sleep(0.1)
        waiting = pending_prompt
        if waiting is not None:
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": waiting[0], "update": {
                "sessionUpdate": "usage_update", "used": 10, "size": 1000}}})


def update(session_id, text):
    send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": session_id, "update": {
        "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}}}})


def main():
    global pending_prompt, next_id
    if MODE == "chatter":
        threading.Thread(target=chatter, daemon=True).start()
    asked = {}
    for line in sys.stdin:
        msg = json.loads(line)
        method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
        if method is None:  # a reply to one of our requests
            asked[msg["id"]] = msg
            if len(asked) == 2 and pending_prompt is not None:
                sid, pid = pending_prompt
                perm, fs = asked[next_id - 2], asked[next_id - 1]
                update(sid, json.dumps({"permission": perm.get("result"), "fs": perm.get("error") and None,
                                        "fs_error": (fs.get("error") or {}).get("code")}))
                send({"jsonrpc": "2.0", "id": pid, "result": {"stopReason": "end_turn"}})
                pending_prompt = None
            continue
        if method == "initialize":
            version = "2.9.0" if MODE == "old" else "3.1.5"
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentInfo": {
                "name": "fake", "version": version}}})
        elif method == "session/new":
            send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s1", "configOptions": [
                {"id": "model", "category": "model", "currentValue": "m1",
                 "options": [{"value": "m1", "name": "M1", "description": "m1"}]}]}})
        elif method == "session/close":
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "session/cancel":
            if pending_prompt is not None:
                send({"jsonrpc": "2.0", "id": pending_prompt[1], "result": {"stopReason": "cancelled"}})
                pending_prompt = None
        elif method == "session/prompt":
            sid = params["sessionId"]
            if MODE == "cancelled":
                update(sid, "partial")
                send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "cancelled"}})
                continue
            if MODE == "crash":
                update(sid, "partial")
                sys.stderr.write("fatal: simulated crash\n")
                sys.stderr.flush()
                os._exit(3)
            if MODE in ("hang", "chatter"):
                pending_prompt = (sid, mid)
                continue
            if MODE == "permission":
                pending_prompt = (sid, mid)
                send({"jsonrpc": "2.0", "id": next_id, "method": "session/request_permission", "params": {
                    "sessionId": sid, "toolCall": {"toolCallId": "t"}, "options": [
                        {"optionId": "allow", "kind": "allow_once", "name": "Allow"},
                        {"optionId": "deny", "kind": "reject_once", "name": "Deny"}]}})
                next_id += 1
                send({"jsonrpc": "2.0", "id": next_id, "method": "fs/read_text_file", "params": {
                    "sessionId": sid, "path": "/etc/passwd"}})
                next_id += 1
                continue
            update(sid, "pong")
            send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn",
                                                          "usage": {"inputTokens": 3, "outputTokens": 1}}})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "nope"}})


if __name__ == "__main__":
    if MODE == "deaf":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    main()
    if MODE == "deaf":
        time.sleep(120)
