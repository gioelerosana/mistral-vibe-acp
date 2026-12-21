"""Hermes' OpenAI-shaped conversation to one ACP prompt, and the reply back to text + tool calls.

ACP carries a prompt and streamed text, with no channel for a client's own tools. So the
whole Hermes request (system prompt, tool schemas, conversation including earlier tool
calls and their results) is rendered into the prompt, and the model requests a Hermes
tool by writing fenced ``hermes`` blocks holding ``{"name": ..., "arguments": {...}}``,
which are parsed back into OpenAI-style tool calls here.
"""

from __future__ import annotations

import base64
import binascii
import html
import json
import logging
import math
import re
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .native import EQUIVALENTS

logger = logging.getLogger("hermes.mistral_vibe_acp")

# A fenced code block, not an XML-like tag. Served models turn tag-shaped calls into native function
# calls: ``<tool_call>`` is a special token of GLM's (and Qwen's) template, so the reply came back
# empty, and Mistral's serving side turned ``<hermes_call>{...}`` into a call of a function named
# "hermes_call", which Vibe refuses without telling ACP (a wasted model request each time). In real
# A/B runs on Mistral Large 4, GLM 5.3, GLM 5.3 Flash and DeepSeek V4.1 Flash the fence wasted none.
OPEN_TAG = "```hermes"
CLOSE_TAG = "```"
_DATA_URL = re.compile(r"^data:(?P<mime>image/[\w.+-]+);base64,(?P<data>.+)$", re.DOTALL)
_FENCE_OPEN = re.compile(r"```[ \t]*(?:json|hermes|tool_call|tool)?[ \t]*\n?", re.IGNORECASE)
_DECODER = json.JSONDecoder()
_UNPARSED_ARGUMENTS_CAP = 2000

CALL_FORMAT = (
    "To call a tool, write a fenced block like this in your reply text (it is not one of your "
    "functions):\n"
    '```hermes\n{"name": "TOOL_NAME", "arguments": {"param": "value"}}\n```\n'
    "Write one block per call; several blocks run in parallel. \"arguments\" is a JSON object that "
    "matches the tool's parameters schema. After your tool calls, stop and wait: Hermes runs them "
    "and sends you the results in the next request. Never write a tool result yourself."
)


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, tuple):
        return [_sanitize_json(v) for v in value]
    return value


def _safe_json_dumps(value: Any, *, separators: tuple[str, str] | None = None) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, separators=separators, allow_nan=False)
    except ValueError:
        return json.dumps(_sanitize_json(value), ensure_ascii=False, separators=separators, allow_nan=False)


def forwarding_note(tool_names: Iterable[str]) -> str:
    """Which of Vibe's own functions Hermes runs for this request (see ``native.EQUIVALENTS``)."""
    names = set(tool_names)
    pairs = []
    for vibe_name, targets in EQUIVALENTS.items():
        target = next((t for t in targets if t in names), None)
        if target is not None:
            pairs.append(f"{vibe_name} (runs as {target})" if target != vibe_name else vibe_name)
    if not pairs:
        return ""
    return ("You may also call these functions of yours directly; Hermes runs them for you: "
            + ", ".join(pairs) + ". Any other function call is refused.")


@dataclass
class RenderedPrompt:
    text: str
    images: list[dict[str, str]] = field(default_factory=list)  # [{"mimeType", "data"}]
    specs: list[dict[str, Any]] = field(default_factory=list)
    require_tool: bool = False

    def blocks(self) -> list[dict[str, Any]]:
        """ACP ``ContentBlock`` list for ``session/prompt``."""
        out: list[dict[str, Any]] = [{"type": "text", "text": self.text}]
        out.extend({"type": "image", "mimeType": img["mimeType"], "data": img["data"]} for img in self.images)
        return out


@dataclass
class ParsedCall:
    id: str
    name: str
    arguments: str  # JSON text, as OpenAI tool calls carry it


@dataclass
class ParsedReply:
    content: str
    calls: list[ParsedCall]
    malformed: int = 0  # tagged blocks that could not be read (cut off or not JSON) and were dropped


# ── rendering ────────────────────────────────────────────────
def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def tool_specs(tools: Iterable[Any] | None) -> list[dict[str, Any]]:
    """``[{name, description, parameters}]`` from OpenAI ``tools``; malformed entries are skipped."""
    specs: list[dict[str, Any]] = []
    for tool in tools or ():
        fn = _field(tool, "function")
        name = _field(fn, "name") if fn is not None else None
        if not isinstance(name, str) or not name.strip():
            continue
        specs.append({
            "name": name.strip(),
            "description": _field(fn, "description") or "",
            "parameters": _field(fn, "parameters") or {"type": "object", "properties": {}},
        })
    return specs


def _select_tools(tools: Iterable[Any] | None, choice: Any) -> tuple[list[dict[str, Any]], bool]:
    """Apply the same tool policy to the prompt, fenced calls and native forwarding."""
    available = tool_specs(tools)
    kind = choice if isinstance(choice, str) else _field(choice, "type")
    if kind == "none":
        return [], False
    if kind == "function":
        name = _field(_field(choice, "function"), "name")
        available = [tool for tool in available if tool["name"] == name]
    required = kind in ("required", "any", "function")
    if required and not available:
        raise ValueError("tool_choice requires an available function")
    return available, required


def _render_content(content: Any, images: list[dict[str, str]]) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        content = [content]
    if not isinstance(content, (list, tuple)):
        return str(content)
    parts: list[str] = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
            continue
        kind = _field(part, "type")
        if kind in ("text", "input_text", "output_text") or (kind is None and _field(part, "text")):
            parts.append(str(_field(part, "text") or ""))
        elif kind in ("image_url", "input_image"):
            ref = _field(part, "image_url")
            url = _field(ref, "url") if isinstance(ref, Mapping) or (ref is not None and not isinstance(ref, str)) else ref
            if not isinstance(url, str) or not url.strip():
                parts.append("[invalid inline image omitted]")
                continue
            match = _DATA_URL.match(url)
            data = "".join(match.group("data").split()) if match else ""
            if match and _valid_base64(data):
                images.append({"mimeType": match.group("mime"), "data": data})
                parts.append(f"[image #{len(images)} attached below]")
            elif url.lower().startswith("data:"):
                parts.append("[invalid inline image omitted]")
            else:
                parts.append(f"[image: {url}]")
        else:
            parts.append(f"[{kind or 'unknown'} content omitted]")
    return "\n".join(p for p in parts if p)


def _valid_base64(data: str) -> bool:
    try:
        return bool(base64.b64decode(data, validate=True))
    except (binascii.Error, ValueError):
        return False


def _call_parts(call: Any) -> tuple[str, str, Any]:
    fn = _field(call, "function")
    name = str(_field(fn, "name") or "") if fn is not None else ""
    raw = _field(fn, "arguments") if fn is not None else None
    args: Any
    if raw is None:
        args = {}
    elif isinstance(raw, str):
        if not raw.strip():
            args = {}
        else:
            try:
                parsed = json.loads(raw)
            except ValueError as err:
                logger.warning("Malformed JSON in replayed tool_calls arguments (%s); preserving bounded raw text", err)
                args = {"_unparsed_arguments": raw[:_UNPARSED_ARGUMENTS_CAP]}
            else:
                if isinstance(parsed, Mapping):
                    args = parsed
                else:
                    logger.warning("Replayed tool_calls arguments are JSON %s, not an object; preserving bounded raw text",
                                   type(parsed).__name__)
                    args = {"_unparsed_arguments": raw[:_UNPARSED_ARGUMENTS_CAP]}
    elif isinstance(raw, Mapping):
        args = raw
    else:
        args = {"_unparsed_arguments": str(raw)[:_UNPARSED_ARGUMENTS_CAP]}
    return str(_field(call, "id") or ""), name, args


def render_request(messages: Iterable[Any] | None, tools: Iterable[Any] | None = None,
                   tool_choice: Any = None) -> RenderedPrompt:
    images: list[dict[str, str]] = []
    rows = [m for m in messages or () if m is not None]
    system: list[str] = []
    index = 0
    # Leading system/developer messages are Hermes' system prompt; later ones stay in place.
    while index < len(rows) and _field(rows[index], "role") in ("system", "developer"):
        if text := _render_content(_field(rows[index], "content"), images).strip():
            system.append(text)
        index += 1

    names: dict[str, str] = {}
    conversation: list[str] = []
    for row in rows[index:]:
        role = str(_field(row, "role") or "user")
        body = _render_content(_field(row, "content"), images).strip()
        if role == "assistant":
            lines = [body] if body else []
            for call in _field(row, "tool_calls") or ():
                call_id, name, args = _call_parts(call)
                names[call_id] = name
                payload = {"id": call_id, "name": name, "arguments": args}
                lines.append(OPEN_TAG + "\n" + _safe_json_dumps(payload) + "\n" + CLOSE_TAG)
            conversation.append("<assistant>\n" + "\n".join(lines) + "\n</assistant>")
        elif role in ("tool", "function"):
            call_id = str(_field(row, "tool_call_id") or "")
            name = names.get(call_id) or str(_field(row, "name") or "")
            safe_id = html.escape(call_id, quote=True)
            safe_name = html.escape(name, quote=True)
            conversation.append(f'<tool_result id="{safe_id}" name="{safe_name}">\n{body}\n</tool_result>')
        elif role in ("system", "developer"):
            conversation.append(f"<system>\n{body}\n</system>")
        else:
            conversation.append(f"<user>\n{body}\n</user>")

    specs, required = _select_tools(tools, tool_choice)
    sections = [
        "This message is a request from Hermes Agent. Write the next assistant turn of the "
        "conversation below, following the Hermes system instructions.",
    ]
    if system:
        sections.append("<hermes_system_instructions>\n" + "\n\n".join(system) + "\n</hermes_system_instructions>")
    if specs:
        tool_lines = "\n".join(_safe_json_dumps(spec, separators=(",", ":")) for spec in specs)
        note = forwarding_note(spec["name"] for spec in specs)
        sections.append("<hermes_tools>\nTools Hermes can run for you, one JSON schema per line:\n"
                        + tool_lines + "\n\n" + CALL_FORMAT + ("\n" + note if note else "")
                        + "\n</hermes_tools>")
    sections.append("<conversation>\n" + "\n\n".join(conversation) + "\n</conversation>")
    sections.append(_turn_instruction(tool_choice, bool(specs)))
    return RenderedPrompt("\n\n".join(sections), images, specs, required)


def _turn_instruction(tool_choice: Any, has_tools: bool) -> str:
    text = "Now write the next assistant message."
    if tool_choice == "none" or _field(tool_choice, "type") == "none":
        return text + " Do not call any tool in this turn: answer directly."
    if not has_tools:
        return text + " No tools are available in this turn: answer directly."
    choice = tool_choice
    if isinstance(choice, Mapping) or (choice is not None and not isinstance(choice, str)):
        name = _field(_field(choice, "function"), "name") if _field(choice, "function") is not None else None
        if name:
            return text + f" You must call the tool {name!r} in this turn."
        choice = _field(choice, "type")
    if choice in ("required", "any"):
        return text + " You must call at least one tool in this turn."
    return text + " Call tools only when they are needed; otherwise answer directly."


# ── parsing ──────────────────────────────────────────────────
def _decode_object(text: str, pos: int) -> tuple[Any, int] | None:
    """JSON value starting at ``pos`` (after whitespace and an optional code fence), and the end
    position (after a matching closing fence)."""
    i = pos
    while i < len(text) and text[i].isspace():
        i += 1
    fenced = False
    if text.startswith("```", i):
        match = _FENCE_OPEN.match(text, i)
        if match is None:
            return None
        i, fenced = match.end(), True
        while i < len(text) and text[i].isspace():
            i += 1
    try:
        value, end = _DECODER.raw_decode(text, i)
    except ValueError:
        return None
    if fenced:
        j = end
        while j < len(text) and text[j].isspace():
            j += 1
        if text.startswith("```", j):
            end = j + 3
    return value, end


_CALL_KEYS = frozenset({"name", "id", "call_id", "type", "tool", "tool_name", "function"})


def _normalize_call(obj: Any) -> tuple[str | None, str, str] | None:
    """``(id, name, arguments_json)`` from the call shapes models write, or None."""
    if not isinstance(obj, Mapping):
        return None
    fn = obj.get("function")
    source: Mapping[str, Any] = fn if isinstance(fn, Mapping) else obj
    name = source.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str) or not name.strip():
        return None
    keys = ("arguments", "parameters", "args", "input")
    if any(k in source for k in keys):
        args = next(source[k] for k in keys if k in source)
    else:
        # A flattened call, {"name": "write_file", "path": ..., "content": ...}: the other keys are
        # the arguments (seen from GLM on long write_file calls).
        args = {k: v for k, v in source.items() if k not in _CALL_KEYS}
    if isinstance(args, str):
        try:
            args = json.loads(args.strip() or "{}")
        except ValueError:
            return None
    if not isinstance(args, Mapping):
        return None
    arguments = _safe_json_dumps(args)
    call_id = obj.get("id") if isinstance(obj.get("id"), str) else None
    return call_id, name.strip(), arguments


def _tagged_spans(text: str) -> list[tuple[int, int, Any]]:
    spans: list[tuple[int, int, Any]] = []
    pos = 0
    while (start := text.find(OPEN_TAG, pos)) >= 0:
        decoded = _decode_object(text, start + len(OPEN_TAG))
        if decoded is None:
            close = text.find(CLOSE_TAG, start + len(OPEN_TAG))
            end = close + len(CLOSE_TAG) if close >= 0 else len(text)
            spans.append((start, end, None))  # malformed: drop the markup, keep scanning
            pos = end
            continue
        value, end = decoded
        j = end
        while j < len(text) and text[j].isspace():
            j += 1
        if text.startswith(CLOSE_TAG, j):
            end = j + len(CLOSE_TAG)
        spans.append((start, end, value))
        pos = end
    return spans


def _bare_calls(text: str, tool_names: set[str]) -> list[Any] | None:
    """Tool calls when the whole reply is nothing but JSON call objects (optionally fenced)."""
    stripped = text.strip()
    if not stripped or stripped[0] not in "{[`":
        return None
    values: list[Any] = []
    pos = 0
    while pos < len(stripped):
        decoded = _decode_object(stripped, pos)
        if decoded is None:
            return None
        value, pos = decoded
        values.extend(value if isinstance(value, list) else [value])
        while pos < len(stripped) and stripped[pos].isspace():
            pos += 1
    normalized = [_normalize_call(v) for v in values]
    if not normalized or any(n is None or n[1] not in tool_names for n in normalized):
        return None
    return values


def parse_reply(text: str, tool_names: Iterable[str] | None = None, reserved_ids: Iterable[str] = ()) -> ParsedReply:
    """Split a model reply into visible content and tool calls.

    An explicit tool list restricts fenced calls. A reply that is only JSON call objects is read
    as calls too, but only when every name is one of ``tool_names`` (so a JSON answer stays an answer).
    """
    names = set(tool_names or ())
    used = set(reserved_ids)
    calls: list[ParsedCall] = []

    def add(value: Any) -> None:
        normalized = _normalize_call(value)
        if normalized is None or (tool_names is not None and normalized[1] not in names):
            return
        call_id, name, arguments = normalized
        if not call_id or call_id in used:
            call_id = f"call_{uuid.uuid4().hex[:24]}"
        used.add(call_id)
        calls.append(ParsedCall(call_id, name, arguments))

    spans = _tagged_spans(text or "")
    if spans:
        pieces: list[str] = []
        cursor = malformed = 0
        for start, end, value in spans:
            pieces.append(text[cursor:start])
            items = value if isinstance(value, list) else [value]
            before = len(calls)
            for item in items:
                add(item)
            if not items or len(calls) - before != len(items):
                malformed += 1
            cursor = end
        pieces.append(text[cursor:])
        content = "\n\n".join(p.strip() for p in pieces if p.strip())
        return ParsedReply(content, calls, malformed)
    if names and (bare := _bare_calls(text or "", names)) is not None:
        for value in bare:
            add(value)
        return ParsedReply("", calls)
    return ParsedReply((text or "").strip(), [])


# ── streaming ────────────────────────────────────────────────
class StreamFilter:
    """Releases model text for live display while hiding tool-call markup.

    Everything released is guaranteed to be a prefix of :func:`parse_reply`'s ``content``,
    so the final chunk only needs to carry the remainder. Text after the first tool call
    is held back (it is delivered in the final chunk), and a reply that opens like JSON is
    held until the end, since the whole of it may be a bare tool call.
    """

    def __init__(self, hold_json: bool = True) -> None:
        self._text = ""
        self._emitted = ""
        self._hold_json = hold_json
        self._held = False

    @property
    def emitted(self) -> str:
        return self._emitted

    @property
    def held(self) -> bool:
        return self._held

    def feed(self, delta: str) -> str:
        if not delta or self._held:
            return ""
        self._text += delta
        text = self._text
        if not self._emitted:
            head = text.lstrip()
            if not head:
                return ""
            if self._hold_json and _may_be_bare_json(head):
                if _may_be_bare_json(head, final=False) is None:
                    return ""  # undecided: wait for more text
                self._held = True
                return ""
        tag = text.find(OPEN_TAG)
        if tag >= 0:
            region = text[:tag]
        else:
            region = text[: len(text) - _partial_tag_suffix(text)]
        visible = region.strip()
        if tag >= 0:
            self._held = True
        if len(visible) <= len(self._emitted) or not visible.startswith(self._emitted):
            return ""
        new = visible[len(self._emitted):]
        self._emitted = visible
        return new

    def remainder(self, content: str) -> str | None:
        """The part of the final ``content`` not yet released, or None if it no longer extends it."""
        if not content.startswith(self._emitted):
            return None
        return content[len(self._emitted):]


def _partial_tag_suffix(text: str) -> int:
    """Length of a trailing proper prefix of the call fence that may still become it."""
    for size in range(min(len(OPEN_TAG) - 1, len(text)), 0, -1):
        if OPEN_TAG.startswith(text[-size:]):
            return size
    return 0


def _may_be_bare_json(head: str, final: bool = True) -> bool | None:
    """Whether text starting with ``head`` could be a bare JSON tool call.

    With ``final=True`` this is a cheap "worth holding?" test. With ``final=False`` it returns
    None while a code fence's first line is still incomplete.
    """
    if head[0] in "{[":
        return True
    if not head.startswith("`"):
        return False
    if len(head) < 3:
        return None if not final else True
    if not head.startswith("```"):
        return False
    newline = head.find("\n")
    if newline < 0:
        return None if not final else True
    lang = head[3:newline].strip().lower()
    if lang in ("json", "hermes", "tool_call", "tool"):
        return True
    if lang:
        return False
    rest = head[newline + 1:].lstrip()
    if not rest:
        return None if not final else True
    return rest[0] in "{["
