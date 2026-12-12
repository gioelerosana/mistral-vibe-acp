"""Turn a model's call of one of Vibe's own tools into the matching Hermes tool call.

Vibe always declares its file and shell tools to the model (``read_file``, ``write_file``, ``edit``,
``bash``), and refuses them by policy here. Models trained on native function calling often use
them anyway, most of all when a Hermes tool has the same name. Such a call is what the model meant
to do, so when Hermes offers the equivalent tool, the call goes to Hermes instead of being lost.

Vibe reports the call over ACP in its own projection (Vibe 3.x), e.g. ``read_file`` as
``{"filePath", "offset" (1-based), "limit"}`` and ``edit`` as ``{"filePath", "oldString",
"newString", "replaceAll"}``. Arguments are mapped onto the Hermes tool's parameter schema; a call
whose required parameters cannot be filled is not translated.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

#: Vibe tool -> Hermes tools that do the same thing, in order of preference.
EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "read_file": ("read_file",),
    "write_file": ("write_file",),
    "edit": ("patch", "edit", "edit_file"),
    "bash": ("terminal", "bash", "shell"),
}

#: Vibe argument -> Hermes parameter names to try, before the argument's own name and snake_case.
_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "filePath": ("path", "file_path"),
    "file_path": ("path",),
    "oldString": ("old_string",),
    "newString": ("new_string",),
    "replaceAll": ("replace_all",),
    "timeout_seconds": ("timeout",),
}

#: Values Vibe fills in itself when the model left the argument out.
_VIBE_DEFAULTS: dict[str, dict[str, Any]] = {
    "read_file": {"limit": 2000},
}


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name).lower()


def translate(vibe_name: str, raw_input: Any, schemas: Mapping[str, Mapping[str, Any]]) -> tuple[str, str] | None:
    """``(hermes_name, arguments_json)`` for a native tool call, or None when Hermes has no equivalent.

    Matches offered Hermes tool names directly (Vibe 3.2+ reports native calls to Hermes tools such as
    ``tool_describe`` or ``skill_view`` over ACP with their original name and ``rawInput``), and maps
    Vibe's built-in file/shell tools via :data:`EQUIVALENTS`. ``schemas`` maps each Hermes tool name to
    its JSON parameter schema.
    """
    if raw_input is None:
        raw_input = {}
    if not isinstance(raw_input, Mapping):
        return None
    exact = vibe_name in schemas
    target = vibe_name if exact else next((name for name in EQUIVALENTS.get(vibe_name, ()) if name in schemas), None)
    if target is None:
        return None
    schema = schemas[target] or {}
    properties = schema.get("properties")
    properties = properties if isinstance(properties, Mapping) else {}
    allow_extra = exact and (not properties or bool(schema.get("additionalProperties")))
    defaults = _VIBE_DEFAULTS.get(vibe_name, {})
    arguments: dict[str, Any] = {}
    for key, value in raw_input.items():
        if value is None or defaults.get(key, object()) == value:
            continue
        candidates = (key, *_KEY_ALIASES.get(key, ()), _snake(key))
        name = next((c for c in candidates if c in properties), None)
        if name is None:
            if allow_extra:
                name = key
            elif not properties:
                name = _snake(key)
        if name is not None and name not in arguments:
            arguments[name] = value
    required = schema.get("required")
    if isinstance(required, list) and any(r not in arguments for r in required if isinstance(r, str)):
        return None
    return target, json.dumps(arguments, ensure_ascii=False)
