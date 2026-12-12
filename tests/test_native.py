from __future__ import annotations

import json

from vibe_bridge.native import translate

HERMES = {
    "read_file": {"type": "object", "properties": {"path": {}, "offset": {}, "limit": {}}, "required": ["path"]},
    "write_file": {"type": "object", "properties": {"path": {}, "content": {}}, "required": ["path", "content"]},
    "patch": {"type": "object", "properties": {"path": {}, "old_string": {}, "new_string": {}, "replace_all": {}},
              "required": ["path", "old_string", "new_string"]},
    "terminal": {"type": "object", "properties": {"command": {}, "timeout": {}}, "required": ["command"]},
}


def call(name, raw, schemas=HERMES):
    out = translate(name, raw, schemas)
    return None if out is None else (out[0], json.loads(out[1]))


def test_vibe_acp_projections_map_to_hermes_tools():
    assert call("read_file", {"filePath": "a.txt", "offset": None, "limit": 2000}) == ("read_file", {"path": "a.txt"})
    assert call("read_file", {"filePath": "a.txt", "offset": 6, "limit": 7}) == (
        "read_file", {"path": "a.txt", "offset": 6, "limit": 7})
    assert call("write_file", {"filePath": "c.txt", "content": ""}) == ("write_file", {"path": "c.txt", "content": ""})
    assert call("edit", {"filePath": "d.py", "oldString": "a", "newString": "b", "replaceAll": True}) == (
        "patch", {"path": "d.py", "old_string": "a", "new_string": "b", "replace_all": True})
    assert call("bash", {"command": "ls", "timeout_seconds": 30}) == ("terminal", {"command": "ls", "timeout": 30})


def test_no_equivalent_or_missing_required_is_not_translated():
    assert call("bash", {"command": "ls"}, {"read_file": HERMES["read_file"]}) is None
    assert call("skill", {"name": "x"}) is None
    assert call("write_file", {"filePath": "c.txt"}) is None  # no content: Hermes would reject it
    assert call("read_file", "not a mapping") is None


def test_unknown_arguments_are_dropped_and_schema_names_win():
    schemas = {"edit_file": {"type": "object", "properties": {"file_path": {}, "old_string": {}, "new_string": {}}}}
    assert call("edit", {"filePath": "x", "oldString": "a", "newString": "b", "replaceAll": False}, schemas) == (
        "edit_file", {"file_path": "x", "old_string": "a", "new_string": "b"})


def test_direct_hermes_tools_called_natively_are_forwarded():
    schemas = {
        "tool_describe": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        "skills_list": {"type": "object", "properties": {}},
        "tool_call": {"type": "object", "properties": {"name": {}, "arguments": {}}, "required": ["name"]},
        "custom_open": {"type": "object", "properties": {"filePath": {}}, "additionalProperties": True},
    }
    assert call("tool_describe", {"name": "terminal"}, schemas) == ("tool_describe", {"name": "terminal"})
    assert call("skills_list", None, schemas) == ("skills_list", {})
    assert call("skills_list", {}, schemas) == ("skills_list", {})
    assert call("tool_call", {"name": "foo", "arguments": {"x": 1}}, schemas) == (
        "tool_call", {"name": "foo", "arguments": {"x": 1}})
    assert call("custom_open", {"filePath": "a.py", "extraArg": 42}, schemas) == (
        "custom_open", {"filePath": "a.py", "extraArg": 42})
    assert call("tool_describe", {}, schemas) is None  # missing required "name"
    assert call("unoffered_tool", {"x": 1}, schemas) is None
