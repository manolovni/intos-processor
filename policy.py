from typing import Any


CONTROL_PLANE_KEYS = {
    "tools",
    "tool_choice",
    "tool_calls",
    "functions",
    "function_call",
    "arguments",
    "parameters",
    "response_format",
    "json_schema",
    "input_schema",
    "output_schema",
    "schema",
    "strict",
}


def _path_string(parts: list[Any]) -> str:
    if not parts:
        return "$"

    out = "$"
    for part in parts:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}"
    return out


def is_control_plane_path(path: list[Any]) -> bool:
    return any(
        isinstance(part, str) and part in CONTROL_PLANE_KEYS
        for part in path
    )


def describe_control_region(path: list[Any]) -> dict:
    return {
        "path": _path_string(path),
        "reason": "control_plane_preserved",
    }
