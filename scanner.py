import json
import re
from copy import deepcopy
from typing import Any

from compiler import compile_json_document
from policy import describe_control_region, is_control_plane_path
from tokens import count_string_tokens, count_tokens
from transforms import to_minified_json


JSON_FENCE_RE = re.compile(
    r"```(?:json|JSON)\s*\n?(.*?)\n?```",
    re.DOTALL,
)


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


def _try_parse_full_json(text: str):
    stripped = text.strip()

    if not stripped or stripped[0] not in "[{":
        return None

    try:
        return json.loads(stripped)
    except Exception:
        return None


def _compress_full_json_string(
    text: str,
    path: list[Any],
    model: str | None,
):
    parsed = _try_parse_full_json(text)

    if parsed is None:
        return None

    result = compile_json_document(parsed, model)

    before = count_tokens(text, model)
    after_candidate = count_tokens(result["output"], model)

    if result["valid"] and after_candidate < before:
        output = result["output"]
        applied = True
        after = after_candidate
        saved = before - after
    else:
        output = text
        applied = False
        after = before
        saved = 0

    regions = [
        {
            **region,
            "path": _path_string(path) + "::json" + region["path"][1:],
        }
        for region in result["regions"]
    ]

    return {
        "output": output,
        "segment": {
            "path": _path_string(path),
            "kind": "informational_json_string",
            "applied": applied,
            "tokens_before": before,
            "tokens_after": after,
            "tokens_saved": saved,
            "compression_ratio": (
                round(saved / before, 4) if before else 0.0
            ),
            "valid": result["valid"],
            "regions": regions,
        },
    }


def _compress_json_fences(
    text: str,
    path: list[Any],
    model: str | None,
):
    matches = list(JSON_FENCE_RE.finditer(text))
    if not matches:
        return None

    cursor = 0
    pieces = []
    regions = []
    applied_blocks = 0

    for fence_index, match in enumerate(matches, start=1):
        pieces.append(text[cursor:match.start()])

        inner = match.group(1)
        parsed = _try_parse_full_json(inner)

        if parsed is None:
            pieces.append(match.group(0))
            cursor = match.end()
            continue

        result = compile_json_document(parsed, model)
        candidate = result["output"]

        if result["valid"] and count_tokens(candidate, model) < count_tokens(inner, model):
            fence = "text" if result.get("transform") == "hybrid_tsv" else "json"
            pieces.append(f"```{fence}\n" + candidate + "\n```")
            applied_blocks += 1

            for region in result["regions"]:
                regions.append(
                    {
                        **region,
                        "path": (
                            _path_string(path)
                            + f"::fence[{fence_index}]"
                            + region["path"][1:]
                        ),
                    }
                )
        else:
            pieces.append(match.group(0))

        cursor = match.end()

    pieces.append(text[cursor:])
    output = "".join(pieces)

    before = count_tokens(text, model)
    after = count_tokens(output, model)

    if applied_blocks == 0 or after >= before:
        return {
            "output": text,
            "segment": {
                "path": _path_string(path),
                "kind": "informational_json_fence",
                "applied": False,
                "tokens_before": before,
                "tokens_after": before,
                "tokens_saved": 0,
                "compression_ratio": 0.0,
                "valid": True,
                "regions": regions,
            },
        }

    saved = before - after

    return {
        "output": output,
        "segment": {
            "path": _path_string(path),
            "kind": "informational_json_fence",
            "applied": True,
            "tokens_before": before,
            "tokens_after": after,
            "tokens_saved": saved,
            "compression_ratio": (
                round(saved / before, 4) if before else 0.0
            ),
            "valid": True,
            "regions": regions,
        },
    }


def scan_request(payload: Any, model: str | None = None) -> dict:
    original = deepcopy(payload)
    segments = []
    preserved_control_regions = []

    def walk(value: Any, path: list[Any]) -> Any:
        if is_control_plane_path(path):
            if not any(
                r["path"] == _path_string(path)
                for r in preserved_control_regions
            ):
                preserved_control_regions.append(describe_control_region(path))
            return value

        if isinstance(value, str):
            full = _compress_full_json_string(value, path, model)
            if full is not None:
                segments.append(full["segment"])
                return full["output"]

            fenced = _compress_json_fences(value, path, model)
            if fenced is not None:
                segments.append(fenced["segment"])
                return fenced["output"]

            return value

        if isinstance(value, dict):
            output = {}
            for key, child in value.items():
                child_path = path + [key]

                if is_control_plane_path(child_path):
                    preserved_control_regions.append(
                        describe_control_region(child_path)
                    )
                    output[key] = child
                else:
                    output[key] = walk(child, child_path)

            return output

        if isinstance(value, list):
            return [
                walk(child, path + [index])
                for index, child in enumerate(value)
            ]

        return value

    output = walk(deepcopy(payload), [])

    before_strings = count_string_tokens(original, model)
    after_strings = count_string_tokens(output, model)
    saved_strings = before_strings - after_strings

    wire_before = count_tokens(to_minified_json(original), model)
    wire_after = count_tokens(to_minified_json(output), model)

    deduped_control = []
    seen = set()
    for region in preserved_control_regions:
        if region["path"] not in seen:
            seen.add(region["path"])
            deduped_control.append(region)

    return {
        "output": output,
        "segments": segments,
        "segments_found": len(segments),
        "segments_applied": sum(1 for s in segments if s["applied"]),
        "preserved_control_regions": deduped_control,
        "content_tokens_before": before_strings,
        "content_tokens_after": after_strings,
        "content_tokens_saved": saved_strings,
        "content_compression_ratio": (
            round(saved_strings / before_strings, 4)
            if before_strings
            else 0.0
        ),
        "wire_json_tokens_before": wire_before,
        "wire_json_tokens_after": wire_after,
        "wire_json_tokens_saved": wire_before - wire_after,
    }
