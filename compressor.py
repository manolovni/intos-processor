from typing import Any

from compiler import compile_json_document
from scanner import scan_request


def looks_like_llm_request(data: Any) -> bool:
    if not isinstance(data, dict):
        return False

    envelope_keys = {"messages", "input", "tools"}
    return "model" in data and bool(envelope_keys.intersection(data.keys()))


def compress(data: Any, model: str | None = None) -> dict:
    if model is None and isinstance(data, dict):
        candidate_model = data.get("model")
        if isinstance(candidate_model, str):
            model = candidate_model

    if looks_like_llm_request(data):
        return {
            "mode": "request_scan",
            **scan_request(data, model),
        }

    result = compile_json_document(data, model)

    return {
        "mode": "structured_data",
        "transform": result["transform"],
        **result,
    }
