from typing import Any

import tiktoken

DEFAULT_ENCODING = "o200k_base"
FALLBACK_ENCODING = "cl100k_base"


def count_tokens(text: str, model: str | None = None) -> int:
    try:
        if model:
            return len(tiktoken.encoding_for_model(model).encode(text))
    except Exception:
        # New model names can arrive before tiktoken knows their aliases.
        # Modern GPT-family models are better approximated by o200k_base than
        # by the old cl100k fallback.
        pass

    try:
        encoding = tiktoken.get_encoding(DEFAULT_ENCODING)
    except Exception:
        encoding = tiktoken.get_encoding(FALLBACK_ENCODING)

    return len(encoding.encode(text))


def count_string_tokens(value: Any, model: str | None = None) -> int:
    if isinstance(value, str):
        return count_tokens(value, model)

    if isinstance(value, dict):
        return sum(count_string_tokens(v, model) for v in value.values())

    if isinstance(value, list):
        return sum(count_string_tokens(v, model) for v in value)

    return 0
