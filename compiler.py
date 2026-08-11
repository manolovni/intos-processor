from typing import Any

from tokens import count_tokens
from transforms import (
    canonical_json,
    data_to_hybrid_tsv,
    to_minified_json,
    validate_hybrid_tsv,
)


def compile_json_document(data: Any, model: str | None = None) -> dict:
    """
    Compile information-plane JSON for an LLM to read.

    V0.7 candidate strategy:
      minified JSON
        vs
      recursive hybrid typed TSV

    The typed-TSV candidate is accepted only when:
      1. it round-trips exactly to the source JSON, and
      2. the target tokenizer says it is smaller.
    """
    baseline_text = to_minified_json(data)
    baseline_tokens = count_tokens(baseline_text, model)

    candidate = data_to_hybrid_tsv(data)
    if candidate is None:
        return {
            "output": baseline_text,
            "transform": "minified_json",
            "tokens_before": baseline_tokens,
            "tokens_after": baseline_tokens,
            "tokens_saved": 0,
            "compression_ratio": 0.0,
            "valid": True,
            "regions": [],
            "reason": "no_safe_tsv_candidate",
        }

    hybrid_text, regions = candidate
    hybrid_tokens = count_tokens(hybrid_text, model)
    valid = validate_hybrid_tsv(data, hybrid_text)

    if not valid or hybrid_tokens >= baseline_tokens:
        return {
            "output": baseline_text,
            "transform": "minified_json",
            "tokens_before": baseline_tokens,
            "tokens_after": baseline_tokens,
            "tokens_saved": 0,
            "compression_ratio": 0.0,
            "valid": valid,
            "regions": regions,
            "reason": (
                "validation_failed"
                if not valid
                else "hybrid_tsv_not_smaller"
            ),
        }

    saved = baseline_tokens - hybrid_tokens

    # The comparison above already implies semantic equality through the
    # round-trip validator. Keep this explicit assertion local to development.
    assert valid

    return {
        "output": hybrid_text,
        "transform": "hybrid_tsv",
        "tokens_before": baseline_tokens,
        "tokens_after": hybrid_tokens,
        "tokens_saved": saved,
        "compression_ratio": (
            round(saved / baseline_tokens, 4)
            if baseline_tokens
            else 0.0
        ),
        "valid": True,
        "regions": regions,
        "reason": "compressed",
    }
