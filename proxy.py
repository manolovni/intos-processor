import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse
from litellm import acompletion

from compressor import compress


load_dotenv(override=True)

logger = logging.getLogger("intos.processor")

# Optional defaults. Request-level values remain authoritative.
DEFAULT_PROVIDER = os.getenv("PROVIDER") or None
DEFAULT_MODEL = os.getenv("MODEL") or None
DEFAULT_REASONING_EFFORT = os.getenv("REASONING") or None
DEFAULT_BASE_URL = os.getenv("BASE_URL") or None

# Optional generic upstream credential.
# If omitted, INTOS forwards the caller's Bearer token when one is present.
# If neither exists, LiteLLM may resolve provider credentials from its normal
# provider-specific environment variables.
DEFAULT_API_KEY = os.getenv("API_KEY") or None


# Common LiteLLM provider prefixes. This lets model IDs containing "/" (for
# example NousResearch/Hermes-4-70B) still be treated as model IDs rather than
# accidentally being mistaken for an explicit provider/model route.
_PROVIDER_PREFIXES = {
    "openai",
    "anthropic",
    "azure",
    "azure_ai",
    "bedrock",
    "vertex_ai",
    "gemini",
    "ollama",
    "ollama_chat",
    "groq",
    "mistral",
    "cohere",
    "together_ai",
    "fireworks_ai",
    "deepseek",
    "xai",
    "openrouter",
    "huggingface",
    "replicate",
    "watsonx",
    "perplexity",
}


def _has_explicit_provider(model: str) -> bool:
    if "/" not in model:
        return False

    prefix = model.split("/", 1)[0]
    return prefix in _PROVIDER_PREFIXES


def _resolve_model(model: str) -> str:
    """
    Resolve a caller/model default into LiteLLM's provider/model form.

    Examples:
      PROVIDER=openai, model=gpt-5.6-sol
        -> openai/gpt-5.6-sol

      PROVIDER=openai, model=NousResearch/Hermes-4-70B, BASE_URL=...
        -> openai/NousResearch/Hermes-4-70B

      model=anthropic/claude-...
        -> anthropic/claude-...

      PROVIDER unset, model=<anything>
        -> unchanged
    """
    if _has_explicit_provider(model):
        return model

    if DEFAULT_PROVIDER:
        return f"{DEFAULT_PROVIDER}/{model}"

    return model


def _bearer_token(request: Request) -> str | None:
    auth = request.headers.get("authorization")
    if not auth:
        return None

    prefix = "bearer "
    if auth.lower().startswith(prefix):
        token = auth[len(prefix):].strip()
        return token or None

    return None


def _jsonable(value: Any):
    if hasattr(value, "model_dump"):
        return value.model_dump(exclude_none=True)

    if isinstance(value, dict):
        return value

    if hasattr(value, "dict"):
        return value.dict()

    return value


def _compression_headers(stats: dict) -> dict[str, str]:
    if stats.get("mode") != "request_scan":
        return {}

    before = int(stats.get("content_tokens_before", 0) or 0)
    after = int(stats.get("content_tokens_after", 0) or 0)
    saved = int(stats.get("content_tokens_saved", 0) or 0)
    ratio = float(stats.get("content_compression_ratio", 0.0) or 0.0)

    return {
        "X-Intos-Tokens-Before": str(before),
        "X-Intos-Tokens-After": str(after),
        "X-Intos-Tokens-Saved": str(saved),
        "X-Intos-Compression-Ratio": f"{ratio:.4f}",
    }


def _log_stats(stats: dict, model: str):
    if stats.get("mode") != "request_scan":
        return

    logger.info(
        "model=%s content_tokens=%s->%s saved=%s ratio=%.2f%% segments=%s",
        model,
        stats.get("content_tokens_before", 0),
        stats.get("content_tokens_after", 0),
        stats.get("content_tokens_saved", 0),
        float(stats.get("content_compression_ratio", 0.0)) * 100,
        stats.get("segments_applied", 0),
    )


def _prepare_request(payload: dict) -> tuple[dict, dict]:
    """
    Fail-open compression.

    Any compressor exception returns the original request unchanged.
    """
    try:
        stats = compress(payload)
        output = stats.get("output")

        if stats.get("mode") == "request_scan" and isinstance(output, dict):
            return output, stats

    except Exception:
        logger.exception("compression failed; forwarding original request")

    return payload, {
        "mode": "request_scan",
        "output": payload,
        "segments_found": 0,
        "segments_applied": 0,
        "content_tokens_before": 0,
        "content_tokens_after": 0,
        "content_tokens_saved": 0,
        "content_compression_ratio": 0.0,
        "compression_failed": True,
    }


def _apply_gateway_defaults(payload: dict) -> tuple[dict, str]:
    """
    Apply optional deployment defaults without overriding caller choices.

    MODEL and REASONING are only fallbacks. A model supplied in the request
    remains authoritative.
    """
    model = payload.get("model") or DEFAULT_MODEL

    if not isinstance(model, str) or not model:
        raise ValueError(
            "model is required. Pass model in the request or set MODEL in .env."
        )

    payload = dict(payload)
    payload["model"] = model

    if "reasoning_effort" not in payload and DEFAULT_REASONING_EFFORT:
        payload["reasoning_effort"] = DEFAULT_REASONING_EFFORT

    return payload, model


def _apply_upstream_config(params: dict, request: Request) -> dict:
    """
    Add deployment-level upstream routing/authentication.

    Credential precedence:
      1. API_KEY from .env
      2. incoming Authorization: Bearer ...
      3. no explicit key (LiteLLM may use provider-specific env credentials)
    """
    params = dict(params)

    if DEFAULT_BASE_URL:
        params["api_base"] = DEFAULT_BASE_URL

    api_key = DEFAULT_API_KEY or _bearer_token(request)
    if api_key:
        params["api_key"] = api_key

    return params


async def chat_completions(request: Request):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "Request body must be valid JSON.",
                    "type": "invalid_request_error",
                }
            },
        )

    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": "Request body must be a JSON object.",
                    "type": "invalid_request_error",
                }
            },
        )

    try:
        payload, model = _apply_gateway_defaults(payload)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": str(exc),
                    "type": "invalid_request_error",
                }
            },
        )

    processed, stats = _prepare_request(payload)

    params = dict(processed)
    params["model"] = _resolve_model(model)
    params = _apply_upstream_config(params, request)

    headers = _compression_headers(stats)
    _log_stats(stats, params["model"])

    try:
        if payload.get("stream") is True:
            params["stream"] = True
            stream = await acompletion(**params)

            async def event_stream():
                try:
                    async for chunk in stream:
                        data = _jsonable(chunk)
                        yield "data: " + json.dumps(
                            data,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ) + "\n\n"

                    yield "data: [DONE]\n\n"

                except Exception as exc:
                    error = {
                        "error": {
                            "message": str(exc),
                            "type": "upstream_stream_error",
                        }
                    }
                    yield "data: " + json.dumps(
                        error,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ) + "\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={
                    **headers,
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        params["stream"] = False
        response = await acompletion(**params)

        return JSONResponse(
            content=_jsonable(response),
            headers=headers,
        )

    except Exception as exc:
        status_code = getattr(exc, "status_code", 502)
        if (
            not isinstance(status_code, int)
            or status_code < 400
            or status_code > 599
        ):
            status_code = 502

        return JSONResponse(
            status_code=status_code,
            content={
                "error": {
                    "message": str(exc),
                    "type": exc.__class__.__name__,
                }
            },
            headers=headers,
        )
