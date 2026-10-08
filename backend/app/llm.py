import time
from functools import lru_cache
from typing import Literal, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from app.config import get_settings

T = TypeVar("T", bound=BaseModel)

Effort = Literal["low", "medium", "high"]

# Overloaded, rate limited, or briefly down: worth trying the next model.
TRANSIENT_CODES = {429, 500, 503, 504}

# A model that returned 429 is skipped for this long before being tried again.
QUOTA_COOLDOWN_SECONDS = 600
_cooldown_until: dict[str, float] = {}


class MissingCredentials(RuntimeError):
    pass


class LLMError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


@lru_cache
def get_client() -> genai.Client:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise MissingCredentials(
            "GEMINI_API_KEY is not set. Add it to .env and restart the backend."
        )
    # Keep SDK retries short: an overloaded model should hand off to the
    # fallback list quickly rather than sit in exponential backoff.
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            # 429 is left out: retrying an exhausted quota only wastes time.
            retry_options=types.HttpRetryOptions(
                attempts=2, initial_delay=1.0, http_status_codes=[500, 502, 503, 504]
            )
        ),
    )


def _strict_schema(model: type[BaseModel]) -> dict:
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})
    schema = _inline(schema, defs)
    _tighten(schema)
    return schema


def _inline(node: object, defs: dict) -> object:
    """Splice $defs in place so the schema is a single self-contained tree."""
    if isinstance(node, dict):
        if "$ref" in node:
            name = node["$ref"].rsplit("/", 1)[-1]
            return _inline(defs[name], defs)
        return {key: _inline(value, defs) for key, value in node.items()}
    if isinstance(node, list):
        return [_inline(item, defs) for item in node]
    return node


def _tighten(node: object) -> None:
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list(node["properties"].keys())
        for value in node.values():
            _tighten(value)
    elif isinstance(node, list):
        for item in node:
            _tighten(item)


def structured_call(
    *,
    model: str,
    system: str,
    prompt: str,
    output_model: type[T],
    effort: Effort = "high",
    max_tokens: int = 16000,
) -> T:
    """Single Gemini call constrained to `output_model`'s JSON schema."""
    config = types.GenerateContentConfig(
        system_instruction=system,
        max_output_tokens=max_tokens,
        response_mime_type="application/json",
        response_json_schema=_strict_schema(output_model),
        thinking_config=types.ThinkingConfig(thinking_level=effort),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    ordered = [model, *(m for m in get_settings().fallback_models if m != model)]
    now = time.monotonic()
    # Skip models that recently ran out of quota, unless that leaves nothing to try.
    candidates = [m for m in ordered if _cooldown_until.get(m, 0) <= now] or ordered
    for attempt, name in enumerate(candidates):
        try:
            response = get_client().models.generate_content(
                model=name, contents=prompt, config=config
            )
            break
        except errors.APIError as exc:
            if exc.code == 429:
                _cooldown_until[name] = time.monotonic() + QUOTA_COOLDOWN_SECONDS
            transient = exc.code in TRANSIENT_CODES
            if transient and attempt < len(candidates) - 1:
                continue
            status = 429 if exc.code == 429 else 502
            raise LLMError(
                f"Gemini API error ({exc.code}) from {name}: {exc.message}", status
            ) from exc

    if not response.text:
        reason = response.candidates[0].finish_reason if response.candidates else "unknown"
        raise LLMError(f"Gemini returned no content (finish reason: {reason}).")
    try:
        return output_model.model_validate_json(response.text)
    except ValidationError as exc:
        raise LLMError(f"Gemini returned malformed JSON for {output_model.__name__}.") from exc
