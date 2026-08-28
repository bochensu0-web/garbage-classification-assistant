from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

try:
    from openai import (
        APIConnectionError,
        APIError,
        APITimeoutError,
        AuthenticationError,
        OpenAI,
        RateLimitError,
    )
except ImportError:
    OpenAI = None
    APIConnectionError = APIError = APITimeoutError = AuthenticationError = RateLimitError = Exception

from llm_service.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MAX_RETRIES,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_TIMEOUT,
)

logger = logging.getLogger(__name__)

_client: Any = None
_last_status: dict[str, Any] = {
    "configured": bool(LLM_API_KEY),
    "last_call_ok": False,
    "last_error_type": None,
    "last_error": None,
    "model": LLM_MODEL,
    "base_url": LLM_BASE_URL,
}


@dataclass
class LLMCallResult:
    ok: bool
    content: str | None = None
    status: str = "unavailable"
    error_type: str | None = None
    error: str | None = None
    elapsed_sec: float = 0.0


def _safe_error(exc: Exception) -> str:
    text = str(exc)
    if LLM_API_KEY:
        text = text.replace(LLM_API_KEY, "[REDACTED]")
    return text[:500]


def _classify_error(exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return "auth_failed"
    if isinstance(exc, RateLimitError):
        return "rate_limited"
    if isinstance(exc, APITimeoutError):
        return "timeout"
    if isinstance(exc, APIConnectionError):
        return "connection_error"
    if isinstance(exc, APIError):
        return "api_error"
    return "error"


def _remember(result: LLMCallResult) -> None:
    _last_status.update(
        {
            "configured": bool(LLM_API_KEY),
            "last_call_ok": result.ok,
            "last_error_type": result.status if not result.ok else None,
            "last_error": result.error if not result.ok else None,
            "model": LLM_MODEL,
            "base_url": LLM_BASE_URL,
            "elapsed_sec": result.elapsed_sec,
        }
    )


def _get_client():
    global _client
    if OpenAI is None or not LLM_API_KEY:
        return None
    if _client is None:
        _client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=LLM_TIMEOUT)
    return _client


def get_llm_status() -> dict[str, Any]:
    return dict(_last_status)


def list_models() -> dict[str, Any]:
    client = _get_client()
    if client is None:
        return {"ok": False, "status": "not_configured", "models": []}
    try:
        models = client.models.list()
        ids = [model.id for model in models.data]
        return {"ok": True, "status": "ok", "models": ids}
    except Exception as exc:
        return {
            "ok": False,
            "status": _classify_error(exc),
            "error_type": type(exc).__name__,
            "error": _safe_error(exc),
            "models": [],
        }


def call_llm_result(messages: list[dict], temperature: float = LLM_TEMPERATURE) -> LLMCallResult:
    start = time.time()
    client = _get_client()
    if client is None:
        result = LLMCallResult(ok=False, status="not_configured", error="LLM SDK or API key is unavailable")
        _remember(result)
        return result
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=temperature,
            timeout=LLM_TIMEOUT,
            response_format={"type": "json_object"},
        )
        elapsed = time.time() - start
        usage = response.usage
        logger.info(
            "LLM call ok: model=%s elapsed=%.2fs prompt_tokens=%d completion_tokens=%d",
            LLM_MODEL,
            elapsed,
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
        )
        result = LLMCallResult(ok=True, content=response.choices[0].message.content, status="ok", elapsed_sec=elapsed)
        _remember(result)
        return result
    except Exception as exc:
        elapsed = time.time() - start
        status = _classify_error(exc)
        logger.error("LLM call failed: model=%s elapsed=%.2fs status=%s", LLM_MODEL, elapsed, status)
        result = LLMCallResult(
            ok=False,
            content=None,
            status=status,
            error_type=type(exc).__name__,
            error=_safe_error(exc),
            elapsed_sec=elapsed,
        )
        _remember(result)
        return result


def call_llm(messages: list[dict], temperature: float = LLM_TEMPERATURE) -> str | None:
    result = call_llm_result(messages, temperature)
    return result.content if result.ok else None


def call_llm_with_retry(messages: list[dict], temperature: float = LLM_TEMPERATURE) -> str | None:
    attempts = max(1, int(LLM_MAX_RETRIES))
    last_status = "not_configured"
    for attempt in range(attempts):
        result = call_llm_result(messages, temperature)
        if result.ok:
            return result.content
        last_status = result.status
        if attempt < attempts - 1:
            backoff = min(2.0, 0.5 * (2 ** attempt))
            logger.warning(
                "LLM attempt %d/%d failed status=%s; retrying in %.1fs",
                attempt + 1, attempts, result.status, backoff,
            )
            time.sleep(backoff)
    logger.warning("LLM call failed after %d attempts; last_status=%s", attempts, last_status)
    return None
