"""Configurable async LLM client with GroqCloud (`AsyncGroq`) as primary provider.

Supports:
- ``groq`` (primary): Official Groq Python SDK (`AsyncGroq`) using ``GROQ_API_KEY`` and
  ``GROQ_MODEL`` (default ``openai/gpt-oss-120b``) with strict JSON Schema structured
  outputs, token budgeting, bounded rate-limit retry with backoff, and zero PII logging.
- ``openai_compatible``, ``gemini``, ``anthropic``: Optional secondary providers.
- ``none``: Deterministic grounded KB synthesis (zero external API calls).

Hosted API calls are restricted to synthetic/academic demo usage unless explicitly
authorized, and never transmit patient identifiers.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import random
from typing import Any

import httpx

from app.rag.schemas import build_strict_explanation_json_schema
from app.rag.token_budget import estimate_tokens

logger = logging.getLogger("medixai")

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


class LLMGenerationError(RuntimeError):
    """Raised when an external LLM provider fails, times out, or is misconfigured."""


class LLMRateLimitError(LLMGenerationError):
    """Raised when rate-limit retries are exhausted."""


@dataclass
class LLMGenerationResult:
    """Normalized LLM output plus safe operational token/retry telemetry."""

    content: str
    provider: str
    model: str
    prompt_tokens_est: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    retries_used: int = 0

    def usage_dict(self) -> dict[str, int]:
        out: dict[str, int] = {"prompt_tokens_est": self.prompt_tokens_est, "retries_used": self.retries_used}
        if self.prompt_tokens is not None:
            out["prompt_tokens"] = self.prompt_tokens
        if self.completion_tokens is not None:
            out["completion_tokens"] = self.completion_tokens
        if self.total_tokens is not None:
            out["total_tokens"] = self.total_tokens
        return out


def _parse_retry_after_seconds(headers: Any, default_seconds: float) -> float:
    """Safely parse HTTP Retry-After header without failing on malformed values."""
    if headers is None:
        return default_seconds
    raw = None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        return default_seconds
    if raw is None:
        return default_seconds
    try:
        val = float(str(raw).strip())
        return max(0.25, min(val, 15.0))
    except ValueError:
        return default_seconds


class ConfigurableLLMClient:
    """Async, timeout-bounded, rate-limit-aware client for single-call structured outputs."""

    def __init__(
        self,
        *,
        provider: str = "groq",
        groq_api_key: str = "",
        groq_model: str = DEFAULT_GROQ_MODEL,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        timeout_seconds: float = 25.0,
        max_prompt_tokens: int = 3200,
        max_completion_tokens: int = 4096,
        max_retries: int = 2,
        synthetic_demo_only: bool = True,
        allow_external_in_production: bool = False,
        is_production: bool = False,
        groq_client: Any | None = None,
    ) -> None:
        self.provider = (provider or "none").strip().lower()
        self._groq_api_key = (groq_api_key or "").strip()
        self._groq_model = (groq_model or DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        self._api_key = (api_key or "").strip()
        self._base_url = (base_url or "").strip().rstrip("/")
        self._model = (model or "").strip()
        self._timeout = max(2.0, float(timeout_seconds))
        self.max_prompt_tokens = max(600, int(max_prompt_tokens))
        self.max_completion_tokens = max(300, int(max_completion_tokens))
        self._max_retries = max(0, min(int(max_retries), 4))
        self.synthetic_demo_only = bool(synthetic_demo_only)
        self._allow_external_in_production = bool(allow_external_in_production)
        self._is_production = bool(is_production)
        self._injected_groq_client = groq_client

    @property
    def active_model(self) -> str:
        if self.provider == "groq":
            return self._groq_model
        return self._model

    @property
    def is_blocked_by_production_policy(self) -> bool:
        return self._is_production and not self._allow_external_in_production

    @property
    def is_configured(self) -> bool:
        if self.provider in {"", "none", "disabled"}:
            return False
        if self.is_blocked_by_production_policy:
            return False
        if self.provider == "groq":
            return bool(self._injected_groq_client is not None or self._groq_api_key)
        if self.provider == "openai_compatible":
            return bool(self._model and (self._api_key or self._base_url))
        if self.provider in {"gemini", "anthropic"}:
            return bool(self._api_key and self._model)
        return False

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        strict_schema: dict[str, Any] | None = None,
    ) -> LLMGenerationResult:
        """Execute ONE consolidated structured JSON generation request."""
        if not self.is_configured:
            if self.is_blocked_by_production_policy:
                raise LLMGenerationError(
                    "Hosted LLM calls are disabled in production unless explicitly enabled for synthetic demos."
                )
            raise LLMGenerationError(f"LLM provider '{self.provider}' is not configured.")

        est_prompt = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        if est_prompt > self.max_prompt_tokens + 400:
            raise LLMGenerationError(
                f"Estimated prompt tokens ({est_prompt}) exceed configured budget ({self.max_prompt_tokens})."
            )

        schema = strict_schema or build_strict_explanation_json_schema()

        if self.provider == "groq":
            return await self._call_groq(system_prompt, user_prompt, schema, est_prompt)

        raw = await self.generate_json(system_prompt, user_prompt)
        return LLMGenerationResult(
            content=raw,
            provider=self.provider,
            model=self.active_model,
            prompt_tokens_est=est_prompt,
        )

    async def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        """Legacy helper returning raw JSON string (delegates to provider)."""
        if self.provider == "groq":
            res = await self._call_groq(
                system_prompt,
                user_prompt,
                build_strict_explanation_json_schema(),
                estimate_tokens(system_prompt) + estimate_tokens(user_prompt),
            )
            return res.content

        if not self.is_configured:
            raise LLMGenerationError(f"LLM provider '{self.provider}' is not configured.")

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                if self.provider == "openai_compatible":
                    return await self._call_openai_compatible(client, system_prompt, user_prompt)
                if self.provider == "gemini":
                    return await self._call_gemini(client, system_prompt, user_prompt)
                if self.provider == "anthropic":
                    return await self._call_anthropic(client, system_prompt, user_prompt)
                raise LLMGenerationError(f"Unsupported LLM provider '{self.provider}'.")
        except LLMGenerationError:
            raise
        except httpx.TimeoutException as exc:
            raise LLMGenerationError(f"LLM request timed out after {self._timeout:.0f}s.") from exc
        except Exception as exc:
            logger.warning("External LLM provider '%s' failed (%s)", self.provider, type(exc).__name__)
            raise LLMGenerationError(f"LLM provider error ({type(exc).__name__}).") from exc

    async def _call_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        strict_schema: dict[str, Any],
        est_prompt_tokens: int,
    ) -> LLMGenerationResult:
        try:
            import groq as groq_sdk
            from groq import AsyncGroq
        except ModuleNotFoundError as exc:
            raise LLMGenerationError(
                "Official 'groq' Python SDK is not installed. Run 'pip install groq'."
            ) from exc

        client = self._injected_groq_client
        owns_client = False
        if client is None:
            client = AsyncGroq(
                api_key=self._groq_api_key,
                timeout=self._timeout,
                max_retries=0,  # Explicit retry & Retry-After handling below
            )
            owns_client = True

        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": "clinical_explanation",
                "strict": True,
                "schema": strict_schema,
            },
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        retries_used = 0
        try:
            for attempt in range(self._max_retries + 1):
                try:
                    create_kwargs: dict[str, Any] = {
                        "model": self._groq_model,
                        "messages": messages,
                        "temperature": 0.1,
                        "max_completion_tokens": self.max_completion_tokens,
                        "response_format": response_format,
                    }
                    # Keep reasoning concise on GPT-OSS models so structured JSON fits comfortably
                    # inside free-tier token budgets and completes with low latency.
                    if "gpt-oss" in self._groq_model.lower():
                        create_kwargs["reasoning_effort"] = "low"
                    completion = await client.chat.completions.create(**create_kwargs)
                    choices = getattr(completion, "choices", None) or []
                    msg = getattr(choices[0], "message", None) if choices else None
                    content = getattr(msg, "content", None)
                    if not isinstance(content, str) or not content.strip():
                        raise LLMGenerationError("GroqCloud returned empty message content.")

                    usage = getattr(completion, "usage", None)
                    return LLMGenerationResult(
                        content=content,
                        provider="groq",
                        model=getattr(completion, "model", None) or self._groq_model,
                        prompt_tokens_est=est_prompt_tokens,
                        prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                        completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                        total_tokens=getattr(usage, "total_tokens", None) if usage else None,
                        retries_used=retries_used,
                    )
                except groq_sdk.RateLimitError as exc:
                    if attempt >= self._max_retries:
                        raise LLMRateLimitError(
                            "GroqCloud rate limit exceeded after retries; falling back to KB synthesis."
                        ) from exc
                    retries_used += 1
                    resp = getattr(exc, "response", None)
                    wait_s = _parse_retry_after_seconds(
                        getattr(resp, "headers", None),
                        default_seconds=min(6.0, (2.0**attempt) + random.uniform(0.1, 0.5)),
                    )
                    logger.warning(
                        "GroqCloud rate limit (attempt %d/%d); retrying in %.2fs",
                        attempt + 1,
                        self._max_retries,
                        wait_s,
                    )
                    await asyncio.sleep(wait_s)
                except groq_sdk.APITimeoutError as exc:
                    raise LLMGenerationError(
                        f"GroqCloud request timed out after {self._timeout:.0f}s."
                    ) from exc
                except groq_sdk.APIStatusError as exc:
                    status_code = getattr(exc, "status_code", 0)
                    # Retry transient 5xx responses once/twice within budget
                    if status_code >= 500 and attempt < self._max_retries:
                        retries_used += 1
                        wait_s = min(4.0, (0.8 * (2**attempt)) + random.uniform(0.05, 0.25))
                        await asyncio.sleep(wait_s)
                        continue
                    logger.warning("GroqCloud API status error: HTTP %s", status_code)
                    raise LLMGenerationError(
                        f"GroqCloud API returned HTTP {status_code}."
                    ) from exc
                except groq_sdk.APIConnectionError as exc:
                    raise LLMGenerationError("GroqCloud connection error.") from exc
        finally:
            if owns_client and hasattr(client, "close"):
                try:
                    await client.close()
                except Exception:
                    pass

        raise LLMGenerationError("GroqCloud generation failed unexpectedly.")

    async def _call_openai_compatible(
        self, client: httpx.AsyncClient, system_prompt: str, user_prompt: str
    ) -> str:
        base = self._base_url or "https://api.openai.com/v1"
        url = f"{base}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": 0.1,
            "max_tokens": self.max_completion_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise LLMGenerationError(f"OpenAI-compatible endpoint returned HTTP {resp.status_code}.")
        data = resp.json()
        content = (((data.get("choices") or [{}])[0]).get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMGenerationError("LLM returned empty content.")
        return content

    async def _call_gemini(
        self, client: httpx.AsyncClient, system_prompt: str, user_prompt: str
    ) -> str:
        base = self._base_url or "https://generativelanguage.googleapis.com/v1beta"
        url = f"{base}/models/{self._model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": self.max_completion_tokens,
                "responseMimeType": "application/json",
            },
        }
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise LLMGenerationError(f"Gemini endpoint returned HTTP {resp.status_code}.")
        data = resp.json()
        parts = (((data.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
        text = "".join(str(p.get("text") or "") for p in parts).strip()
        if not text:
            raise LLMGenerationError("Gemini returned empty content.")
        return text

    async def _call_anthropic(
        self, client: httpx.AsyncClient, system_prompt: str, user_prompt: str
    ) -> str:
        base = self._base_url or "https://api.anthropic.com/v1"
        url = f"{base}/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
        }
        payload: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self.max_completion_tokens,
            "temperature": 0.1,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise LLMGenerationError(f"Anthropic endpoint returned HTTP {resp.status_code}.")
        data = resp.json()
        blocks = data.get("content") or []
        text = "".join(
            str(b.get("text") or "") for b in blocks if b.get("type") == "text"
        ).strip()
        if not text:
            raise LLMGenerationError("Anthropic returned empty content.")
        return text
