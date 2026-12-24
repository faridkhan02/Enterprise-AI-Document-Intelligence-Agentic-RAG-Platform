"""LiteLLM Router-backed LLM gateway with controlled retries and fallbacks."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from time import monotonic, perf_counter
from typing import Any

from langchain_core.runnables import Runnable
from langsmith import trace
from litellm import Router
from litellm.exceptions import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    ContextWindowExceededError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from structlog import get_logger

from app.config.config import Settings
from app.utils.custom_logger import LOGGER_NAME

logger = get_logger(LOGGER_NAME)

TRANSIENT_ERRORS = (
    APIConnectionError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
NON_RETRYABLE_ERRORS = (AuthenticationError, BadRequestError, ContextWindowExceededError)


def _error_category(error: Exception) -> str:
    """Returns a safe provider-neutral error category."""
    if isinstance(error, (AuthenticationError,)):
        return "authentication"
    if isinstance(error, (BadRequestError, ContextWindowExceededError)):
        return "validation"
    if isinstance(error, (RateLimitError,)):
        return "rate_limit"
    if isinstance(error, (Timeout, asyncio.TimeoutError)):
        return "timeout"
    if isinstance(error, (APIConnectionError,)):
        return "connection"
    if isinstance(error, (InternalServerError, ServiceUnavailableError)):
        return "provider"
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    return "unknown"


def _status_code(error: Exception) -> int | None:
    """Reads an upstream status code without exposing error text."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)
    return status if isinstance(status, int) else None


def _is_transient(error: Exception) -> bool:
    """Checks whether only a transient failure should be retried."""
    if isinstance(error, NON_RETRYABLE_ERRORS):
        return False
    if isinstance(error, TRANSIENT_ERRORS):
        return True
    return _status_code(error) in (408, 429, 500, 502, 503, 504)


def _content(response: Any) -> str:
    """Extracts answer text from a LiteLLM response or stream chunk."""
    if isinstance(response, Mapping):
        choices = response.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or choice.get("delta") or {}
        content = message.get("content")
    else:
        choices = getattr(response, "choices", None) or []
        choice = choices[0] if choices else None
        message = getattr(choice, "message", None) or getattr(choice, "delta", None)
        content = getattr(message, "content", None)
    return content if isinstance(content, str) else ""


def _usage(response: Any) -> dict[str, int]:
    """Extracts safe token counts when LiteLLM exposes usage."""
    usage = response.get("usage") if isinstance(response, Mapping) else getattr(response, "usage", None)
    if usage is None:
        return {}
    if isinstance(usage, Mapping):
        values = usage
    else:
        values = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
    return {
        key: value
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance((value := values.get(key)), int)
    }


def _response_cost(response: Any) -> float | None:
    """Extracts LiteLLM's estimated response cost without private details."""
    hidden = response.get("_hidden_params") if isinstance(response, Mapping) else getattr(
        response, "_hidden_params", None
    )
    if isinstance(hidden, Mapping):
        cost = hidden.get("response_cost")
    else:
        cost = getattr(response, "response_cost", None)
    return float(cost) if isinstance(cost, (int, float)) else None


class LiteLLMGateway:
    """Centralized Router client with retry, cooldown, and controlled fallback."""

    def __init__(
        self,
        settings: Settings,
        provider: str,
        *,
        router: Router | Any | None = None,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.router = router or self._build_router()
        self._cooldowns: dict[str, float] = {}

    def _build_router(self) -> Router:
        """Creates one Router with one deployment per supported provider."""
        model_list = []
        provider_configs = {
            "nvidia": (
                f"openai/{self.settings.nvidia_chat_model}",
                self.settings.nvidia_api_key,
                self.settings.nvidia_base_url,
            ),
            "groq": (
                f"groq/{self.settings.groq_chat_model}",
                self.settings.groq_api_key,
                None,
            ),
            "google": (
                f"gemini/{self.settings.google_chat_model}",
                self.settings.google_api_key,
                None,
            ),
            "openai": (
                f"openai/{self.settings.openai_chat_model}",
                self.settings.openai_api_key,
                None,
            ),
        }
        required = {
            self.provider,
            *(
                self.settings.llm_gateway_fallback_providers
                if self.settings.llm_gateway_fallback_enabled
                else ()
            ),
        }
        for provider in required:
            model, api_key, api_base = provider_configs[provider]
            params = {"model": model, "api_key": api_key}
            if api_base:
                params["api_base"] = api_base
            model_list.append({"model_name": provider, "litellm_params": params})
        return Router(
            model_list=model_list,
            num_retries=0,
            max_fallbacks=0,
            timeout=self.settings.model_timeout_seconds,
            stream_timeout=self.settings.model_timeout_seconds,
            allowed_fails=3,
            cooldown_time=self.settings.llm_gateway_cooldown_seconds,
            disable_cooldowns=False,
            routing_strategy="simple-shuffle",
        )

    def _providers(self) -> list[str]:
        """Returns the primary provider followed by explicit fallbacks."""
        providers = [self.provider]
        if self.settings.llm_gateway_fallback_enabled:
            providers.extend(
                provider
                for provider in self.settings.llm_gateway_fallback_providers
                if provider != self.provider
            )
        return providers

    def _available_provider(self, provider: str) -> bool:
        """Checks the local provider cooldown before fallback selection."""
        return monotonic() >= self._cooldowns.get(provider, 0)

    def _mark_cooldown(self, provider: str) -> None:
        self._cooldowns[provider] = monotonic() + self.settings.llm_gateway_cooldown_seconds

    def _backoff(self, retry: int) -> float:
        """Calculates capped exponential backoff with jitter."""
        base = self.settings.llm_gateway_backoff_base_seconds * (2 ** retry)
        return min(
            self.settings.llm_gateway_backoff_max_seconds,
            base * random.uniform(0.5, 1.5),
        )

    @contextmanager
    def _observe(self, metadata: dict[str, Any]):
        """Creates a safe LangSmith child run and updates operational metadata."""
        with trace("llm_gateway", run_type="llm", metadata=metadata) as run:
            yield run

    @asynccontextmanager
    async def _observe_async(self, metadata: dict[str, Any]):
        """Creates a safe async LangSmith child run."""
        async with trace("llm_gateway", run_type="llm", metadata=metadata) as run:
            yield run

    def _log_request(self, metadata: dict[str, Any]) -> None:
        logger.info("llm_gateway_request", **metadata)

    def _log_failure(self, metadata: dict[str, Any], error: Exception) -> None:
        safe_metadata = {
            **metadata,
            "error_category": _error_category(error),
            "error_type": type(error).__name__,
        }
        logger.warning(
            "llm_gateway_request_failed",
            **safe_metadata,
        )

    def invoke(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        """Runs a non-streaming request with retries and optional fallback."""
        started = perf_counter()
        metadata = {
            "provider": self.provider,
            "model": self._model_name(),
            "retry_count": 0,
            "fallback_count": 0,
        }
        try:
            with self._observe(metadata) as run:
                result, retry_count, fallback_count, actual_provider = asyncio.run(
                    self._ainvoke(messages, kwargs)
                )
                metadata.update(
                    latency_ms=round((perf_counter() - started) * 1000, 1),
                    token_usage=_usage(result),
                    estimated_cost=_response_cost(result),
                    retry_count=retry_count,
                    fallback_count=fallback_count,
                    provider=actual_provider,
                    model=self._model_name(actual_provider),
                )
                run.metadata.update(metadata)
                self._log_request(metadata)
                return _content(result)
        except Exception as error:
            metadata.update(
                latency_ms=round((perf_counter() - started) * 1000, 1),
                error_category=_error_category(error),
            )
            self._log_failure(metadata, error)
            raise

    async def ainvoke(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        """Runs an async non-streaming request."""
        started = perf_counter()
        metadata = {
            "provider": self.provider,
            "model": self._model_name(),
            "retry_count": 0,
            "fallback_count": 0,
        }
        try:
            async with self._observe_async(metadata) as run:
                result, retry_count, fallback_count, actual_provider = await self._ainvoke(
                    messages, kwargs,
                )
                metadata.update(
                    latency_ms=round((perf_counter() - started) * 1000, 1),
                    token_usage=_usage(result),
                    estimated_cost=_response_cost(result),
                    retry_count=retry_count,
                    fallback_count=fallback_count,
                    provider=actual_provider,
                    model=self._model_name(actual_provider),
                )
                run.metadata.update(metadata)
                self._log_request(metadata)
                return _content(result)
        except Exception as error:
            metadata.update(
                latency_ms=round((perf_counter() - started) * 1000, 1),
                error_category=_error_category(error),
            )
            self._log_failure(metadata, error)
            raise

    async def _ainvoke(
        self, messages: list[dict[str, Any]], kwargs: dict[str, Any],
    ) -> tuple[Any, int, int, str]:
        """Retries the primary provider, then explicit fallbacks."""
        deadline = self.settings.llm_gateway_request_deadline_seconds
        async with asyncio.timeout(deadline):
            return await self._invoke_with_fallbacks(messages, kwargs)

    async def _invoke_with_fallbacks(
        self, messages: list[dict[str, Any]], kwargs: dict[str, Any],
    ) -> tuple[Any, int, int, str]:
        last_error: Exception | None = None
        retry_count = 0
        fallback_count = 0
        for provider in self._providers():
            if not self._available_provider(provider):
                continue
            if provider != self.provider:
                fallback_count += 1
            for retry in range(self.settings.model_max_retries + 1):
                try:
                    result = await self.router.acompletion(
                        model=provider,
                        messages=messages,
                        stream=False,
                        timeout=self.settings.model_timeout_seconds,
                        disable_fallbacks=True,
                        **kwargs,
                    )
                    return result, retry_count, fallback_count, provider
                except asyncio.CancelledError:
                    raise
                except Exception as error:
                    last_error = error
                    self._mark_cooldown(provider)
                    if not _is_transient(error):
                        raise
                    if retry == self.settings.model_max_retries:
                        break
                    retry_count += 1
                    await asyncio.sleep(self._backoff(retry))
        if last_error is not None:
            raise last_error
        raise TimeoutError("No gateway provider is currently available")

    def stream(self, messages: list[dict[str, Any]], **kwargs: Any) -> Iterator[str]:
        """Streams sync chunks with fallback only before the first token."""
        started = perf_counter()
        first_token_at: float | None = None
        deadline_at = monotonic() + self.settings.llm_gateway_request_deadline_seconds
        metadata = {
            "provider": self.provider,
            "model": self._model_name(),
            "retry_count": 0,
            "fallback_count": 0,
        }
        try:
            with self._observe(metadata) as run:
                delivered = False
                retry_count = 0
                for provider in self._providers():
                    if not self._available_provider(provider):
                        continue
                    if provider != self.provider:
                        metadata["fallback_count"] += 1
                    metadata.update(
                        provider=provider,
                        model=self._model_name(provider),
                    )
                    for retry in range(self.settings.model_max_retries + 1):
                        try:
                            remaining = deadline_at - monotonic()
                            if remaining <= 0:
                                raise TimeoutError("LLM gateway request deadline exceeded")
                            response = self.router.completion(
                                model=provider,
                                messages=messages,
                                stream=True,
                                timeout=min(self.settings.model_timeout_seconds, remaining),
                                disable_fallbacks=True,
                                **kwargs,
                            )
                            for chunk in response:
                                text = _content(chunk)
                                if text:
                                    delivered = True
                                    if first_token_at is None:
                                        first_token_at = perf_counter()
                                    yield text
                                if monotonic() >= deadline_at:
                                    raise TimeoutError("LLM gateway request deadline exceeded")
                            metadata.update(
                                latency_ms=round((perf_counter() - started) * 1000, 1),
                                ttft_ms=round(
                                    (first_token_at - started) * 1000, 1
                                ) if first_token_at else None,
                                retry_count=retry_count,
                            )
                            run.metadata.update(metadata)
                            self._log_request(metadata)
                            return
                        except asyncio.CancelledError:
                            raise
                        except Exception as error:
                            if delivered or not _is_transient(error):
                                raise
                            self._mark_cooldown(provider)
                            if retry == self.settings.model_max_retries:
                                break
                            retry_count += 1
                            import time

                            time.sleep(self._backoff(retry))
                raise TimeoutError("No gateway provider is currently available")
        except Exception as error:
            metadata.update(
                latency_ms=round((perf_counter() - started) * 1000, 1),
                error_category=_error_category(error),
            )
            self._log_failure(metadata, error)
            raise

    async def astream(
        self, messages: list[dict[str, Any]], **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Streams async chunks with fallback only before the first token."""
        started = perf_counter()
        first_token_at: float | None = None
        metadata = {
            "provider": self.provider,
            "model": self._model_name(),
            "retry_count": 0,
            "fallback_count": 0,
        }
        try:
            async with self._observe_async(metadata) as run:
                async with asyncio.timeout(self.settings.llm_gateway_request_deadline_seconds):
                    delivered = False
                    retry_count = 0
                    for provider in self._providers():
                        if not self._available_provider(provider):
                            continue
                        if provider != self.provider:
                            metadata["fallback_count"] += 1
                        metadata.update(
                            provider=provider,
                            model=self._model_name(provider),
                        )
                        for retry in range(self.settings.model_max_retries + 1):
                            try:
                                response = await self.router.acompletion(
                                    model=provider,
                                    messages=messages,
                                    stream=True,
                                    timeout=self.settings.model_timeout_seconds,
                                    disable_fallbacks=True,
                                    **kwargs,
                                )
                                async for chunk in response:
                                    text = _content(chunk)
                                    if text:
                                        delivered = True
                                        if first_token_at is None:
                                            first_token_at = perf_counter()
                                        yield text
                                metadata.update(
                                    latency_ms=round((perf_counter() - started) * 1000, 1),
                                    ttft_ms=round(
                                        (first_token_at - started) * 1000, 1
                                    ) if first_token_at else None,
                                    retry_count=retry_count,
                                )
                                run.metadata.update(metadata)
                                self._log_request(metadata)
                                return
                            except asyncio.CancelledError:
                                raise
                            except Exception as error:
                                if delivered or not _is_transient(error):
                                    raise
                                self._mark_cooldown(provider)
                                if retry == self.settings.model_max_retries:
                                    break
                                retry_count += 1
                                await asyncio.sleep(self._backoff(retry))
                    raise TimeoutError("No gateway provider is currently available")
        except Exception as error:
            metadata.update(
                latency_ms=round((perf_counter() - started) * 1000, 1),
                error_category=_error_category(error),
            )
            self._log_failure(metadata, error)
            raise

    def _model_name(self, provider: str | None = None) -> str:
        """Returns the configured model name without credentials."""
        names = {
            "nvidia": self.settings.nvidia_chat_model,
            "groq": self.settings.groq_chat_model,
            "google": self.settings.google_chat_model,
            "openai": self.settings.openai_chat_model,
        }
        return names[provider or self.provider]


class GatewayRunnable(Runnable[Any, str]):
    """LangChain-compatible Runnable around the centralized gateway."""

    def __init__(self, gateway: LiteLLMGateway) -> None:
        self.gateway = gateway

    @staticmethod
    def _messages(input_value: Any) -> list[dict[str, Any]]:
        """Converts LangChain prompt values to LiteLLM message dictionaries."""
        messages = input_value.to_messages() if hasattr(input_value, "to_messages") else input_value
        if isinstance(messages, str):
            return [{"role": "user", "content": messages}]
        if isinstance(messages, Mapping):
            return [dict(messages)]
        result = []
        for message in messages:
            role = getattr(message, "type", None)
            role = {"human": "user", "ai": "assistant"}.get(role, role)
            content = getattr(message, "content", None)
            result.append({"role": role or "user", "content": content})
        return result

    def invoke(self, input: Any, config=None, **kwargs: Any) -> str:
        return self.gateway.invoke(self._messages(input), **kwargs)

    async def ainvoke(self, input: Any, config=None, **kwargs: Any) -> str:
        return await self.gateway.ainvoke(self._messages(input), **kwargs)

    def stream(self, input: Any, config=None, **kwargs: Any) -> Iterator[str]:
        yield from self.gateway.stream(self._messages(input), **kwargs)

    async def astream(self, input: Any, config=None, **kwargs: Any) -> AsyncIterator[str]:
        async for chunk in self.gateway.astream(self._messages(input), **kwargs):
            yield chunk
