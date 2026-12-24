import asyncio
import os
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from litellm.exceptions import AuthenticationError, RateLimitError, Timeout
from pydantic import BaseModel

from app.config.config import Settings
from app.services.document_workflows import PortalService
from app.utils.llm_gateway import GatewayRunnable, LiteLLMGateway
from app.utils.model_provider import ModelProvider


def gateway_settings(**overrides):
    values = {
        "llm_gateway_enabled": True,
        "nvidia_api_key": "test-nvidia",
        "groq_api_key": "test-groq",
        "google_api_key": "test-google",
        "openai_api_key": "test-openai",
        "model_max_retries": 0,
        "llm_gateway_request_deadline_seconds": 2,
    }
    values.update(overrides)
    return Settings(**values)


def response(content="ok"):
    return {
        "choices": [{"message": {"content": content}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        "_hidden_params": {"response_cost": 0.001},
    }


class FakeRouter:
    def __init__(self, outcomes):
        self.outcomes = deque(outcomes)
        self.calls = []

    async def acompletion(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def timeout_error():
    return Timeout("timed out", model="nvidia", llm_provider="nvidia")


def rate_limit_error():
    return RateLimitError("limited", llm_provider="nvidia", model="nvidia")


def auth_error():
    return AuthenticationError("invalid", llm_provider="nvidia", model="nvidia")


def test_gateway_routes_to_the_selected_provider():
    router = FakeRouter([response()])
    gateway = LiteLLMGateway(gateway_settings(), "nvidia", router=router)

    assert gateway.invoke([{"role": "user", "content": "hello"}]) == "ok"
    assert router.calls[0]["model"] == "nvidia"
    assert router.calls[0]["disable_fallbacks"] is True


def test_gateway_retries_transient_failures():
    router = FakeRouter([timeout_error(), timeout_error(), response()])
    gateway = LiteLLMGateway(
        gateway_settings(model_max_retries=2), "nvidia", router=router,
    )

    with patch.object(gateway, "_backoff", return_value=0):
        assert gateway.invoke([{"role": "user", "content": "hello"}]) == "ok"
    assert [call["model"] for call in router.calls] == ["nvidia", "nvidia", "nvidia"]


def test_gateway_handles_rate_limits():
    router = FakeRouter([rate_limit_error(), response()])
    gateway = LiteLLMGateway(
        gateway_settings(model_max_retries=1), "nvidia", router=router,
    )

    assert gateway.invoke([{"role": "user", "content": "hello"}]) == "ok"
    assert len(router.calls) == 2


def test_gateway_timeout_does_not_retry_when_retries_are_zero():
    router = FakeRouter([timeout_error()])
    gateway = LiteLLMGateway(gateway_settings(), "nvidia", router=router)

    with pytest.raises(Timeout):
        gateway.invoke([{"role": "user", "content": "hello"}])
    assert len(router.calls) == 1


def test_gateway_fallback_is_opt_in():
    settings = gateway_settings(
        llm_gateway_fallback_enabled=True,
        llm_gateway_fallback_providers=("groq",),
    )
    router = FakeRouter([timeout_error(), response("fallback")])
    gateway = LiteLLMGateway(settings, "nvidia", router=router)

    assert gateway.invoke([{"role": "user", "content": "hello"}]) == "fallback"
    assert [call["model"] for call in router.calls] == ["nvidia", "groq"]

    disabled = LiteLLMGateway(
        gateway_settings(llm_gateway_fallback_providers=("groq",)),
        "nvidia",
        router=FakeRouter([timeout_error()]),
    )
    with pytest.raises(Timeout):
        disabled.invoke([{"role": "user", "content": "hello"}])
    assert disabled.router.calls == [{"model": "nvidia", "messages": [{"role": "user", "content": "hello"}],
                                      "stream": False, "timeout": 30, "disable_fallbacks": True}]


def test_gateway_does_not_retry_authentication():
    router = FakeRouter([auth_error()])
    gateway = LiteLLMGateway(gateway_settings(model_max_retries=2), "nvidia", router=router)

    with pytest.raises(AuthenticationError):
        gateway.invoke([{"role": "user", "content": "hello"}])
    assert len(router.calls) == 1


def test_gateway_async_streaming_delivers_tokens():
    async def chunks():
        yield {"choices": [{"delta": {"content": "Hel"}}]}
        await asyncio.sleep(0)
        yield {"choices": [{"delta": {"content": "lo"}}]}

    router = FakeRouter([chunks()])
    gateway = LiteLLMGateway(gateway_settings(), "nvidia", router=router)

    async def collect():
        return [chunk async for chunk in gateway.astream(
            [{"role": "user", "content": "hello"}],
        )]

    assert asyncio.run(collect()) == ["Hel", "lo"]


def test_gateway_does_not_fallback_after_streaming_has_started():
    async def chunks():
        yield {"choices": [{"delta": {"content": "first"}}]}
        raise timeout_error()

    settings = gateway_settings(
        llm_gateway_fallback_enabled=True,
        llm_gateway_fallback_providers=("groq",),
    )
    router = FakeRouter([chunks(), response("fallback")])
    gateway = LiteLLMGateway(settings, "nvidia", router=router)

    async def collect():
        chunks_seen = []
        iterator = gateway.astream([{"role": "user", "content": "hello"}])
        with pytest.raises(Timeout):
            async for chunk in iterator:
                chunks_seen.append(chunk)
        return chunks_seen

    assert asyncio.run(collect()) == ["first"]
    assert [call["model"] for call in router.calls] == ["nvidia"]


def test_gateway_stream_cancellation_closes_provider_iterator():
    cancelled = False

    async def chunks():
        nonlocal cancelled
        try:
            yield {"choices": [{"delta": {"content": "first"}}]}
            await asyncio.Future()
        finally:
            cancelled = True

    gateway = LiteLLMGateway(
        gateway_settings(), "nvidia", router=FakeRouter([chunks()]),
    )

    async def cancel():
        iterator = gateway.astream([{"role": "user", "content": "hello"}])
        assert await anext(iterator) == "first"
        task = asyncio.create_task(anext(iterator))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await iterator.aclose()

    asyncio.run(cancel())
    assert cancelled


def test_gateway_langsmith_metadata_is_safe(monkeypatch):
    class Run:
        metadata = {}

    class FakeTrace:
        def __init__(self, *args, **kwargs):
            self.run = Run()
            self.metadata = kwargs["metadata"]

        def __enter__(self):
            return self.run

        def __exit__(self, *_args):
            return False

        async def __aenter__(self):
            return self.run

        async def __aexit__(self, *_args):
            return False

    captured = []

    def fake_trace(*args, **kwargs):
        context = FakeTrace(*args, **kwargs)
        captured.append(context.metadata)
        return context

    monkeypatch.setattr("app.utils.llm_gateway.trace", fake_trace)
    router = FakeRouter([response()])
    gateway = LiteLLMGateway(gateway_settings(), "nvidia", router=router)

    gateway.invoke([{"role": "user", "content": "private prompt"}])

    metadata = captured[0]
    assert metadata["provider"] == "nvidia"
    assert "private prompt" not in repr(metadata)
    assert "api_key" not in metadata


def test_gateway_disabled_keeps_existing_provider():
    settings = Settings(
        llm_provider="nvidia",
        chat_llm_provider="nvidia",
        nvidia_api_key="test",
    )

    assert ModelProvider(settings).model.model_name == settings.nvidia_chat_model


def test_gateway_enabled_replaces_only_the_selected_provider():
    settings = gateway_settings()

    model = ModelProvider(settings, provider="nvidia").model

    assert isinstance(model, GatewayRunnable)
    assert model.gateway.provider == "nvidia"


def test_gateway_enabled_uses_workflow_default_routes(tmp_path):
    settings = gateway_settings(storage_dir=tmp_path)
    portal = PortalService(settings)

    assert portal.document_chat.models.provider == "nvidia"
    assert portal.models.provider == "groq"
    assert portal.document_compare.models.provider == "groq"


def test_gateway_runnable_supports_structured_output():
    class Answer(BaseModel):
        value: int

    router = FakeRouter([response('{"value": 7}')])
    runnable = GatewayRunnable(LiteLLMGateway(
        gateway_settings(), "nvidia", router=router,
    ))
    prompt = ChatPromptTemplate.from_messages([("human", "{question}")])
    parser = PydanticOutputParser(pydantic_object=Answer)

    result = (prompt | runnable | parser).invoke({"question": "private"})

    assert result.value == 7
    assert router.calls[0]["messages"][0]["content"] == "private"


def test_gateway_feature_flag_from_environment():
    environment = {
        "LLM_GATEWAY_ENABLED": "true",
        "NVIDIA_API_KEY": "test-nvidia",
        "GROQ_API_KEY": "test-groq",
    }
    with patch.dict(os.environ, environment, clear=True):
        settings = Settings.from_env()

    assert settings.llm_gateway_enabled is True
    assert settings.llm_gateway_chat_provider == "nvidia"
    assert settings.llm_gateway_analysis_provider == "groq"
    assert settings.llm_gateway_comparison_provider == "groq"


def test_gateway_fallback_requires_explicit_provider():
    with pytest.raises(ValueError, match="LLM_GATEWAY_FALLBACK_PROVIDERS"):
        gateway_settings(llm_gateway_fallback_enabled=True).validate()
