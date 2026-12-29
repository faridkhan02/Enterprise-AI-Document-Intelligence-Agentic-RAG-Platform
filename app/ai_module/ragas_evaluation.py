"""Optional, offline RAGAS evaluation for the document-chat pipeline."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, perf_counter, sleep
from typing import Any, Literal
from unittest.mock import patch
from uuid import uuid4

import chromadb
from langsmith import tracing_context
from pydantic import BaseModel, Field, model_validator
from structlog import get_logger

from app.ai_module.document_chat import DocumentChatService
from app.ai_module.document_ingestion import LocalHuggingFaceEmbeddings, parse_bytes
from app.ai_module.evals import (
    HANDBOOK,
    enterprise_benchmark_document_bytes,
    handbook_bytes,
)
from app.ai_module.prompt_manager import PromptManager
from app.ai_module.schemas import AskRequest
from app.config.config import Settings
from app.services.document_workflows import PortalService
from app.utils.custom_logger import LOGGER_NAME

RAGAS_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)
DETERMINISTIC_METRIC_NAMES = (
    "recall_at_5",
    "citation_page_match",
    "unsupported_handling_accuracy",
    "routing_accuracy",
)
ALL_METRIC_NAMES = RAGAS_METRIC_NAMES + DETERMINISTIC_METRIC_NAMES
DEFAULT_THRESHOLDS = {
    "faithfulness": 0.7,
    "answer_relevancy": 0.7,
    "context_precision": 0.7,
    "context_recall": 0.7,
    "answer_correctness": 0.7,
    "recall_at_5": 0.7,
    "citation_page_match": 1.0,
    "unsupported_handling_accuracy": 1.0,
    "routing_accuracy": 1.0,
}
DATASET_VERSION = "edis-synthetic-handbook-v1"
BENCHMARK_DATASET_VERSION = "edis-enterprise-benchmark-v1"
BENCHMARK_DATASET_PATH = Path(__file__).with_name("ragas_benchmark_v1.json")
EVAL_USER = "offline-ragas-evaluation"
logger = get_logger(LOGGER_NAME)


class _DaemonThreadExecutor(ThreadPoolExecutor):
    """Runs detached provider work without blocking loop shutdown."""

    def submit(self, fn, /, *args, **kwargs):
        future = Future()

        def run():
            if not future.set_running_or_notify_cancel():
                return
            try:
                result = fn(*args, **kwargs)
            except BaseException as error:
                future.set_exception(error)
            else:
                future.set_result(result)

        Thread(target=run, daemon=True).start()
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        """Detaches provider threads; Python cannot cancel running threads."""
        return None


def _exception_chain(error: BaseException) -> list[BaseException]:
    """Returns wrapped exception causes and Instructor failed attempts."""
    chain = [error]
    seen = {id(error)}
    current = error
    while current.__cause__ is not None or current.__context__ is not None:
        current = current.__cause__ or current.__context__
        if id(current) in seen:
            break
        seen.add(id(current))
        chain.append(current)
    failed_attempts = getattr(error, "failed_attempts", None)
    if failed_attempts:
        for attempt in failed_attempts:
            attempt_error = getattr(attempt, "exception", None)
            if isinstance(attempt_error, BaseException) and id(attempt_error) not in seen:
                seen.add(id(attempt_error))
                chain.append(attempt_error)
                chain.extend(
                    item for item in _exception_chain(attempt_error)
                    if id(item) not in seen
                )
    return chain


def _status_code(error: BaseException) -> int | None:
    """Extracts an HTTP status code from provider exception variants."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def _retry_after_seconds(error: BaseException) -> float | None:
    """Extracts Retry-After seconds or an HTTP date from provider headers."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = float(value)
        return max(0.0, seconds)
    except (TypeError, ValueError):
        try:
            retry_at = parsedate_to_datetime(str(value))
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=timezone.utc)
            return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return None


def _rate_limit_details(error: BaseException) -> tuple[bool, float | None]:
    """Identifies transient 429 failures and their provider-provided delay."""
    retry_after = None
    for item in _exception_chain(error):
        if _status_code(item) == 429:
            retry_after = retry_after or _retry_after_seconds(item)
            return True, retry_after
        if type(item).__name__ == "RateLimitError" and "rate limit" in str(item).casefold():
            retry_after = retry_after or _retry_after_seconds(item)
            return True, retry_after
    return False, retry_after


def _provider_exception_type(error: BaseException) -> str:
    """Returns the underlying provider exception name when wrapped."""
    for item in _exception_chain(error):
        if _status_code(item) == 429 or type(item).__name__ == "RateLimitError":
            return type(item).__name__
    return type(error).__name__


def _is_transient_generation_error(error: BaseException) -> bool:
    """Identifies provider failures safe to retry during generation."""
    transient_types = {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectError",
        "InternalServerError",
        "OpenAITimeoutError",
        "RateLimitError",
        "ReadTimeout",
        "RemoteProtocolError",
        "ServiceUnavailableError",
        "TimeoutError",
        "TimeoutException",
        "WriteTimeout",
    }
    chain = _exception_chain(error)
    if any(
        type(item).__name__ == "InstructorRetryException" for item in chain
    ):
        return False
    for item in chain:
        if _status_code(item) in (408, 429, 500, 502, 503, 504):
            return True
        if type(item).__name__ in transient_types:
            return True
    return False


class _EvaluationDeadlineExceeded(TimeoutError):
    """Signals that the evaluation deadline expired during generation."""


class EvaluationSetupError(RuntimeError):
    """An evaluation setup problem that should stop the CLI."""


class EvaluationDatasetCase(BaseModel):
    """One manually grounded or intentionally unsupported evaluation case."""
    case_id: str = Field(min_length=1, max_length=100)
    user_input: str = Field(min_length=1, max_length=2000)
    expected_answer_kind: Literal["document", "general"]
    case_category: Literal[
        "factual",
        "paraphrased",
        "multi_document",
        "missing_evidence",
        "general",
    ] | None = None
    reference: str | None = None
    expected_document: str | None = None
    expected_page: int | None = Field(default=None, ge=1)
    expected_evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_evidence_metadata(self):
        """Requires document/page metadata to be paired and evidence IDs to be unique."""
        if (self.expected_document is None) != (self.expected_page is None):
            raise ValueError("expected_document and expected_page must be provided together")
        if len(set(self.expected_evidence_ids)) != len(self.expected_evidence_ids):
            raise ValueError("expected_evidence_ids must not contain duplicates")
        return self


class EvaluationDataset(BaseModel):
    """Validated JSON or JSONL evaluation dataset."""
    dataset_version: str = Field(min_length=1, max_length=100)
    cases: list[EvaluationDatasetCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dataset_cases(self):
        """Requires unique IDs and evidence metadata for reference answers."""
        case_ids = [case.case_id for case in self.cases]
        if len(set(case_ids)) != len(case_ids):
            raise ValueError("case_id values must be unique")
        for case in self.cases:
            if case.reference is None:
                continue
            primary_evidence = (
                f"{case.expected_document}#page={case.expected_page}"
            )
            if primary_evidence not in case.expected_evidence_ids:
                raise ValueError(
                    f"{case.case_id} reference evidence must include its expected document page"
                )
        return self


class EvaluationResult(BaseModel):
    """One captured pipeline result and its metric outcomes."""
    case_id: str
    user_input: str
    response: str
    retrieved_contexts: list[str]
    reference: str | None
    expected_document: str | None
    expected_page: int | None
    expected_evidence_ids: list[str]
    retrieved_evidence_ids: list[str]
    answer_kind: Literal["document", "general"]
    expected_answer_kind: Literal["document", "general"]
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    metric_scores: dict[str, float | None]
    metric_errors: dict[str, str]
    metric_error_details: dict[str, str] = Field(default_factory=dict)
    skipped_metrics: list[str]
    rate_limit_metrics: list[str] = Field(default_factory=list)
    status: Literal["evaluated", "skipped", "failed"]
    error_type: str | None = None
    cited_document_pages: list[str] = Field(default_factory=list)


@dataclass
class CapturedChatExecution:
    """Values captured from one evaluation-scoped chat invocation."""
    retrieved_contexts: list[str]
    retrieved_evidence_ids: list[str]
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


def builtin_dataset() -> EvaluationDataset:
    """Returns the synthetic handbook dataset without inventing additional facts."""
    return EvaluationDataset(
        dataset_version=DATASET_VERSION,
        cases=[
            EvaluationDatasetCase(
                case_id="expense_deadline_citation",
                user_input="According to the travel handbook, what is the deadline for submitting expense claims?",
                expected_answer_kind="document",
                reference="Expense claims must be submitted within 45 calendar days after the trip ends.",
                expected_document=HANDBOOK,
                expected_page=2,
                expected_evidence_ids=[f"{HANDBOOK}#page=2"],
            ),
            EvaluationDatasetCase(
                case_id="expense_deadline_variant",
                user_input="How long after a trip ends can an expense claim be submitted?",
                expected_answer_kind="document",
                reference="Expense claims must be submitted within 45 calendar days after the trip ends.",
                expected_document=HANDBOOK,
                expected_page=2,
                expected_evidence_ids=[f"{HANDBOOK}#page=2"],
            ),
            EvaluationDatasetCase(
                case_id="domestic_flight_citation",
                user_input="Hello bro, what cabin class does the travel handbook require for domestic flights?",
                expected_answer_kind="document",
                reference="Domestic flights must be booked in economy class.",
                expected_document=HANDBOOK,
                expected_page=1,
                expected_evidence_ids=[f"{HANDBOOK}#page=1"],
            ),
            EvaluationDatasetCase(
                case_id="domestic_flight_variant",
                user_input="Which travel class is required for domestic flights?",
                expected_answer_kind="document",
                reference="Domestic flights must be booked in economy class.",
                expected_document=HANDBOOK,
                expected_page=1,
                expected_evidence_ids=[f"{HANDBOOK}#page=1"],
            ),
            EvaluationDatasetCase(
                case_id="missing_evidence",
                user_input="What mileage reimbursement rate does the travel handbook specify?",
                expected_answer_kind="document",
            ),
            EvaluationDatasetCase(
                case_id="greeting",
                user_input="hello sister",
                expected_answer_kind="general",
            ),
            EvaluationDatasetCase(
                case_id="greeting_typo",
                user_input="hgello brother",
                expected_answer_kind="general",
            ),
        ],
    )


def load_dataset(path: Path | None = None) -> EvaluationDataset:
    """Loads a built-in, JSON, or JSONL dataset and validates its schema."""
    if path is None:
        return builtin_dataset()
    if not path.is_file():
        raise EvaluationSetupError(f"Dataset file does not exist: {path}")
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            payload = {"dataset_version": path.stem, "cases": rows}
        else:
            payload = json.loads(text)
            if isinstance(payload, list):
                payload = {"dataset_version": path.stem, "cases": payload}
        return EvaluationDataset.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise EvaluationSetupError(f"Could not validate dataset {path}: {type(error).__name__}") from error


def benchmark_dataset() -> EvaluationDataset:
    """Loads the versioned 20-case enterprise benchmark."""
    return load_dataset(BENCHMARK_DATASET_PATH)


def parse_metric_selection(value: str | None) -> tuple[str, ...]:
    """Validates a comma-separated metric selection."""
    if value is None or value.strip().lower() == "all":
        return ALL_METRIC_NAMES
    selected = tuple(item.strip().lower() for item in value.split(",") if item.strip())
    unknown = [name for name in selected if name not in ALL_METRIC_NAMES]
    if not selected or unknown:
        raise EvaluationSetupError(
            f"Unknown metric selection: {', '.join(unknown) or value}. "
            f"Supported metrics: {', '.join(ALL_METRIC_NAMES)}"
        )
    return tuple(dict.fromkeys(selected))


def evidence_id(document: str, page: int) -> str:
    """Builds a stable document/page evidence identifier."""
    return f"{document}#page={page}"


def _capture_context_inputs(
    original: Any, captured: CapturedChatExecution,
) -> Any:
    """Wraps the answer-input formatter to capture the exact model context."""
    def capture(question: str, messages: list[Any], context: list[dict]) -> dict:
        captured.retrieved_contexts = [hit["text"] for hit in context]
        captured.retrieved_evidence_ids = [
            evidence_id(hit["document"], hit["page"]) for hit in context
        ]
        return original(question, messages, context)

    return capture


def execute_chat(
    portal: PortalService,
    session_id: str,
    case: EvaluationDatasetCase,
    top_k: int,
) -> tuple[Any, CapturedChatExecution]:
    """Runs one chat request without rerunning retrieval and captures exact data."""
    captured = CapturedChatExecution([], [])
    original_search = portal.index.search
    original_answer = portal.document_chat.answer
    original_inputs = portal.document_chat._document_inputs

    def search(*args: Any, **kwargs: Any) -> list[dict]:
        started = perf_counter()
        try:
            return original_search(*args, **kwargs)
        finally:
            captured.retrieval_latency_ms += (perf_counter() - started) * 1000

    def answer(*args: Any, **kwargs: Any) -> tuple[str, list[dict]]:
        started = perf_counter()
        try:
            return original_answer(*args, **kwargs)
        finally:
            captured.generation_latency_ms += (perf_counter() - started) * 1000

    with ExitStack() as stack:
        stack.enter_context(patch.object(portal.index, "search", new=search))
        stack.enter_context(patch.object(portal.document_chat, "answer", new=answer))
        stack.enter_context(patch.object(
            portal.document_chat,
            "_document_inputs",
            new=_capture_context_inputs(original_inputs, captured),
        ))
        started = perf_counter()
        response = portal.chat(
            session_id,
            EVAL_USER,
            AskRequest(
                question=case.user_input,
                top_k=top_k,
                conversation_id=uuid4().hex,
            ),
        )
        captured.total_latency_ms = (perf_counter() - started) * 1000

    if captured.generation_latency_ms == 0:
        captured.generation_latency_ms = max(
            0.0, captured.total_latency_ms - captured.retrieval_latency_ms
        )
    return response, captured


class RagasFastEmbedAdapter:
    """Adapts the existing local FastEmbed implementation to RAGAS."""
    def __init__(self, embedder: LocalHuggingFaceEmbeddings):
        self.embedder = embedder

    def embed_text(self, text: str, **_kwargs: Any) -> list[float]:
        return self.embedder.embed_query(text)

    async def aembed_text(self, text: str, **_kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embedder.embed_query, text)

    def embed_texts(self, texts: list[str], **_kwargs: Any) -> list[list[float]]:
        return self.embedder.embed_documents(texts)

    async def aembed_texts(
        self, texts: list[str], **_kwargs: Any
    ) -> list[list[float]]:
        return await asyncio.to_thread(self.embedder.embed_documents, texts)


def _model_id(settings: Settings, provider: str) -> str:
    """Returns the configured model ID for one provider."""
    return {
        "google": settings.google_chat_model,
        "groq": settings.groq_chat_model,
        "nvidia": settings.nvidia_chat_model,
        "openai": settings.openai_chat_model,
    }[provider]


def build_ragas_metrics(settings: Settings) -> dict[str, Any]:
    """Creates RAGAS metrics using the configured judge and local embeddings."""
    try:
        from openai import OpenAI
        from ragas.embeddings.base import BaseRagasEmbedding
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerCorrectness,
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as error:
        raise EvaluationSetupError(
            "RAGAS evaluation dependencies are unavailable. Install requirements-eval.txt."
        ) from error

    provider = settings.ragas_judge_provider
    model = _model_id(settings, provider)
    if provider == "groq":
        client = OpenAI(
            api_key=settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
            timeout=settings.ragas_timeout_seconds,
            max_retries=0,
        )
    elif provider in ("nvidia", "openai"):
        client = OpenAI(
            api_key=(
                settings.nvidia_api_key if provider == "nvidia" else settings.openai_api_key
            ),
            base_url=settings.nvidia_base_url if provider == "nvidia" else None,
            timeout=settings.ragas_timeout_seconds,
            max_retries=0,
        )
    elif provider == "google":
        try:
            from google import genai
            from google.genai import types
        except ImportError as error:
            raise EvaluationSetupError(
                "Google judge support requires the Google GenAI package."
            ) from error
        client = genai.Client(
            api_key=settings.google_api_key,
            http_options=types.HttpOptions(
                timeout=int(settings.ragas_timeout_seconds * 1000)
            ),
        )
    else:
        raise EvaluationSetupError(f"Unsupported RAGAS judge provider: {provider}")

    llm_kwargs = {
        "temperature": 0,
        "max_tokens": 1024,
        "max_retries": 0,
    }
    if provider != "google":
        llm_kwargs["timeout"] = settings.ragas_timeout_seconds
    llm = llm_factory(
        model,
        provider=provider,
        client=client,
        **llm_kwargs,
    )
    class ModernRagasFastEmbedAdapter(
        RagasFastEmbedAdapter,
        BaseRagasEmbedding,
    ):
        """Modern RAGAS embedding interface backed by local FastEmbed."""

    embeddings = ModernRagasFastEmbedAdapter(LocalHuggingFaceEmbeddings())
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
    }


class RagasMetricRunner:
    """Runs selected RAGAS metrics with bounded concurrency and safe failures."""
    def __init__(
        self,
        metrics: dict[str, Any],
        selected_metrics: Sequence[str],
        max_concurrency: int,
        max_retries: int = 0,
        request_delay_seconds: float = 0.0,
        max_backoff_seconds: float = 30.0,
        deadline_seconds: int = 900,
    ):
        self.metrics = metrics
        self.selected_metrics = tuple(
            name for name in selected_metrics if name in RAGAS_METRIC_NAMES
        )
        self.max_concurrency = min(max_concurrency, 1)
        self.max_retries = min(max_retries, 2)
        self.generation_max_retries = 0
        self.request_delay_seconds = request_delay_seconds
        self.max_backoff_seconds = min(max_backoff_seconds, 30.0)
        self.deadline_seconds = min(deadline_seconds, 600)
        self.overall_deadline_at: float | None = None
        self.deadline_exceeded = False
        self.rate_limit_metrics: list[str] = []
        self.error_details: dict[str, str] = {}

    async def _wait_for_request_slot(self) -> bool:
        """Spaces evaluator requests and keeps concurrency bounded."""
        async with self._request_lock:
            now = monotonic()
            wait = max(
                0.0,
                self.request_delay_seconds - (now - self._last_request_at),
            )
            remaining = self._deadline_at - now
            if wait > remaining:
                self.deadline_exceeded = True
                return False
            if wait:
                await asyncio.sleep(wait)
            self._last_request_at = monotonic()
            return True

    async def _score_one(
        self,
        semaphore: asyncio.Semaphore,
        metric_name: str,
        case: EvaluationDatasetCase,
        response: str,
        contexts: list[str],
        reference: str | None,
    ) -> tuple[str, float | None, str | None, str | None, bool, str | None]:
        required = {
            "faithfulness": bool(contexts),
            "answer_relevancy": bool(response),
            "context_precision": bool(reference),
            "context_recall": bool(reference),
            "answer_correctness": bool(reference),
        }
        if not required[metric_name]:
            return metric_name, None, None, metric_name, False, None
        rate_limited = False
        for attempt in range(self.max_retries + 1):
            try:
                async with semaphore:
                    if not await self._wait_for_request_slot():
                        return (
                            metric_name,
                            None,
                            "TimeoutError",
                            None,
                            rate_limited,
                            "TimeoutError",
                        )
                    metric = self.metrics[metric_name]
                    if metric_name == "faithfulness":
                        result = await metric.ascore(
                            user_input=case.user_input,
                            response=response,
                            retrieved_contexts=contexts,
                        )
                    elif metric_name == "answer_relevancy":
                        result = await metric.ascore(
                            user_input=case.user_input,
                            response=response,
                        )
                    elif metric_name == "context_precision":
                        result = await metric.ascore(
                            user_input=case.user_input,
                            reference=reference,
                            retrieved_contexts=contexts,
                        )
                    elif metric_name == "context_recall":
                        result = await metric.ascore(
                            user_input=case.user_input,
                            retrieved_contexts=contexts,
                            reference=reference,
                        )
                    else:
                        result = await metric.ascore(
                            user_input=case.user_input,
                            response=response,
                            reference=reference,
                        )
                value = float(result.value)
                if not isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(
                        "RAGAS returned a non-numeric or out-of-range score"
                    )
                return metric_name, value, None, None, False, None
            except Exception as error:
                if type(error).__name__ == "TimeoutError":
                    logger.warning(
                        "ragas_provider_timeout",
                        case_id=case.case_id,
                        metric_name=metric_name,
                        provider_exception=_provider_exception_type(error),
                    )
                transient, retry_after = _rate_limit_details(error)
                rate_limited = rate_limited or transient
                nested_retry = any(
                    type(item).__name__ == "InstructorRetryException"
                    for item in _exception_chain(error)
                )
                if (
                    not transient
                    or nested_retry
                    or attempt >= self.max_retries
                ):
                    return (
                        metric_name,
                        None,
                        type(error).__name__,
                        None,
                        rate_limited,
                        _provider_exception_type(error),
                    )
                remaining = self._deadline_at - monotonic()
                if remaining <= 0:
                    self.deadline_exceeded = True
                    return (
                        metric_name,
                        None,
                        "TimeoutError",
                        None,
                        rate_limited,
                        "TimeoutError",
                    )
                base = 1.0 * (2 ** attempt)
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(
                        self.max_backoff_seconds,
                        base + random.uniform(0.0, base * 0.25),
                    )
                )
                if delay > remaining:
                    self.deadline_exceeded = True
                    return (
                        metric_name,
                        None,
                        "TimeoutError",
                        None,
                        rate_limited,
                        "TimeoutError",
                    )
                await asyncio.sleep(delay)

    async def _run(
        self,
        case: EvaluationDatasetCase,
        response: str,
        contexts: list[str],
        reference: str | None,
        selected_metrics: Sequence[str] | None = None,
    ) -> tuple[
        dict[str, float | None],
        dict[str, str],
        list[str],
        list[str],
        dict[str, str],
    ]:
        semaphore = asyncio.Semaphore(self.max_concurrency)
        self._request_lock = asyncio.Lock()
        self._last_request_at = 0.0
        names = tuple(selected_metrics or self.selected_metrics)
        if monotonic() >= self._deadline_at:
            self.deadline_exceeded = True
            outcomes = [
                (name, None, "TimeoutError", None, False, "TimeoutError")
                for name in names
            ]
            scores = {name: value for name, value, _, _, _, _ in outcomes}
            errors = {
                name: error
                for name, _, error, _, _, _ in outcomes
                if error is not None
            }
            error_details = {
                name: detail
                for name, _, _, _, _, detail in outcomes
                if detail is not None
            }
            return scores, errors, [], [], error_details
        tasks = {
            asyncio.create_task(
                self._score_one(
                    semaphore, name, case, response, contexts, reference
                )
            ): name
            for name in names
        }
        done, pending = await asyncio.wait(
            tasks,
            timeout=max(0.0, self._deadline_at - monotonic()),
            return_when=asyncio.ALL_COMPLETED,
        )
        outcomes = []
        for task, name in tasks.items():
            if task in done:
                outcomes.append(task.result())
            else:
                outcomes.append((
                    name,
                    None,
                    "TimeoutError",
                    None,
                    False,
                    "TimeoutError",
                ))
        if pending:
            self.deadline_exceeded = True
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        scores = {name: value for name, value, _, _, _, _ in outcomes}
        errors = {
            name: error
            for name, _, error, _, _, _ in outcomes
            if error is not None
        }
        skipped = [
            name
            for name, _, _, skipped, _, _ in outcomes
            if skipped is not None
        ]
        rate_limited = [
            name
            for name, _, _, _, rate_limited, _ in outcomes
            if rate_limited
        ]
        error_details = {
            name: detail
            for name, _, _, _, _, detail in outcomes
            if detail is not None
        }
        return scores, errors, skipped, rate_limited, error_details

    def score(
        self,
        case: EvaluationDatasetCase,
        response: str,
        contexts: list[str],
        reference: str | None,
        selected_metrics: Sequence[str] | None = None,
    ) -> tuple[dict[str, float | None], dict[str, str], list[str]]:
        """Runs RAGAS metrics in a new event loop."""
        self.deadline_exceeded = False
        now = monotonic()
        local_deadline = now + self.deadline_seconds
        self._deadline_at = (
            min(local_deadline, self.overall_deadline_at)
            if self.overall_deadline_at is not None
            else local_deadline
        )
        loop = asyncio.new_event_loop()
        executor = _DaemonThreadExecutor(max_workers=1)
        loop.set_default_executor(executor)
        asyncio.set_event_loop(loop)
        try:
            scores, errors, skipped, rate_limited, error_details = (
                loop.run_until_complete(
                    self._run(
                        case,
                        response,
                        contexts,
                        reference,
                        selected_metrics,
                    )
                )
            )
        except TimeoutError:
            self.deadline_exceeded = True
            names = tuple(selected_metrics or self.selected_metrics)
            scores = {name: None for name in names}
            errors = {name: "TimeoutError" for name in names}
            skipped = []
            rate_limited = []
            error_details = {}
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            loop.close()
            asyncio.set_event_loop(None)
            executor.shutdown(wait=False, cancel_futures=True)
        if self.deadline_exceeded:
            logger.warning(
                "ragas_evaluation_deadline_exceeded",
                case_id=case.case_id,
                deadline_seconds=self.deadline_seconds,
                selected_metrics=list(selected_metrics or self.selected_metrics),
            )
        self.rate_limit_metrics = rate_limited
        self.error_details = error_details
        return scores, errors, skipped


def _deterministic_scores(
    case: EvaluationDatasetCase,
    response: str,
    answer_kind: str,
    captured: CapturedChatExecution,
    cited_sources: list[dict],
    selected_metrics: Sequence[str],
) -> tuple[dict[str, float | None], list[str]]:
    """Calculates deterministic metrics without an external model."""
    scores: dict[str, float | None] = {}
    skipped = []
    if "recall_at_5" in selected_metrics:
        if case.expected_evidence_ids:
            expected = set(case.expected_evidence_ids)
            retrieved = set(captured.retrieved_evidence_ids)
            scores["recall_at_5"] = len(expected & retrieved) / len(expected)
        else:
            scores["recall_at_5"] = None
            skipped.append("recall_at_5")
    if "citation_page_match" in selected_metrics:
        if case.expected_document and case.expected_page:
            expected = f"{case.expected_document}#page={case.expected_page}"
            actual = {
                f"{source['document']}#page={source['page']}" for source in cited_sources
            }
            scores["citation_page_match"] = 1.0 if expected in actual else 0.0
        else:
            scores["citation_page_match"] = None
            skipped.append("citation_page_match")
    if "unsupported_handling_accuracy" in selected_metrics:
        if case.expected_answer_kind == "document" and case.reference is None:
            scores["unsupported_handling_accuracy"] = (
                1.0 if DocumentChatService.is_unsupported_answer(response) else 0.0
            )
        else:
            scores["unsupported_handling_accuracy"] = None
            skipped.append("unsupported_handling_accuracy")
    if "routing_accuracy" in selected_metrics:
        scores["routing_accuracy"] = (
            1.0 if answer_kind == case.expected_answer_kind else 0.0
        )
    return scores, skipped


def _execute_chat_with_deadline(
    portal: PortalService,
    session_id: str,
    case: EvaluationDatasetCase,
    top_k: int,
    deadline_at: float | None,
) -> tuple[Any, CapturedChatExecution]:
    """Runs generation only for the remaining evaluation time."""
    if deadline_at is None:
        return execute_chat(portal, session_id, case, top_k)
    remaining = deadline_at - monotonic()
    if remaining <= 0:
        raise _EvaluationDeadlineExceeded

    executor = _DaemonThreadExecutor(max_workers=1)
    future = executor.submit(execute_chat, portal, session_id, case, top_k)
    try:
        try:
            return future.result(timeout=remaining)
        except TimeoutError:
            if future.done():
                return future.result()
            future.cancel()
            raise _EvaluationDeadlineExceeded from None
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def evaluate_case(
    portal: PortalService,
    session_id: str,
    case: EvaluationDatasetCase,
    top_k: int,
    selected_metrics: Sequence[str],
    ragas_runner: RagasMetricRunner,
) -> EvaluationResult:
    """Captures one chat request and evaluates it with selected metrics."""
    metric_scores = {name: None for name in selected_metrics}
    metric_errors: dict[str, str] = {}
    skipped_metrics: list[str] = []
    response = None
    captured = None
    generation_error_type = None
    for attempt in range(ragas_runner.generation_max_retries + 1):
        try:
            response, captured = _execute_chat_with_deadline(
                portal,
                session_id,
                case,
                top_k,
                ragas_runner.overall_deadline_at,
            )
            break
        except _EvaluationDeadlineExceeded:
            ragas_runner.deadline_exceeded = True
            generation_error_type = "TimeoutError"
            break
        except Exception as error:
            generation_error_type = type(error).__name__
            if not _is_transient_generation_error(error):
                break
            if attempt >= ragas_runner.generation_max_retries:
                break
            deadline_at = ragas_runner.overall_deadline_at
            remaining = (
                deadline_at - monotonic() if deadline_at is not None else None
            )
            if remaining is not None and remaining <= 0:
                ragas_runner.deadline_exceeded = True
                generation_error_type = "TimeoutError"
                break
            retry_after = _retry_after_seconds(error)
            base = 1.0 * (2 ** attempt)
            delay = (
                retry_after
                if retry_after is not None
                else min(
                    ragas_runner.max_backoff_seconds,
                    base + random.uniform(0.0, base * 0.25),
                )
            )
            if remaining is not None and delay >= remaining:
                ragas_runner.deadline_exceeded = True
                generation_error_type = "TimeoutError"
                break
            sleep(delay)

    if response is None or captured is None:
        return EvaluationResult(
            case_id=case.case_id,
            user_input=case.user_input,
            response="",
            retrieved_contexts=[],
            reference=case.reference,
            expected_document=case.expected_document,
            expected_page=case.expected_page,
            expected_evidence_ids=case.expected_evidence_ids,
            retrieved_evidence_ids=[],
            answer_kind="document",
            expected_answer_kind=case.expected_answer_kind,
            retrieval_latency_ms=0,
            generation_latency_ms=0,
            total_latency_ms=0,
            metric_scores=metric_scores,
            metric_errors={},
            skipped_metrics=list(selected_metrics),
            status="failed",
            error_type=generation_error_type,
        )

    cited_sources = [
        {"document": source.document, "page": source.page}
        for source in response.sources
    ]
    deterministic, deterministic_skipped = _deterministic_scores(
        case,
        response.answer,
        response.answer_kind,
        captured,
        cited_sources,
        selected_metrics,
    )
    metric_scores.update(deterministic)
    skipped_metrics.extend(deterministic_skipped)

    ragas_selected = [
        name for name in selected_metrics if name in RAGAS_METRIC_NAMES
    ]
    if ragas_selected:
        ragas_scores, ragas_errors, ragas_skipped = ragas_runner.score(
            case,
            response.answer,
            captured.retrieved_contexts,
            case.reference,
        )
        metric_scores.update(ragas_scores)
        metric_errors.update(ragas_errors)
        metric_error_details = dict(ragas_runner.error_details)
        skipped_metrics.extend(ragas_skipped)
        rate_limit_metrics = list(ragas_runner.rate_limit_metrics)
    else:
        rate_limit_metrics = []
        metric_error_details = {}

    status = "failed" if metric_errors else (
        "skipped" if not any(value is not None for value in metric_scores.values())
        else "evaluated"
    )
    return EvaluationResult(
        case_id=case.case_id,
        user_input=case.user_input,
        response=response.answer,
        retrieved_contexts=captured.retrieved_contexts,
        reference=case.reference,
        expected_document=case.expected_document,
        expected_page=case.expected_page,
        expected_evidence_ids=case.expected_evidence_ids,
        retrieved_evidence_ids=captured.retrieved_evidence_ids,
        answer_kind=response.answer_kind,
        expected_answer_kind=case.expected_answer_kind,
        retrieval_latency_ms=captured.retrieval_latency_ms,
        generation_latency_ms=captured.generation_latency_ms,
        total_latency_ms=captured.total_latency_ms,
        metric_scores=metric_scores,
        metric_errors=metric_errors,
        metric_error_details=metric_error_details,
        skipped_metrics=list(dict.fromkeys(skipped_metrics)),
        rate_limit_metrics=rate_limit_metrics,
        status=status,
        cited_document_pages=[
            f"{source['document']}#page={source['page']}" for source in cited_sources
        ],
    )


def _model_label(settings: Settings, provider: str) -> str:
    """Returns a provider/model label without credentials."""
    return f"{provider}:{_model_id(settings, provider)}"


def _diagnostic_category(result: EvaluationResult) -> str:
    if result.expected_answer_kind == "general":
        return "general_chat"
    if result.reference is None:
        return "unsupported_questions"
    return "answerable_document_questions"


def build_summary(
    results: Sequence[EvaluationResult],
    *,
    selected_metrics: Sequence[str],
    top_k: int,
    dataset_version: str,
    settings: Settings,
    duration_ms: float,
    dataset_size: int | None = None,
    cleanup_errors: Sequence[Exception] = (),
    evaluation_fingerprint: str | None = None,
    prompt_variant: str = "current",
    deadline_exceeded: bool = False,
) -> dict[str, Any]:
    """Creates aggregate metrics, coverage, thresholds, and pass/fail status."""
    metric_means: dict[str, float | None] = {}
    metric_counts: dict[str, int] = {}
    metric_failures: dict[str, int] = {}
    metric_skipped: dict[str, int] = {}
    metric_applicable: dict[str, int] = {}
    metric_rate_limits: dict[str, int] = {}
    for name in selected_metrics:
        values = [
            result.metric_scores.get(name)
            for result in results
            if isinstance(result.metric_scores.get(name), (int, float))
        ]
        metric_means[name] = sum(values) / len(values) if values else None
        metric_counts[name] = len(values)
        metric_failures[name] = sum(name in result.metric_errors for result in results)
        metric_skipped[name] = sum(name in result.skipped_metrics for result in results)
        metric_applicable[name] = len(results) - metric_skipped[name]
        metric_rate_limits[name] = sum(
            name in result.rate_limit_metrics for result in results
        )

    diagnostic_groups: dict[str, list[EvaluationResult]] = {
        "answerable_document_questions": [],
        "unsupported_questions": [],
        "general_chat": [],
    }
    for result in results:
        diagnostic_groups[_diagnostic_category(result)].append(result)
    diagnostic_metrics = {}
    for category, category_results in diagnostic_groups.items():
        category_means = {}
        category_counts = {}
        for name in selected_metrics:
            values = [
                result.metric_scores.get(name)
                for result in category_results
                if isinstance(result.metric_scores.get(name), (int, float))
            ]
            category_means[name] = (
                sum(values) / len(values) if values else None
            )
            category_counts[name] = len(values)
        diagnostic_metrics[category] = {
            "case_count": len(category_results),
            "metric_means": category_means,
            "metric_counts": category_counts,
        }

    evaluated = sum(result.status == "evaluated" for result in results)
    skipped = sum(result.status == "skipped" for result in results)
    failed = sum(result.status == "failed" for result in results)
    coverage = evaluated / len(results) if results else 0.0
    thresholds = {
        name: DEFAULT_THRESHOLDS[name] for name in selected_metrics
    }
    cleanup_failures = [
        {"error_type": type(error).__name__, "detail": str(error)}
        for error in cleanup_errors
    ]
    applicable_count = sum(metric_applicable.values())
    required_metric_coverage = (
        sum(metric_counts.values()) / applicable_count
        if applicable_count
        else 0.0
    )
    evaluation_incomplete = bool(
        cleanup_failures
        or any(metric_failures.values())
        or failed
        or skipped
        or deadline_exceeded
    )
    passed = (
        failed == 0
        and skipped == 0
        and coverage == 1.0
        and not cleanup_failures
        and not deadline_exceeded
        and all(
            metric_means[name] is not None
            and metric_means[name] >= thresholds[name]
            for name in selected_metrics
            if metric_applicable[name]
        )
    )
    return {
        "status": "passed" if passed else "failed",
        "dataset_version": dataset_version,
        "evaluation_fingerprint": evaluation_fingerprint,
        "prompt_variant": prompt_variant,
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "top_k": top_k,
        "selected_metrics": list(selected_metrics),
        "configured_thresholds": thresholds,
        "metric_means": metric_means,
        "diagnostic_metrics": diagnostic_metrics,
        "metric_counts": metric_counts,
        "metric_success_counts": metric_counts,
        "metric_failures": metric_failures,
        "metric_failed_counts": metric_failures,
        "metric_skipped_counts": metric_skipped,
        "metric_applicable_counts": metric_applicable,
        "metric_rate_limit_failures": metric_rate_limits,
        "metric_sample_sizes": {
            name: len(results) for name in selected_metrics
        },
        "metric_coverage": {
            name: (
                metric_counts[name] / metric_applicable[name]
                if metric_applicable[name]
                else 0.0
            )
            for name in selected_metrics
        },
        "evaluated_examples": evaluated,
        "skipped_examples": skipped,
        "failed_evaluations": failed,
        "total_examples": len(results),
        "dataset_size": dataset_size if dataset_size is not None else len(results),
        "selected_case_count": len(results),
        "evaluation_coverage": coverage,
        "required_metric_coverage": required_metric_coverage,
        "evaluation_incomplete": evaluation_incomplete,
        "deadline_exceeded": deadline_exceeded,
        "cleanup_errors": cleanup_failures,
        "evaluation_duration_ms": round(duration_ms, 1),
        "generator_model": _model_label(settings, settings.chat_provider),
        "evaluator_model": _model_label(settings, settings.ragas_judge_provider),
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "ragas_version": ragas_version(),
        "evaluation_results": [result.model_dump() for result in results],
    }


def ragas_version() -> str:
    """Returns the installed RAGAS version or a setup marker."""
    try:
        return version("ragas")
    except PackageNotFoundError:
        return "not-installed"


def evaluation_fingerprint(
    settings: Settings,
    dataset: EvaluationDataset,
    top_k: int,
    selected_metrics: Sequence[str],
    prompt_variant: str = "current",
    *,
    legacy_safeguards: bool = False,
) -> str:
    """Creates a compatibility key for reusable evaluation checkpoints."""
    payload = {
        "dataset": dataset.model_dump(mode="json"),
        "top_k": top_k,
        "metrics": list(selected_metrics),
        "prompt_variant": prompt_variant,
        "chat_provider": settings.chat_provider,
        "chat_model": _model_id(settings, settings.chat_provider),
        "judge_provider": settings.ragas_judge_provider,
        "judge_model": _model_id(settings, settings.ragas_judge_provider),
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "embedding_provider": settings.embedding_provider,
        "retrieval_reranker": settings.retrieval_reranker,
        "retrieval_reranker_model": settings.retrieval_reranker_model,
        "retrieval_context_size": settings.retrieval_context_size,
        "retrieval_dense_candidates": settings.retrieval_dense_candidates,
        "retrieval_lexical_candidates": settings.retrieval_lexical_candidates,
    }
    if legacy_safeguards:
        payload.update({
            "timeout_seconds": 60,
            "max_retries": 1,
            "max_concurrency": 1,
            "request_delay_seconds": 1.0,
            "deadline_seconds": 900,
        })
    else:
        payload.update({
            "timeout_seconds": settings.ragas_timeout_seconds,
            "max_retries": settings.ragas_max_retries,
            "max_concurrency": settings.ragas_max_concurrency,
            "request_delay_seconds": settings.ragas_request_delay_seconds,
            "max_backoff_seconds": settings.ragas_max_backoff_seconds,
            "deadline_seconds": settings.ragas_evaluation_deadline_seconds,
        })
    return sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def write_checkpoint(report: dict[str, Any], path: Path) -> None:
    """Atomically saves a resumable evaluation checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def load_checkpoint(
    path: Path,
    fingerprint: str,
    compatible_fingerprints: Sequence[str] = (),
) -> dict[str, Any]:
    """Loads and validates a checkpoint for the requested configuration."""
    if not path.is_file():
        raise EvaluationSetupError(f"Resume checkpoint does not exist: {path}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvaluationSetupError(
            f"Could not read resume checkpoint {path}: {type(error).__name__}"
        ) from error
    if report.get("evaluation_fingerprint") not in {
        fingerprint,
        *compatible_fingerprints,
    }:
        raise EvaluationSetupError(
            "Resume checkpoint is incompatible with the dataset, model or "
            "evaluation configuration"
        )
    return report


def retry_failed_metrics(
    existing: EvaluationResult,
    case: EvaluationDatasetCase,
    selected_metrics: Sequence[str],
    ragas_runner: RagasMetricRunner,
) -> EvaluationResult:
    """Reuses captured answer/context and retries only failed RAGAS metrics."""
    failed = [
        name for name in selected_metrics
        if name in RAGAS_METRIC_NAMES and name in existing.metric_errors
    ]
    if not failed:
        return existing
    scores, errors, skipped = ragas_runner.score(
        case,
        existing.response,
        existing.retrieved_contexts,
        case.reference,
        selected_metrics=failed,
    )
    metric_scores = dict(existing.metric_scores)
    metric_errors = dict(existing.metric_errors)
    metric_error_details = dict(existing.metric_error_details)
    metric_scores.update(scores)
    for name in failed:
        metric_errors.pop(name, None)
        metric_error_details.pop(name, None)
    metric_errors.update(errors)
    metric_error_details.update(ragas_runner.error_details)
    skipped_metrics = list(existing.skipped_metrics)
    skipped_metrics.extend(name for name in skipped if name not in skipped_metrics)
    rate_limit_metrics = [
        name for name in existing.rate_limit_metrics if name not in failed
    ]
    rate_limit_metrics.extend(ragas_runner.rate_limit_metrics)
    status = "failed" if metric_errors else (
        "skipped"
        if not any(value is not None for value in metric_scores.values())
        else "evaluated"
    )
    return existing.model_copy(update={
        "metric_scores": metric_scores,
        "metric_errors": metric_errors,
        "metric_error_details": metric_error_details,
        "skipped_metrics": skipped_metrics,
        "rate_limit_metrics": rate_limit_metrics,
        "status": status,
        "error_type": None,
    })


def run_evaluation(
    settings: Settings,
    *,
    dataset: EvaluationDataset,
    top_k: int,
    selected_metrics: Sequence[str],
    limit: int | None = None,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    prompt_variant: str = "current",
) -> dict[str, Any]:
    """Runs the evaluation against one ephemeral synthetic document index."""
    if not settings.ragas_enabled:
        raise EvaluationSetupError(
            "Live RAGAS evaluation is disabled. Set RAGAS_ENABLED=true."
        )
    ragas_metrics = (
        build_ragas_metrics(settings)
        if any(name in RAGAS_METRIC_NAMES for name in selected_metrics)
        else {}
    )
    ragas_runner = RagasMetricRunner(
        ragas_metrics,
        selected_metrics,
        settings.ragas_max_concurrency,
        max_retries=settings.ragas_max_retries,
        request_delay_seconds=settings.ragas_request_delay_seconds,
        max_backoff_seconds=settings.ragas_max_backoff_seconds,
        deadline_seconds=settings.ragas_evaluation_deadline_seconds,
    )
    ragas_runner.generation_max_retries = settings.model_max_retries
    ragas_runner.overall_deadline_at = (
        monotonic() + settings.ragas_evaluation_deadline_seconds
    )
    started = perf_counter()
    cases = dataset.cases if limit is None else dataset.cases[:limit]
    fingerprint = evaluation_fingerprint(
        settings, dataset, top_k, selected_metrics, prompt_variant
    )
    legacy_fingerprint = evaluation_fingerprint(
        settings,
        dataset,
        top_k,
        selected_metrics,
        prompt_variant,
        legacy_safeguards=True,
    )
    existing_by_id: dict[str, EvaluationResult] = {}
    if resume:
        if checkpoint_path is None:
            raise EvaluationSetupError(
                "--resume requires a checkpoint output directory"
            )
        checkpoint = load_checkpoint(
            checkpoint_path,
            fingerprint,
            (legacy_fingerprint,),
        )
        existing_by_id = {
            item["case_id"]: EvaluationResult.model_validate(item)
            for item in checkpoint["evaluation_results"]
        }
    results: list[EvaluationResult] = []
    if resume:
        results = [
            existing_by_id[case.case_id]
            for case in cases
            if case.case_id in existing_by_id
        ]
    result_indexes = {
        result.case_id: index for index, result in enumerate(results)
    }
    deadline_exceeded = False
    cleanup_errors: list[Exception] = []
    original_error: Exception | None = None
    temporary = TemporaryDirectory(prefix="edis-ragas-")
    try:
        root = Path(temporary.name)
        with tracing_context(enabled=False):
            eval_settings = replace(
                settings,
                storage_dir=root / "storage",
                output_dir=root / "output",
                model_max_retries=0,
            )
            prompt_patch = (
                patch.object(
                    PromptManager,
                    "document_chat",
                    PromptManager.document_chat_evaluation_candidate,
                )
                if prompt_variant == "candidate"
                else ExitStack()
            )
            with patch.object(
                chromadb,
                "PersistentClient",
                side_effect=AssertionError(
                    "RAGAS evaluation attempted to initialize persistent ChromaDB"
                ),
            ), prompt_patch:
                portal = PortalService(eval_settings)
                session_id = portal.create_session(EVAL_USER)["session_id"]
                index = chromadb.EphemeralClient(
                    chromadb.Settings(anonymized_telemetry=False)
                )
                portal.index._chroma = index
                reranker = portal.index.reranker
                if hasattr(reranker, "cache_dir"):
                    reranker.cache_dir = settings.storage_root / "reranker_models"
                try:
                    with patch.object(portal.index, "_client", return_value=index):
                        documents = (
                            enterprise_benchmark_document_bytes()
                            if dataset.dataset_version == BENCHMARK_DATASET_VERSION
                            else {HANDBOOK: handbook_bytes()}
                        )
                        portal.ingest(
                            session_id,
                            EVAL_USER,
                            [
                                parse_bytes(filename, content, eval_settings)
                                for filename, content in documents.items()
                            ],
                        )
                        for case in cases:
                            if (
                                monotonic() >= ragas_runner.overall_deadline_at
                            ):
                                ragas_runner.deadline_exceeded = True
                                deadline_exceeded = True
                                break
                            existing = existing_by_id.get(case.case_id)
                            if existing is not None and existing.response:
                                result = retry_failed_metrics(
                                    existing,
                                    case,
                                    selected_metrics,
                                    ragas_runner,
                                )
                            else:
                                result = evaluate_case(
                                    portal,
                                    session_id,
                                    case,
                                    top_k,
                                    selected_metrics,
                                    ragas_runner,
                                )
                            if case.case_id in result_indexes:
                                results[result_indexes[case.case_id]] = result
                            else:
                                result_indexes[case.case_id] = len(results)
                                results.append(result)
                            if checkpoint_path is not None:
                                checkpoint_report = build_summary(
                                    results,
                                    selected_metrics=selected_metrics,
                                    top_k=top_k,
                                    dataset_version=dataset.dataset_version,
                                    settings=settings,
                                    duration_ms=(perf_counter() - started) * 1000,
                                    dataset_size=len(dataset.cases),
                                    evaluation_fingerprint=fingerprint,
                                    prompt_variant=prompt_variant,
                                )
                                write_checkpoint(checkpoint_report, checkpoint_path)
                            if ragas_runner.deadline_exceeded:
                                deadline_exceeded = True
                                break
                except Exception as error:
                    original_error = error
                    if cleanup_errors:
                        original_error.cleanup_errors = cleanup_errors
                    raise
                finally:
                    cleanup_errors.extend(
                        _cleanup_evaluation_resources(portal, index, session_id)
                    )
    except Exception as error:
        original_error = error
        raise
    finally:
        try:
            temporary.cleanup()
        except Exception as error:
            cleanup_errors.append(error)
            if original_error is not None:
                original_error.cleanup_errors = cleanup_errors
    duration_ms = (perf_counter() - started) * 1000
    report = build_summary(
        results,
        selected_metrics=selected_metrics,
        top_k=top_k,
        dataset_version=dataset.dataset_version,
        settings=settings,
        duration_ms=duration_ms,
        dataset_size=len(dataset.cases),
        cleanup_errors=cleanup_errors,
        evaluation_fingerprint=fingerprint,
        prompt_variant=prompt_variant,
        deadline_exceeded=deadline_exceeded,
    )
    if checkpoint_path is not None:
        write_checkpoint(report, checkpoint_path)
    return report


def _cleanup_evaluation_resources(
    portal: PortalService,
    index: Any,
    session_id: str,
) -> list[Exception]:
    """Releases evaluation resources and reports every cleanup failure."""
    failures: list[Exception] = []
    try:
        portal.index.delete_session(session_id, EVAL_USER)
    except Exception as error:
        failures.append(error)
    try:
        index.close()
    except Exception as error:
        failures.append(error)
    portal.index._chroma = None
    return failures


def write_reports(report: dict[str, Any], output_dir: Path) -> None:
    """Writes JSON and CSV evaluation reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results = report["evaluation_results"]
    json_result = {
        "dataset_version": report["dataset_version"],
        "evaluation_timestamp": report["evaluation_timestamp"],
        "evaluation_results": results,
    }
    (output_dir / "evaluation_results.json").write_text(
        json.dumps(json_result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    summary = {
        key: value for key, value in report.items() if key != "evaluation_results"
    }
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    base_fields = [
        "case_id",
        "user_input",
        "response",
        "expected_answer_kind",
        "answer_kind",
        "reference",
        "expected_document",
        "expected_page",
        "expected_evidence_ids",
        "retrieved_evidence_ids",
        "retrieved_contexts",
        "retrieval_latency_ms",
        "generation_latency_ms",
        "total_latency_ms",
        "status",
        "error_type",
        "metric_errors",
        "metric_error_details",
        "rate_limit_metrics",
        "skipped_metrics",
    ]
    metric_fields = list(report["selected_metrics"])
    with (output_dir / "evaluation_results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=base_fields + metric_fields)
        writer.writeheader()
        for result in results:
            row = {
                field: result.get(field, "")
                for field in base_fields
            }
            for field in (
                "expected_evidence_ids",
                "retrieved_evidence_ids",
                "retrieved_contexts",
                "metric_errors",
                "metric_error_details",
                "rate_limit_metrics",
                "skipped_metrics",
            ):
                row[field] = json.dumps(row[field], ensure_ascii=False)
            for metric in metric_fields:
                row[metric] = result["metric_scores"].get(metric)
            writer.writerow(row)


def _arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run optional RAGAS evaluation for EDIS document chat."
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate only; do not call APIs.")
    parser.add_argument("--limit", type=int, help="Limit the number of dataset examples.")
    parser.add_argument("--top-k", type=int, help="Override RAGAS_TOP_K.")
    parser.add_argument("--metrics", help="Comma-separated metric names or 'all'.")
    parser.add_argument("--dataset", type=Path, help="External JSON or JSONL dataset path.")
    parser.add_argument("--output-dir", type=Path, help="Report output directory.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse a compatible checkpoint and retry failed metrics.",
    )
    parser.add_argument(
        "--retry-failed-metrics",
        action="store_true",
        help="Alias for --resume that retries only failed metrics.",
    )
    parser.add_argument(
        "--prompt-candidate",
        action="store_true",
        help="Use the evaluation-only candidate answer prompt.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Runs the standalone RAGAS evaluation CLI."""
    args = _arg_parser().parse_args(argv)
    try:
        settings = Settings.from_env()
        selected_metrics = parse_metric_selection(args.metrics)
        top_k = args.top_k if args.top_k is not None else settings.ragas_top_k
        if not 1 <= top_k <= 12:
            raise EvaluationSetupError("Top-k must be between 1 and 12")
        if args.limit is not None and args.limit < 1:
            raise EvaluationSetupError("--limit must be positive")
        dataset = load_dataset(args.dataset)
        if args.dry_run:
            print(json.dumps({
                "dry_run": True,
                "dataset_version": dataset.dataset_version,
                "dataset_size": len(dataset.cases),
                "case_count": len(dataset.cases) if args.limit is None else min(
                    args.limit, len(dataset.cases)
                ),
                "selected_case_count": (
                    len(dataset.cases)
                    if args.limit is None
                    else min(args.limit, len(dataset.cases))
                ),
                "top_k": top_k,
                "metrics": list(selected_metrics),
                "ragas_enabled": settings.ragas_enabled,
                "ragas_version": ragas_version(),
                "live_api_calls": 0,
            }, indent=2))
            return 0

        if args.retry_failed_metrics and not args.resume:
            raise EvaluationSetupError(
                "--retry-failed-metrics requires --resume"
            )
        output_dir = args.output_dir or settings.output_dir / "evaluations"
        checkpoint_path = output_dir / ".ragas_checkpoint.json"
        report = run_evaluation(
            settings,
            dataset=dataset,
            top_k=top_k,
            selected_metrics=selected_metrics,
            limit=args.limit,
            checkpoint_path=checkpoint_path,
            resume=args.resume or args.retry_failed_metrics,
            prompt_variant="candidate" if args.prompt_candidate else "current",
        )
        write_reports(report, output_dir)
        print(json.dumps({
            "status": report["status"],
            "dataset_version": report["dataset_version"],
            "dataset_size": report["dataset_size"],
            "selected_case_count": report["selected_case_count"],
            "evaluated_examples": report["evaluated_examples"],
            "skipped_examples": report["skipped_examples"],
            "failed_evaluations": report["failed_evaluations"],
            "evaluation_coverage": report["evaluation_coverage"],
            "evaluation_incomplete": report["evaluation_incomplete"],
            "cleanup_errors": report["cleanup_errors"],
            "output_dir": str(output_dir),
        }, indent=2))
        return 0 if report["status"] == "passed" else 1
    except (EvaluationSetupError, ValueError, OSError) as error:
        print(json.dumps({
            "setup_error": type(error).__name__,
            "detail": str(error),
        }))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
