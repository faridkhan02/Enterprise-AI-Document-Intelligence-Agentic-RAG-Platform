import asyncio
import json
import subprocess
import sys
import time
import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ai_module import evals
from app.ai_module import ragas_evaluation
from app.ai_module.prompt_manager import PromptManager
from app.ai_module.ragas_evaluation import (
    RAGAS_METRIC_NAMES,
    BENCHMARK_DATASET_VERSION,
    EvaluationDataset,
    EvaluationDatasetCase,
    EvaluationResult,
    RagasFastEmbedAdapter,
    RagasMetricRunner,
    CapturedChatExecution,
    _deterministic_scores,
    build_summary,
    build_ragas_metrics,
    benchmark_dataset,
    builtin_dataset,
    evaluation_fingerprint,
    evaluate_case,
    execute_chat,
    load_checkpoint,
    load_dataset,
    main,
    parse_metric_selection,
    run_evaluation,
    retry_failed_metrics,
    write_reports,
    write_checkpoint,
)
from app.config.config import Settings


def grounded_case():
    return EvaluationDatasetCase(
        case_id="grounded",
        user_input="What is the deadline?",
        expected_answer_kind="document",
        reference="The deadline is 45 days.",
        expected_document="handbook.pdf",
        expected_page=2,
        expected_evidence_ids=["handbook.pdf#page=2"],
    )


def test_builtin_dataset_reuses_synthetic_handbook_facts():
    dataset = builtin_dataset()

    assert dataset.dataset_version == "edis-synthetic-handbook-v1"
    assert len(dataset.cases) == 7
    assert evals.handbook_bytes().startswith(b"%PDF")
    assert dataset.cases[0].reference == (
        "Expense claims must be submitted within 45 calendar days after the trip ends."
    )


def test_enterprise_benchmark_distribution_and_evidence():
    dataset = benchmark_dataset()
    assert dataset.dataset_version == BENCHMARK_DATASET_VERSION
    assert len(dataset.cases) == 20
    assert Counter(case.case_category for case in dataset.cases) == {
        "factual": 8,
        "paraphrased": 4,
        "multi_document": 3,
        "missing_evidence": 3,
        "general": 2,
    }
    assert len({case.case_id for case in dataset.cases}) == 20

    documents = {
        filename: ragas_evaluation.parse_bytes(
            filename,
            content,
            Settings(storage_dir=Path("storage")),
        )
        for filename, content in ragas_evaluation.enterprise_benchmark_document_bytes().items()
    }
    pages = {
        f"{filename}#page={page.number}": page.text
        for filename, document in documents.items()
        for page in document.pages
    }
    for case in dataset.cases:
        if case.reference is None:
            continue
        assert case.expected_document is not None
        assert case.expected_page is not None
        primary = f"{case.expected_document}#page={case.expected_page}"
        assert primary in case.expected_evidence_ids
        assert all(evidence_id in pages for evidence_id in case.expected_evidence_ids)
        source_text = "\n".join(pages[evidence_id] for evidence_id in case.expected_evidence_ids)
        for sentence in case.reference.rstrip(".").split(". "):
            assert sentence in source_text

    multi_document_cases = [
        case for case in dataset.cases
        if case.case_category == "multi_document"
    ]
    assert len(multi_document_cases) == 3
    assert all(
        len({evidence_id.split("#")[0] for evidence_id in case.expected_evidence_ids}) > 1
        for case in multi_document_cases
    )


def test_dataset_rejects_duplicate_case_ids():
    with pytest.raises(ValueError, match="case_id values must be unique"):
        EvaluationDataset(
            dataset_version="test",
            cases=[
                EvaluationDatasetCase(
                    case_id="duplicate",
                    user_input="One",
                    expected_answer_kind="general",
                ),
                EvaluationDatasetCase(
                    case_id="duplicate",
                    user_input="Two",
                    expected_answer_kind="general",
                ),
            ],
        )


def test_document_answer_prompts_require_complete_grounded_sentences():
    production = PromptManager.document_chat().messages[0].prompt.template
    candidate = PromptManager.document_chat_evaluation_candidate().messages[0].prompt.template

    for template in (production, candidate):
        assert "complete, informative sentences" in template
        assert "Use only evidence from the document excerpts" in template
        assert "If the excerpts do not support an answer" in template
    assert "bare numbers, single words, or fragments" in production
    assert "bare numbers, single words, or fragments" in candidate
    assert "If the excerpts do not support an answer" in candidate


def test_dataset_schema_validation_and_jsonl_loading(tmp_path):
    path = tmp_path / "dataset.jsonl"
    path.write_text(
        json.dumps({
            "case_id": "one",
            "user_input": "Question",
            "expected_answer_kind": "general",
        }) + "\n",
        encoding="utf-8",
    )

    dataset = load_dataset(path)

    assert dataset.cases[0].case_id == "one"
    with pytest.raises(ValueError):
        EvaluationDatasetCase(
            case_id="bad",
            user_input="Question",
            expected_answer_kind="document",
            expected_document="handbook.pdf",
        )


def test_external_json_dataset_schema_validation(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({
        "dataset_version": "external-v1",
        "cases": [{
            "case_id": "unsupported",
            "user_input": "Unknown fact",
            "expected_answer_kind": "document",
        }],
    }), encoding="utf-8")

    assert load_dataset(path).dataset_version == "external-v1"


def test_metric_selection_rejects_unknown_names():
    assert parse_metric_selection("faithfulness,routing_accuracy") == (
        "faithfulness",
        "routing_accuracy",
    )
    with pytest.raises(Exception):
        parse_metric_selection("unknown")


def test_ragas_safeguard_defaults_are_bounded():
    settings = Settings(
        storage_dir=Path("storage"),
        groq_api_key="secret-key",
        ragas_enabled=True,
    )

    assert settings.ragas_max_concurrency == 1
    assert settings.ragas_timeout_seconds == 60
    assert settings.ragas_max_retries == 2
    assert settings.ragas_max_backoff_seconds == 30
    assert settings.ragas_evaluation_deadline_seconds == 600

    with pytest.raises(ValueError, match="max concurrency"):
        Settings(
            storage_dir=Path("storage"),
            groq_api_key="secret-key",
            ragas_enabled=True,
            ragas_max_concurrency=2,
        ).validate()


class FakeMetric:
    def __init__(self, value):
        self.value = value

    async def ascore(self, **_kwargs):
        return SimpleNamespace(value=self.value)


class FailingMetric:
    async def ascore(self, **_kwargs):
        raise TimeoutError("provider timeout")


class InvalidMetric:
    async def ascore(self, **_kwargs):
        return SimpleNamespace(value=2)


def test_ragas_metric_runner_integrates_supported_metrics():
    metrics = {name: FakeMetric(0.8) for name in RAGAS_METRIC_NAMES}
    runner = RagasMetricRunner(metrics, RAGAS_METRIC_NAMES, 1)

    scores, errors, skipped = runner.score(
        grounded_case(),
        "The deadline is 45 days.",
        ["The deadline is 45 days."],
        grounded_case().reference,
    )

    assert scores == {name: 0.8 for name in RAGAS_METRIC_NAMES}
    assert errors == {}
    assert skipped == []


def test_ragas_metric_runner_skips_missing_reference_and_preserves_failures():
    case = EvaluationDatasetCase(
        case_id="unsupported",
        user_input="Unknown",
        expected_answer_kind="document",
    )
    metrics = {
        "answer_relevancy": FakeMetric(0.7),
        "context_precision": FailingMetric(),
        "context_recall": InvalidMetric(),
    }
    runner = RagasMetricRunner(
        metrics,
        ("answer_relevancy", "context_precision", "context_recall"),
        1,
    )

    scores, errors, skipped = runner.score(case, "I don't know.", [], None)

    assert scores["answer_relevancy"] == 0.7
    assert scores["context_precision"] is None
    assert scores["context_recall"] is None
    assert skipped == ["context_precision", "context_recall"]
    assert errors == {}


def test_ragas_metric_runner_reports_provider_timeout_without_zero(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        ragas_evaluation.logger,
        "warning",
        lambda event, **kwargs: warnings.append((event, kwargs)),
    )
    runner = RagasMetricRunner(
        {"faithfulness": FailingMetric()},
        ("faithfulness",),
        1,
    )

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        ["context"],
        grounded_case().reference,
    )

    assert scores["faithfulness"] is None
    assert errors["faithfulness"] == "TimeoutError"
    assert skipped == []
    assert warnings == [(
        "ragas_provider_timeout",
        {
            "case_id": grounded_case().case_id,
            "metric_name": "faithfulness",
            "provider_exception": "TimeoutError",
        },
    )]


def test_ragas_metric_runner_reports_invalid_model_score_without_zero():
    runner = RagasMetricRunner(
        {"faithfulness": InvalidMetric()},
        ("faithfulness",),
        1,
    )

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        ["context"],
        grounded_case().reference,
    )

    assert scores["faithfulness"] is None
    assert errors["faithfulness"] == "ValueError"
    assert skipped == []


class MockRateLimitError(Exception):
    status_code = 429

    def __init__(self, retry_after="4"):
        super().__init__("rate limit")
        self.response = SimpleNamespace(
            headers={"Retry-After": retry_after},
        )


class MockAuthError(Exception):
    status_code = 401


class RetryMetric:
    def __init__(self, error):
        self.error = error
        self.attempts = 0

    async def ascore(self, **_kwargs):
        self.attempts += 1
        if self.attempts == 1:
            raise self.error
        return SimpleNamespace(value=0.8)


def test_rate_limit_retry_respects_retry_after_and_avoids_sdk_multiplication(
    monkeypatch,
):
    metric = RetryMetric(MockRateLimitError())
    runner = RagasMetricRunner(
        {"answer_relevancy": metric},
        ("answer_relevancy",),
        1,
        max_retries=1,
        request_delay_seconds=0,
        deadline_seconds=10,
    )
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(ragas_evaluation.asyncio, "sleep", fake_sleep)

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        [],
        None,
    )

    assert scores["answer_relevancy"] == 0.8
    assert errors == {}
    assert skipped == []
    assert metric.attempts == 2
    assert sleeps == [4.0]
    assert runner.rate_limit_metrics == []


def test_instructor_retry_exception_does_not_add_nested_local_retry(monkeypatch):
    class InstructorRetryException(Exception):
        def __init__(self):
            super().__init__("retry exhausted")
            self.failed_attempts = [
                SimpleNamespace(exception=MockRateLimitError("2")),
            ]

    metric = RetryMetric(InstructorRetryException())
    runner = RagasMetricRunner(
        {"answer_relevancy": metric},
        ("answer_relevancy",),
        1,
        max_retries=1,
        deadline_seconds=10,
    )
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(ragas_evaluation.asyncio, "sleep", fake_sleep)

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        [],
        None,
    )

    assert scores["answer_relevancy"] is None
    assert errors["answer_relevancy"] == "InstructorRetryException"
    assert skipped == []
    assert metric.attempts == 1
    assert sleeps == []
    assert runner.error_details["answer_relevancy"] == "MockRateLimitError"
    assert runner.rate_limit_metrics == ["answer_relevancy"]


def test_rate_limit_failure_reports_underlying_provider_exception(monkeypatch):
    class AlwaysRateLimited:
        async def ascore(self, **_kwargs):
            raise MockRateLimitError("1")

    runner = RagasMetricRunner(
        {"answer_relevancy": AlwaysRateLimited()},
        ("answer_relevancy",),
        1,
        max_retries=1,
        deadline_seconds=10,
    )

    async def fake_sleep(_delay):
        return None

    monkeypatch.setattr(ragas_evaluation.asyncio, "sleep", fake_sleep)
    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        [],
        None,
    )

    assert scores["answer_relevancy"] is None
    assert errors["answer_relevancy"] == "MockRateLimitError"
    assert runner.error_details["answer_relevancy"] == "MockRateLimitError"
    assert runner.rate_limit_metrics == ["answer_relevancy"]
    assert skipped == []


def test_permanent_auth_error_is_not_retried(monkeypatch):
    metric = RetryMetric(MockAuthError())
    runner = RagasMetricRunner(
        {"answer_relevancy": metric},
        ("answer_relevancy",),
        1,
        max_retries=3,
        deadline_seconds=10,
    )
    monkeypatch.setattr(
        ragas_evaluation.asyncio,
        "sleep",
        lambda _delay: pytest.fail("permanent error triggered retry"),
    )

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        [],
        None,
    )

    assert scores["answer_relevancy"] is None
    assert errors["answer_relevancy"] == "MockAuthError"
    assert skipped == []
    assert metric.attempts == 1


def test_overall_evaluation_deadline_returns_timeout():
    runner = RagasMetricRunner(
        {"answer_relevancy": FakeMetric(0.8)},
        ("answer_relevancy",),
        1,
        deadline_seconds=0,
    )

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        [],
        None,
    )

    assert scores["answer_relevancy"] is None
    assert errors["answer_relevancy"] == "TimeoutError"
    assert skipped == []


def test_deadline_detaches_blocking_provider_thread_and_preserves_completed_metrics(
    monkeypatch,
):
    warnings = []
    monkeypatch.setattr(
        ragas_evaluation.logger,
        "warning",
        lambda event, **kwargs: warnings.append((event, kwargs)),
    )
    completed = threading.Event()

    def blocking_provider_call():
        time.sleep(0.2)
        completed.set()

    class BlockingMetric:
        async def ascore(self, **_kwargs):
            await asyncio.to_thread(blocking_provider_call)
            return SimpleNamespace(value=0.9)

    runner = RagasMetricRunner(
        {
            "answer_relevancy": FakeMetric(0.8),
            "faithfulness": BlockingMetric(),
        },
        ("answer_relevancy", "faithfulness"),
        1,
        deadline_seconds=0.05,
    )
    started = time.monotonic()

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        ["context"],
        grounded_case().reference,
    )

    elapsed = time.monotonic() - started
    assert elapsed < 0.15
    assert scores["answer_relevancy"] == 0.8
    assert scores["faithfulness"] is None
    assert errors["faithfulness"] == "TimeoutError"
    assert skipped == []
    assert runner.deadline_exceeded is True
    assert completed.wait(1)
    assert warnings == [(
        "ragas_evaluation_deadline_exceeded",
        {
            "case_id": grounded_case().case_id,
            "deadline_seconds": 0.05,
            "selected_metrics": ["answer_relevancy", "faithfulness"],
        },
    )]


def test_subprocess_exits_promptly_without_joining_blocked_provider_thread(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    ready = tmp_path / "ready"
    script = """
import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from app.ai_module.ragas_evaluation import (
    EvaluationDatasetCase,
    RagasMetricRunner,
)

checkpoint = Path(sys.argv[1])
ready = Path(sys.argv[2])

def blocked_provider():
    time.sleep(5)
    checkpoint.write_text(
        json.dumps({"expired_result": True}),
        encoding="utf-8",
    )

class BlockingMetric:
    async def ascore(self, **_kwargs):
        await asyncio.to_thread(blocked_provider)
        return SimpleNamespace(value=0.9)

case = EvaluationDatasetCase(
    case_id="subprocess_deadline",
    user_input="Question",
    expected_answer_kind="document",
    reference="Reference",
)
runner = RagasMetricRunner(
    {"faithfulness": BlockingMetric()},
    ("faithfulness",),
    1,
    deadline_seconds=0.05,
)
ready.write_text("ready", encoding="utf-8")
scores, errors, skipped = runner.score(
    case,
    "Answer",
    ["Context"],
    case.reference,
)
checkpoint.write_text(
    json.dumps({
        "scores": scores,
        "errors": errors,
        "skipped": skipped,
    }),
    encoding="utf-8",
)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(checkpoint), str(ready)],
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    ready_deadline = time.monotonic() + 30
    while not ready.exists() and process.poll() is None:
        if time.monotonic() >= ready_deadline:
            process.kill()
            process.wait()
            pytest.fail("subprocess did not reach the deadline test")
        time.sleep(0.05)
    assert ready.exists()
    started = time.monotonic()
    try:
        assert process.wait(timeout=3) == 0
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        pytest.fail("subprocess joined the blocked provider thread")
    elapsed = time.monotonic() - started

    assert elapsed < 2.5
    assert json.loads(checkpoint.read_text(encoding="utf-8")) == {
        "scores": {"faithfulness": None},
        "errors": {"faithfulness": "TimeoutError"},
        "skipped": [],
    }


def test_overall_deadline_stops_retry_wait_before_sleep(monkeypatch):
    class AlwaysRateLimited:
        async def ascore(self, **_kwargs):
            raise MockRateLimitError("2")

    runner = RagasMetricRunner(
        {"answer_relevancy": AlwaysRateLimited()},
        ("answer_relevancy",),
        1,
        max_retries=2,
        deadline_seconds=10,
    )
    monkeypatch.setattr(ragas_evaluation, "monotonic", lambda: 10.0)
    runner.overall_deadline_at = 10.5
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(ragas_evaluation.asyncio, "sleep", fake_sleep)

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        [],
        None,
    )

    assert scores["answer_relevancy"] is None
    assert errors["answer_relevancy"] == "TimeoutError"
    assert skipped == []
    assert sleeps == []
    assert runner.deadline_exceeded is True


def test_local_backoff_is_capped_at_30_seconds(monkeypatch):
    metric = RetryMetric(MockRateLimitError(None))
    runner = RagasMetricRunner(
        {"answer_relevancy": metric},
        ("answer_relevancy",),
        1,
        max_retries=2,
        max_backoff_seconds=30,
        deadline_seconds=60,
    )
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(ragas_evaluation.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(ragas_evaluation.random, "uniform", lambda *_args: 100)

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        [],
        None,
    )

    assert scores["answer_relevancy"] == 0.8
    assert errors == {}
    assert skipped == []
    assert sleeps == [30.0]


def test_retry_failed_metrics_reuses_captured_answer_and_context():
    existing = _evaluated_result()
    existing = existing.model_copy(update={
        "response": "Captured answer",
        "retrieved_contexts": ["Captured context"],
        "metric_scores": {"routing_accuracy": 1.0, "answer_relevancy": None},
        "metric_errors": {"answer_relevancy": "RateLimitError"},
        "rate_limit_metrics": ["answer_relevancy"],
        "status": "failed",
    })
    runner = RagasMetricRunner(
        {"answer_relevancy": FakeMetric(0.8)},
        ("answer_relevancy",),
        1,
    )

    recovered = retry_failed_metrics(
        existing,
        grounded_case(),
        ("routing_accuracy", "answer_relevancy"),
        runner,
    )

    assert recovered.response == "Captured answer"
    assert recovered.retrieved_contexts == ["Captured context"]
    assert recovered.metric_scores["routing_accuracy"] == 1.0
    assert recovered.metric_scores["answer_relevancy"] == 0.8
    assert recovered.metric_errors == {}
    assert recovered.rate_limit_metrics == []
    assert recovered.status == "evaluated"


def test_empty_retrieval_skips_faithfulness():
    runner = RagasMetricRunner(
        {"faithfulness": FakeMetric(0.9)},
        ("faithfulness",),
        1,
    )

    scores, errors, skipped = runner.score(
        grounded_case(),
        "answer",
        [],
        grounded_case().reference,
    )

    assert scores["faithfulness"] is None
    assert errors == {}
    assert skipped == ["faithfulness"]


class FakeEmbedder:
    def embed_query(self, text):
        return [float(len(text))]

    def embed_documents(self, texts):
        return [[float(len(text))] for text in texts]


def test_fastembed_adapter_supports_sync_and_async_ragas_calls():
    adapter = RagasFastEmbedAdapter(FakeEmbedder())

    assert adapter.embed_text("abc") == [3.0]
    assert adapter.embed_texts(["a", "bb"]) == [[1.0], [2.0]]
    assert asyncio.run(adapter.aembed_text("abcd")) == [4.0]


class FakeIndex:
    def search(self, *_args, **_kwargs):
        return [{
            "document": "handbook.pdf",
            "page": 2,
            "text": "The deadline is 45 days.",
            "score": 0.9,
        }]


class FakeDocumentChat:
    def _document_inputs(self, question, messages, context):
        assert question == "What is the deadline?"
        assert messages == []
        return {"context": context}

    def answer(self, question, hits, history):
        assert question == "What is the deadline?"
        assert history == []
        self._document_inputs(question, history, hits)
        return "The deadline is 45 days.", hits


class FakePortal:
    def __init__(self):
        self.index = FakeIndex()
        self.document_chat = FakeDocumentChat()
        self.conversation_ids = []

    def chat(self, _session_id, _user, data):
        self.conversation_ids.append(data.conversation_id)
        hits = self.index.search("sid", "user", data.question, k=data.top_k)
        answer, cited = self.document_chat.answer(data.question, hits, [])
        return SimpleNamespace(
            answer=answer,
            answer_kind="document",
            sources=[
                SimpleNamespace(document=hit["document"], page=hit["page"])
                for hit in cited
            ],
        )


def test_execute_chat_captures_exact_context_and_latency():
    portal = FakePortal()
    response, captured = execute_chat(portal, "sid", grounded_case(), 5)
    execute_chat(portal, "sid", grounded_case(), 5)

    assert response.answer == "The deadline is 45 days."
    assert captured.retrieved_contexts == ["The deadline is 45 days."]
    assert captured.retrieved_evidence_ids == ["handbook.pdf#page=2"]
    assert captured.total_latency_ms >= 0
    assert captured.retrieval_latency_ms >= 0
    assert captured.generation_latency_ms >= 0
    assert portal.conversation_ids[0] != portal.conversation_ids[1]


def test_evaluate_case_calculates_deterministic_metrics(monkeypatch):
    class Portal:
        def chat(self, *_args, **_kwargs):
            return SimpleNamespace(
                answer="I don't know based on the documents",
                answer_kind="document",
                sources=[],
            )

    response = SimpleNamespace(
        answer="I don't know based on the documents",
        answer_kind="document",
        sources=[],
    )
    captured = CapturedChatExecution([], [])
    monkeypatch.setattr(
        "app.ai_module.ragas_evaluation.execute_chat",
        lambda *_args, **_kwargs: (response, captured),
    )

    result = evaluate_case(
        Portal(),
        "sid",
        EvaluationDatasetCase(
            case_id="unsupported",
            user_input="Unknown",
            expected_answer_kind="document",
        ),
        5,
        ("routing_accuracy", "unsupported_handling_accuracy"),
        RagasMetricRunner({}, (), 1),
    )

    assert result.metric_scores["routing_accuracy"] == 1.0
    assert result.metric_scores["unsupported_handling_accuracy"] == 1.0


def test_evaluate_case_retries_transient_generation_until_success(monkeypatch):
    class OpenAITimeoutError(Exception):
        pass

    calls = []
    sleeps = []
    response = SimpleNamespace(
        answer="The deadline is 45 days.",
        answer_kind="document",
        sources=[],
    )
    captured = CapturedChatExecution([], [])

    def execute(*_args):
        calls.append(None)
        if len(calls) == 1:
            raise OpenAITimeoutError("temporary timeout")
        return response, captured

    monkeypatch.setattr(ragas_evaluation, "execute_chat", execute)
    monkeypatch.setattr(ragas_evaluation, "sleep", sleeps.append)
    monkeypatch.setattr(ragas_evaluation.random, "uniform", lambda *_args: 0)
    runner = RagasMetricRunner(
        {},
        ("routing_accuracy",),
        1,
    )
    runner.generation_max_retries = 1

    result = evaluate_case(
        FakePortal(), "sid", grounded_case(), 5, ("routing_accuracy",), runner
    )

    assert len(calls) == 2
    assert sleeps == [1.0]
    assert result.response == "The deadline is 45 days."
    assert result.metric_scores["routing_accuracy"] == 1.0
    assert result.status == "evaluated"


def test_evaluate_case_reports_transient_generation_retry_exhaustion(
    monkeypatch,
):
    class OpenAITimeoutError(Exception):
        pass

    calls = []
    sleeps = []

    def execute(*_args):
        calls.append(None)
        raise OpenAITimeoutError("temporary timeout")

    monkeypatch.setattr(ragas_evaluation, "execute_chat", execute)
    monkeypatch.setattr(ragas_evaluation, "sleep", sleeps.append)
    monkeypatch.setattr(ragas_evaluation.random, "uniform", lambda *_args: 0)
    runner = RagasMetricRunner(
        {},
        ("routing_accuracy",),
        1,
    )
    runner.generation_max_retries = 2

    result = evaluate_case(
        FakePortal(), "sid", grounded_case(), 5, ("routing_accuracy",), runner
    )

    assert len(calls) == 3
    assert sleeps == [1.0, 2.0]
    assert result.response == ""
    assert result.metric_scores["routing_accuracy"] is None
    assert result.error_type == "OpenAITimeoutError"
    assert result.status == "failed"


def test_evaluate_case_enforces_overall_deadline_during_generation(
    monkeypatch,
):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def execute(*_args):
        calls.append(None)
        started.set()
        release.wait()
        return SimpleNamespace(
            answer="late answer",
            answer_kind="document",
            sources=[],
        ), CapturedChatExecution([], [])

    monkeypatch.setattr(ragas_evaluation, "execute_chat", execute)
    runner = RagasMetricRunner(
        {},
        ("routing_accuracy",),
        1,
    )
    runner.generation_max_retries = 2
    runner.overall_deadline_at = time.monotonic() + 0.05

    began = time.monotonic()
    try:
        result = evaluate_case(
            FakePortal(),
            "sid",
            grounded_case(),
            5,
            ("routing_accuracy",),
            runner,
        )
    finally:
        release.set()

    assert started.is_set()
    assert len(calls) == 1
    assert time.monotonic() - began < 0.5
    assert runner.deadline_exceeded is True
    assert result.response == ""
    assert result.error_type == "TimeoutError"
    assert result.status == "failed"


def test_resume_retries_empty_generation_failure(monkeypatch, tmp_path):
    _configure_evaluation_fakes(monkeypatch)
    FakeEvaluationPortal.instances.clear()
    calls = []
    retry_limits = []

    def fake_evaluate(_portal, _session, case, *_args):
        calls.append(case.case_id)
        retry_limits.append(_args[-1].generation_max_retries)
        return _evaluated_result(case.case_id)

    monkeypatch.setattr(ragas_evaluation, "evaluate_case", fake_evaluate)
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )
    checkpoint = tmp_path / "reports" / ".ragas_checkpoint.json"
    dataset = benchmark_dataset()
    selected_cases = dataset.cases[:10]
    original_results = {}
    checkpoint_results = []
    for index, case in enumerate(selected_cases):
        result = _evaluated_result(case.case_id).model_copy(
            update={
                "user_input": case.user_input,
                "response": "Answer",
                "metric_scores": {
                    "routing_accuracy": round(0.1 + index / 100, 2),
                },
            }
        )
        if case.case_id == "security_mfa_requirement":
            result = result.model_copy(
                update={
                    "response": "",
                    "retrieved_contexts": [],
                    "metric_scores": {"routing_accuracy": None},
                    "metric_errors": {},
                    "status": "failed",
                    "error_type": "OpenAITimeoutError",
                }
            )
        else:
            original_results[case.case_id] = (
                result.response,
                result.metric_scores.copy(),
            )
        checkpoint_results.append(result.model_dump())
    write_checkpoint(
        {
            "evaluation_fingerprint": evaluation_fingerprint(
                settings,
                dataset,
                5,
                ("routing_accuracy",),
            ),
            "evaluation_results": checkpoint_results,
        },
        checkpoint,
    )

    report = run_evaluation(
        settings,
        dataset=dataset,
        top_k=5,
        selected_metrics=("routing_accuracy",),
        limit=10,
        checkpoint_path=checkpoint,
        resume=True,
    )

    assert calls == ["security_mfa_requirement"]
    assert retry_limits == [settings.model_max_retries]
    assert FakeEvaluationPortal.instances[-1].settings.model_max_retries == 0
    results_by_id = {
        result["case_id"]: result for result in report["evaluation_results"]
    }
    assert results_by_id["security_mfa_requirement"]["response"] == "Answer"
    assert results_by_id["security_mfa_requirement"]["metric_scores"] == {
        "routing_accuracy": 1.0,
    }
    for case_id, (response, scores) in original_results.items():
        assert results_by_id[case_id]["response"] == response
        assert results_by_id[case_id]["metric_scores"] == scores


def test_deterministic_recall_and_citation_page_matching():
    captured = CapturedChatExecution(
        ["context"],
        ["handbook.pdf#page=2"],
    )
    scores, skipped = _deterministic_scores(
        grounded_case(),
        "answer",
        "document",
        captured,
        [{"document": "handbook.pdf", "page": 2}],
        ("recall_at_5", "citation_page_match", "routing_accuracy"),
    )

    assert scores == {
        "recall_at_5": 1.0,
        "citation_page_match": 1.0,
        "routing_accuracy": 1.0,
    }
    assert skipped == []


def test_summary_never_converts_failed_metric_to_zero():
    settings = Settings(
        storage_dir=Path("storage"),
        groq_api_key="secret-key",
        ragas_enabled=True,
    )
    result = EvaluationResult(
        case_id="failed",
        user_input="Question",
        response="",
        retrieved_contexts=[],
        reference=None,
        expected_document=None,
        expected_page=None,
        expected_evidence_ids=[],
        retrieved_evidence_ids=[],
        answer_kind="document",
        expected_answer_kind="document",
        retrieval_latency_ms=0,
        generation_latency_ms=0,
        total_latency_ms=0,
        metric_scores={"faithfulness": None},
        metric_errors={"faithfulness": "TimeoutError"},
        skipped_metrics=[],
        status="failed",
        error_type="TimeoutError",
    )

    summary = build_summary(
        [result],
        selected_metrics=("faithfulness",),
        top_k=5,
        dataset_version="test",
        settings=settings,
        duration_ms=10,
    )

    assert summary["status"] == "failed"
    assert summary["metric_means"]["faithfulness"] is None
    assert summary["failed_evaluations"] == 1
    assert "secret-key" not in json.dumps(summary)


def test_summary_reports_diagnostics_without_changing_aggregate_scores():
    settings = Settings(
        storage_dir=Path("storage"),
        groq_api_key="test-key",
        ragas_enabled=True,
    )
    results = [
        _evaluated_result("answerable").model_copy(update={
            "reference": "Supported reference.",
            "expected_document": "policy.pdf",
            "expected_page": 1,
            "metric_scores": {
                "routing_accuracy": 1.0,
                "answer_relevancy": 0.8,
                "unsupported_handling_accuracy": None,
            },
            "skipped_metrics": ["unsupported_handling_accuracy"],
        }),
        _evaluated_result("unsupported").model_copy(update={
            "metric_scores": {
                "routing_accuracy": 1.0,
                "answer_relevancy": None,
                "unsupported_handling_accuracy": 1.0,
            },
            "skipped_metrics": ["answer_relevancy"],
        }),
        _evaluated_result("general").model_copy(update={
            "expected_answer_kind": "general",
            "answer_kind": "general",
            "metric_scores": {
                "routing_accuracy": 1.0,
                "answer_relevancy": None,
                "unsupported_handling_accuracy": None,
            },
            "skipped_metrics": [
                "answer_relevancy",
                "unsupported_handling_accuracy",
            ],
        }),
    ]

    summary = build_summary(
        results,
        selected_metrics=(
            "routing_accuracy",
            "answer_relevancy",
            "unsupported_handling_accuracy",
        ),
        top_k=5,
        dataset_version="test",
        settings=settings,
        duration_ms=10,
    )

    assert summary["metric_means"] == {
        "routing_accuracy": 1.0,
        "answer_relevancy": 0.8,
        "unsupported_handling_accuracy": 1.0,
    }
    assert summary["diagnostic_metrics"]["answerable_document_questions"][
        "case_count"
    ] == 1
    assert summary["diagnostic_metrics"]["answerable_document_questions"][
        "metric_means"
    ]["answer_relevancy"] == 0.8
    assert summary["diagnostic_metrics"]["unsupported_questions"][
        "metric_means"
    ]["unsupported_handling_accuracy"] == 1.0
    assert summary["diagnostic_metrics"]["general_chat"]["metric_means"][
        "routing_accuracy"
    ] == 1.0
    assert summary["configured_thresholds"] == {
        "routing_accuracy": 1.0,
        "answer_relevancy": 0.7,
        "unsupported_handling_accuracy": 1.0,
    }


def test_summary_excludes_inapplicable_metrics_from_required_coverage():
    settings = Settings(
        storage_dir=Path("storage"),
        groq_api_key="secret-key",
        ragas_enabled=True,
    )
    results = [
        EvaluationResult(
            case_id=f"case-{index}",
            user_input="Question",
            response="Answer",
            retrieved_contexts=[],
            reference="Reference",
            expected_document=None,
            expected_page=None,
            expected_evidence_ids=[],
            retrieved_evidence_ids=[],
            answer_kind="document",
            expected_answer_kind="document",
            retrieval_latency_ms=0,
            generation_latency_ms=1,
            total_latency_ms=1,
            metric_scores={
                "answer_correctness": score,
                "unsupported_handling_accuracy": None,
            },
            metric_errors=(
                {"answer_correctness": "RateLimitError"}
                if score is None
                else {}
            ),
            skipped_metrics=(
                []
                if score is not None
                else []
            ),
            status="failed" if score is None else "evaluated",
        )
        for index, score in enumerate((1.0, None, 1.0))
    ]
    for result in results:
        result.skipped_metrics.append("unsupported_handling_accuracy")

    summary = build_summary(
        results,
        selected_metrics=("answer_correctness", "unsupported_handling_accuracy"),
        top_k=5,
        dataset_version="test",
        settings=settings,
        duration_ms=10,
    )

    assert summary["status"] == "failed"
    assert summary["metric_success_counts"]["answer_correctness"] == 2
    assert summary["metric_failed_counts"]["answer_correctness"] == 1
    assert summary["metric_skipped_counts"]["answer_correctness"] == 0
    assert summary["metric_applicable_counts"]["answer_correctness"] == 3
    assert summary["metric_applicable_counts"]["unsupported_handling_accuracy"] == 0
    assert summary["required_metric_coverage"] == pytest.approx(2 / 3)
    assert summary["metric_coverage"]["answer_correctness"] == pytest.approx(2 / 3)
    assert summary["metric_coverage"]["unsupported_handling_accuracy"] == 0.0


def test_json_and_csv_reports_are_generated(tmp_path):
    report = {
        "status": "failed",
        "dataset_version": "test",
        "evaluation_timestamp": "2026-01-01T00:00:00Z",
        "top_k": 5,
        "selected_metrics": ["routing_accuracy"],
        "configured_thresholds": {"routing_accuracy": 1.0},
        "metric_means": {"routing_accuracy": 1.0},
        "metric_counts": {"routing_accuracy": 1},
        "metric_failures": {"routing_accuracy": 0},
        "metric_skipped_counts": {"routing_accuracy": 0},
        "evaluated_examples": 1,
        "skipped_examples": 0,
        "failed_evaluations": 0,
        "total_examples": 1,
        "evaluation_coverage": 1.0,
        "evaluation_duration_ms": 1,
        "generator_model": "groq:test",
        "evaluator_model": "groq:test",
        "embedding_model": "BAAI/bge-base-en-v1.5",
        "ragas_version": "0.4.4",
        "evaluation_results": [{
            "case_id": "one",
            "user_input": "Question",
            "response": "Answer",
            "expected_answer_kind": "general",
            "answer_kind": "general",
            "reference": None,
            "expected_document": None,
            "expected_page": None,
            "expected_evidence_ids": [],
            "retrieved_evidence_ids": [],
            "retrieved_contexts": [],
            "retrieval_latency_ms": 0,
            "generation_latency_ms": 1,
            "total_latency_ms": 1,
            "status": "evaluated",
            "error_type": None,
            "metric_scores": {"routing_accuracy": 1.0},
        }],
    }

    write_reports(report, tmp_path)

    assert (tmp_path / "evaluation_results.json").is_file()
    assert (tmp_path / "evaluation_results.csv").is_file()
    assert (tmp_path / "evaluation_summary.json").is_file()
    assert "routing_accuracy" in (tmp_path / "evaluation_results.csv").read_text()


def test_dry_run_does_not_build_ragas_metrics(monkeypatch, capsys):
    settings = Settings(
        storage_dir=Path("storage"),
        groq_api_key="test",
        ragas_enabled=False,
    )
    monkeypatch.setattr(
        "app.ai_module.ragas_evaluation.Settings.from_env",
        staticmethod(lambda: settings),
    )
    monkeypatch.setattr(
        "app.ai_module.ragas_evaluation.build_ragas_metrics",
        lambda _settings: pytest.fail("dry run invoked RAGAS"),
    )

    assert main(["--dry-run", "--limit", "3"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["live_api_calls"] == 0
    assert output["dataset_size"] == 7
    assert output["case_count"] == 3
    assert output["selected_case_count"] == 3


def _evaluated_result(case_id="one"):
    return EvaluationResult(
        case_id=case_id,
        user_input="Question",
        response="Answer",
        retrieved_contexts=[],
        reference=None,
        expected_document=None,
        expected_page=None,
        expected_evidence_ids=[],
        retrieved_evidence_ids=[],
        answer_kind="document",
        expected_answer_kind="document",
        retrieval_latency_ms=0,
        generation_latency_ms=1,
        total_latency_ms=1,
        metric_scores={"routing_accuracy": 1.0},
        metric_errors={},
        skipped_metrics=[],
        status="evaluated",
    )


class FakeEvaluationIndex:
    def __init__(self, *, delete_error=None, close_error=None):
        self._chroma = None
        self.reranker = SimpleNamespace(cache_dir=Path("temporary"))
        self.delete_error = delete_error
        self.close_error = close_error
        self.delete_calls = 0

    def _client(self):
        return self._chroma

    def delete_session(self, *_args):
        self.delete_calls += 1
        if self.delete_error is not None:
            raise self.delete_error


class FakeEvaluationClient:
    def __init__(self, *, close_error=None):
        self.close_error = close_error
        self.close_calls = 0

    def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class FakeEvaluationPortal:
    instances = []

    def __init__(
        self,
        _settings,
        *,
        delete_error=None,
        close_error=None,
    ):
        self.index = FakeEvaluationIndex(
            delete_error=delete_error,
            close_error=close_error,
        )
        self.settings = _settings
        self.client = FakeEvaluationClient(close_error=close_error)
        self.__class__.instances.append(self)

    def create_session(self, _user):
        return {"session_id": "sid"}

    def ingest(self, _session_id, _user, documents):
        self.ingested_documents = [
            getattr(document, "filename", None) for document in documents
        ]
        return {"added_documents": 1}


def _configure_evaluation_fakes(monkeypatch, *, close_error=None, delete_error=None):
    clients = []

    def ephemeral_client(_settings):
        client = FakeEvaluationClient(close_error=close_error)
        clients.append(client)
        return client

    class Portal(FakeEvaluationPortal):
        def __init__(self, settings):
            super().__init__(
                settings,
                delete_error=delete_error,
                close_error=close_error,
            )

    monkeypatch.setattr(ragas_evaluation.chromadb, "EphemeralClient", ephemeral_client)
    monkeypatch.setattr(ragas_evaluation, "PortalService", Portal)
    monkeypatch.setattr(ragas_evaluation, "parse_bytes", lambda *_args: object())
    monkeypatch.setattr(
        ragas_evaluation,
        "evaluate_case",
        lambda *_args: _evaluated_result(),
    )
    return clients


def test_repeated_evaluation_runs_close_isolated_chroma_clients(monkeypatch, tmp_path):
    clients = _configure_evaluation_fakes(monkeypatch)
    FakeEvaluationPortal.instances.clear()
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )

    for _ in range(2):
        report = run_evaluation(
            settings,
            dataset=builtin_dataset(),
            top_k=5,
            selected_metrics=("routing_accuracy",),
            limit=3,
        )
        assert report["selected_case_count"] == 3
        assert report["dataset_size"] == 7

    assert len(clients) == 2
    assert [client.close_calls for client in clients] == [1, 1]
    assert all(
        portal.index.delete_calls == 1
        for portal in FakeEvaluationPortal.instances
    )
    assert all(
        portal.index.reranker.cache_dir == settings.storage_root / "reranker_models"
        for portal in FakeEvaluationPortal.instances
    )


def test_enterprise_benchmark_indexes_three_documents(monkeypatch, tmp_path):
    _configure_evaluation_fakes(monkeypatch)
    FakeEvaluationPortal.instances.clear()
    monkeypatch.setattr(
        ragas_evaluation,
        "parse_bytes",
        lambda filename, _content, _settings: SimpleNamespace(filename=filename),
    )
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )

    report = run_evaluation(
        settings,
        dataset=benchmark_dataset(),
        top_k=5,
        selected_metrics=("routing_accuracy",),
        limit=1,
    )

    assert report["dataset_version"] == BENCHMARK_DATASET_VERSION
    assert FakeEvaluationPortal.instances[-1].ingested_documents == [
        "Employee Travel Policy.pdf",
        "HR Leave Policy.pdf",
        "Information Security Policy.pdf",
    ]


def test_checkpoint_resume_reuses_completed_answers(monkeypatch, tmp_path):
    _configure_evaluation_fakes(monkeypatch)
    calls = []

    def fake_evaluate(_portal, _session, case, *_args):
        calls.append("called")
        return _evaluated_result(case.case_id)

    monkeypatch.setattr(ragas_evaluation, "evaluate_case", fake_evaluate)
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )
    checkpoint = tmp_path / "reports" / ".ragas_checkpoint.json"
    dataset = builtin_dataset()
    first = run_evaluation(
        settings,
        dataset=dataset,
        top_k=5,
        selected_metrics=("routing_accuracy",),
        limit=3,
        checkpoint_path=checkpoint,
    )
    assert first["selected_case_count"] == 3
    assert len(calls) == 3

    resumed = run_evaluation(
        settings,
        dataset=dataset,
        top_k=5,
        selected_metrics=("routing_accuracy",),
        limit=3,
        checkpoint_path=checkpoint,
        resume=True,
    )

    assert resumed["selected_case_count"] == 3
    assert len(calls) == 3
    assert load_checkpoint(checkpoint, resumed["evaluation_fingerprint"])

    incompatible = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
        ragas_request_delay_seconds=2,
    )
    incompatible_fingerprint = evaluation_fingerprint(
        incompatible,
        dataset,
        5,
        ("routing_accuracy",),
    )
    with pytest.raises(Exception, match="incompatible"):
        load_checkpoint(checkpoint, incompatible_fingerprint)


def test_partial_checkpoint_recovers_only_missing_cases(monkeypatch, tmp_path):
    _configure_evaluation_fakes(monkeypatch)
    calls = 0

    def partial_evaluate(_portal, _session, case, *_args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("process interrupted")
        return _evaluated_result(case.case_id)

    monkeypatch.setattr(ragas_evaluation, "evaluate_case", partial_evaluate)
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )
    checkpoint = tmp_path / "reports" / ".ragas_checkpoint.json"
    dataset = builtin_dataset()

    with pytest.raises(RuntimeError, match="process interrupted"):
        run_evaluation(
            settings,
            dataset=dataset,
            top_k=5,
            selected_metrics=("routing_accuracy",),
            limit=3,
            checkpoint_path=checkpoint,
        )

    assert calls == 2
    assert checkpoint.is_file()
    partial = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert partial["selected_case_count"] == 1

    def resumed_evaluate(_portal, _session, case, *_args):
        nonlocal calls
        calls += 1
        return _evaluated_result(case.case_id)

    monkeypatch.setattr(ragas_evaluation, "evaluate_case", resumed_evaluate)
    report = run_evaluation(
        settings,
        dataset=dataset,
        top_k=5,
        selected_metrics=("routing_accuracy",),
        limit=3,
        checkpoint_path=checkpoint,
        resume=True,
    )

    assert report["selected_case_count"] == 3
    assert calls == 4


def test_overall_deadline_stops_run_and_saves_progress(monkeypatch, tmp_path):
    _configure_evaluation_fakes(monkeypatch)
    calls = 0

    def deadline_evaluate(_portal, _session, case, *_args):
        nonlocal calls
        calls += 1
        runner = _args[-1]
        runner.deadline_exceeded = True
        return _evaluated_result(case.case_id)

    monkeypatch.setattr(ragas_evaluation, "evaluate_case", deadline_evaluate)
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )
    checkpoint = tmp_path / "reports" / ".ragas_checkpoint.json"
    report = run_evaluation(
        settings,
        dataset=builtin_dataset(),
        top_k=5,
        selected_metrics=("routing_accuracy",),
        limit=3,
        checkpoint_path=checkpoint,
    )

    assert calls == 1
    assert report["selected_case_count"] == 1
    assert report["deadline_exceeded"] is True
    assert report["evaluation_incomplete"] is True
    assert report["status"] == "failed"
    assert json.loads(checkpoint.read_text(encoding="utf-8"))[
        "selected_case_count"
    ] == 1


def test_legacy_checkpoint_fingerprint_is_accepted(tmp_path):
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )
    dataset = builtin_dataset()
    current = evaluation_fingerprint(
        settings,
        dataset,
        5,
        ("routing_accuracy",),
    )
    legacy = evaluation_fingerprint(
        settings,
        dataset,
        5,
        ("routing_accuracy",),
        legacy_safeguards=True,
    )
    checkpoint = tmp_path / ".ragas_checkpoint.json"
    write_checkpoint({
        "evaluation_fingerprint": legacy,
        "evaluation_results": [],
    }, checkpoint)

    loaded = load_checkpoint(checkpoint, current, (legacy,))

    assert loaded["evaluation_fingerprint"] == legacy


def test_cleanup_failure_preserves_results_and_writes_reports(monkeypatch, tmp_path):
    _configure_evaluation_fakes(monkeypatch)

    class FailingTemporaryDirectory:
        name = str(tmp_path / "temporary")

        def cleanup(self):
            raise PermissionError(32, "locked", "chroma.sqlite3")

    monkeypatch.setattr(
        ragas_evaluation,
        "TemporaryDirectory",
        lambda prefix: FailingTemporaryDirectory(),
    )
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )
    report = run_evaluation(
        settings,
        dataset=builtin_dataset(),
        top_k=5,
        selected_metrics=("routing_accuracy",),
        limit=3,
    )

    assert report["status"] == "failed"
    assert report["evaluation_incomplete"] is True
    assert report["cleanup_errors"][0]["error_type"] == "PermissionError"
    assert len(report["evaluation_results"]) == 3
    output_dir = tmp_path / "reports"
    write_reports(report, output_dir)
    assert (output_dir / "evaluation_results.json").is_file()
    assert (output_dir / "evaluation_results.csv").is_file()
    assert (output_dir / "evaluation_summary.json").is_file()


def test_original_exception_survives_resource_and_temp_cleanup_failures(
    monkeypatch, tmp_path,
):
    _configure_evaluation_fakes(
        monkeypatch,
        close_error=OSError("close failed"),
        delete_error=RuntimeError("delete failed"),
    )

    class FailingTemporaryDirectory:
        name = str(tmp_path / "temporary")

        def cleanup(self):
            raise PermissionError(32, "locked", "chroma.sqlite3")

    monkeypatch.setattr(
        ragas_evaluation,
        "TemporaryDirectory",
        lambda prefix: FailingTemporaryDirectory(),
    )
    monkeypatch.setattr(
        ragas_evaluation,
        "evaluate_case",
        lambda *_args: (_ for _ in ()).throw(ValueError("evaluation failed")),
    )
    settings = Settings(
        storage_dir=tmp_path / "production-storage",
        groq_api_key="test",
        ragas_enabled=True,
    )

    with pytest.raises(ValueError, match="evaluation failed") as caught:
        run_evaluation(
            settings,
            dataset=builtin_dataset(),
            top_k=5,
            selected_metrics=("routing_accuracy",),
            limit=1,
        )

    assert [type(error).__name__ for error in caught.value.cleanup_errors] == [
        "RuntimeError",
        "OSError",
        "PermissionError",
    ]


def test_optional_ragas_dependency_error_is_clear(monkeypatch):
    settings = Settings(
        storage_dir=Path("storage"),
        groq_api_key="test",
        ragas_enabled=True,
    )
    monkeypatch.setitem(sys.modules, "ragas", None)

    with pytest.raises(Exception, match="requirements-eval"):
        build_ragas_metrics(settings)


def _configure_ragas_metric_mocks(monkeypatch):
    ragas_llms = pytest.importorskip("ragas.llms")
    ragas_collections = pytest.importorskip("ragas.metrics.collections")
    llm_calls = []

    class FakeMetric:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    def fake_llm_factory(model, **kwargs):
        llm_calls.append({"model": model, **kwargs})
        return object()

    monkeypatch.setattr(ragas_llms, "llm_factory", fake_llm_factory)
    for metric_name in (
        "AnswerCorrectness",
        "AnswerRelevancy",
        "ContextPrecision",
        "ContextRecall",
        "Faithfulness",
    ):
        monkeypatch.setattr(ragas_collections, metric_name, FakeMetric)
    monkeypatch.setattr(
        ragas_evaluation,
        "LocalHuggingFaceEmbeddings",
        lambda: object(),
    )
    return llm_calls


def test_google_ragas_judge_uses_client_timeout_without_generic_timeout(monkeypatch):
    genai = pytest.importorskip("google.genai")
    genai_types = pytest.importorskip("google.genai.types")
    llm_calls = _configure_ragas_metric_mocks(monkeypatch)
    client_calls = []
    http_option_calls = []

    def fake_http_options(**kwargs):
        http_option_calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    def fake_client(**kwargs):
        client_calls.append(kwargs)
        return object()

    monkeypatch.setattr(genai, "Client", fake_client)
    monkeypatch.setattr(genai_types, "HttpOptions", fake_http_options)
    settings = Settings(
        storage_dir=Path("storage"),
        google_api_key="test",
        ragas_enabled=True,
        ragas_judge_provider="google",
        ragas_timeout_seconds=7,
    )

    build_ragas_metrics(settings)

    assert http_option_calls == [{"timeout": 7000}]
    assert client_calls[0]["api_key"] == "test"
    assert client_calls[0]["http_options"].timeout == 7000
    assert "timeout" not in llm_calls[0]
    assert llm_calls[0]["max_retries"] == 0


@pytest.mark.parametrize(
    ("provider", "api_key_field"),
    (
        ("groq", "groq_api_key"),
        ("nvidia", "nvidia_api_key"),
        ("openai", "openai_api_key"),
    ),
)
def test_openai_compatible_ragas_judges_preserve_generic_timeout(
    monkeypatch,
    provider,
    api_key_field,
):
    pytest.importorskip("openai")
    llm_calls = _configure_ragas_metric_mocks(monkeypatch)
    client_calls = []

    def fake_openai(**kwargs):
        client_calls.append(kwargs)
        return object()

    monkeypatch.setattr("openai.OpenAI", fake_openai)
    settings = Settings(
        storage_dir=Path("storage"),
        ragas_enabled=True,
        ragas_judge_provider=provider,
        ragas_timeout_seconds=11,
        **{api_key_field: "test"},
    )

    build_ragas_metrics(settings)

    assert client_calls[0]["timeout"] == 11
    assert llm_calls[0]["timeout"] == 11
    assert llm_calls[0]["max_retries"] == 0


def test_supported_ragas_metrics_construct_without_live_calls():
    pytest.importorskip("ragas")
    settings = Settings(
        storage_dir=Path("storage"),
        groq_api_key="test",
        ragas_enabled=True,
    )

    metrics = build_ragas_metrics(settings)

    assert set(metrics) == set(RAGAS_METRIC_NAMES)
