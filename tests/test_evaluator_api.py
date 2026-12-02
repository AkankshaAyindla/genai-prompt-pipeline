"""Tests for the evaluation harness and the API."""

from fastapi.testclient import TestClient

from app import app
from prompt_pipeline import PromptPipeline, evaluate
from prompt_pipeline.data import SYNTHETIC_EXAMPLES
from prompt_pipeline.evaluator import EvalExample
from prompt_pipeline.providers import MockProvider


def _fresh_pipeline(tmp_path):
    from prompt_pipeline.cache import DiskCache

    return PromptPipeline(
        provider=MockProvider(), disk_cache=DiskCache(tmp_path / "cache")
    )


def test_dataset_is_20_synthetic_examples():
    assert len(SYNTHETIC_EXAMPLES) == 20
    assert {ex.expected for ex in SYNTHETIC_EXAMPLES} == {
        "billing",
        "eligibility",
        "claims",
        "provider",
    }


def test_evaluate_reports_accuracy_and_latency(tmp_path):
    result = evaluate(_fresh_pipeline(tmp_path), SYNTHETIC_EXAMPLES)
    assert result.n_total == 20
    assert 0.0 <= result.accuracy <= 1.0
    assert result.n_correct == int(result.accuracy * result.n_total)
    assert result.mean_latency_seconds >= 0
    assert result.p50_latency_seconds >= 0
    assert result.p95_latency_seconds >= result.p50_latency_seconds
    assert len(result.rows) == 20
    assert "accuracy" in result.summary()


def test_evaluate_counts_a_wrong_answer(tmp_path):
    examples = [
        EvalExample(text="The invoice payment was charged twice.", expected="claims"),
        EvalExample(text="Book an appointment with the doctor.", expected="provider"),
    ]
    result = evaluate(_fresh_pipeline(tmp_path), examples)
    assert result.n_correct == 1
    assert result.accuracy == 0.5
    assert result.rows[0].correct is False
    assert result.rows[1].correct is True


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["provider"] == "mock"
    assert body["prompts"]["classify_report"] == "1.0.0"


def test_process_endpoint():
    client = TestClient(app)
    response = client.post(
        "/process",
        json={"text": "The invoice payment was charged twice."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["output"] == "billing"
    assert body["prompt_name"] == "classify_report"
    assert body["prompt_version"] == "1.0.0"


def test_process_endpoint_unknown_prompt_404():
    client = TestClient(app)
    response = client.post("/process", json={"text": "hi", "prompt": "nope"})
    assert response.status_code == 404


def test_evaluate_endpoint():
    client = TestClient(app)
    response = client.post("/evaluate")
    assert response.status_code == 200
    body = response.json()
    assert body["n_total"] == 20
    assert 0.0 <= body["accuracy"] <= 1.0
