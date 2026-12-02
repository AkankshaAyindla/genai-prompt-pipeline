"""Evaluation harness: accuracy and latency on a labelled dataset.

Given a list of :class:`EvalExample` items (each with input text and an
expected label), the harness runs the pipeline over every example and
reports:

* ``accuracy`` — fraction of outputs matching the expected label
  (comparison is case-insensitive and whitespace-tolerant).
* ``latency`` — mean, median (p50) and p95 of per-example run time.
* ``n_correct`` / ``n_total`` and the per-example rows, so failures can
  be inspected one by one.

The harness is provider-agnostic: point it at the mock provider for a
free offline run, or at a real provider to measure that provider.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from prompt_pipeline.pipeline import PromptPipeline


@dataclass
class EvalExample:
    """One labelled example. ``text`` is synthetic by design (see data.py)."""

    text: str
    expected: str


@dataclass
class EvalRow:
    text: str
    expected: str
    predicted: str
    correct: bool
    latency_seconds: float
    from_cache: bool


@dataclass
class EvaluationResult:
    """Summary of one evaluation run."""

    accuracy: float
    n_correct: int
    n_total: int
    mean_latency_seconds: float
    p50_latency_seconds: float
    p95_latency_seconds: float
    prompt_name: str
    prompt_version: str
    provider: str
    rows: list[EvalRow] = field(default_factory=list)

    def summary(self) -> str:
        """One-paragraph human-readable summary."""
        return (
            f"accuracy {self.accuracy:.1%} ({self.n_correct}/{self.n_total}) | "
            f"mean latency {self.mean_latency_seconds * 1000:.1f} ms | "
            f"p50 {self.p50_latency_seconds * 1000:.1f} ms | "
            f"p95 {self.p95_latency_seconds * 1000:.1f} ms | "
            f"provider={self.provider} prompt={self.prompt_name} v{self.prompt_version}"
        )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(pct / 100 * len(ordered))))
    return ordered[index]


def evaluate(
    pipeline: PromptPipeline,
    examples: list[EvalExample],
    prompt_name: str = "classify_report",
) -> EvaluationResult:
    """Run the pipeline over ``examples`` and score it."""
    rows: list[EvalRow] = []
    latencies: list[float] = []
    n_correct = 0

    for example in examples:
        start = time.monotonic()
        result = pipeline.run(example.text, prompt_name=prompt_name)
        latency = time.monotonic() - start
        latencies.append(latency)
        predicted = result.output.strip().lower()
        correct = predicted == example.expected.strip().lower()
        n_correct += int(correct)
        rows.append(
            EvalRow(
                text=example.text,
                expected=example.expected,
                predicted=predicted,
                correct=correct,
                latency_seconds=latency,
                from_cache=result.from_cache,
            )
        )

    n_total = len(examples)
    template = pipeline.registry.get(prompt_name)
    return EvaluationResult(
        accuracy=(n_correct / n_total) if n_total else 0.0,
        n_correct=n_correct,
        n_total=n_total,
        mean_latency_seconds=statistics.fmean(latencies) if latencies else 0.0,
        p50_latency_seconds=_percentile(latencies, 50),
        p95_latency_seconds=_percentile(latencies, 95),
        prompt_name=prompt_name,
        prompt_version=template.version,
        provider=pipeline.provider.name,
        rows=rows,
    )
