"""FastAPI service for the GenAI prompt pipeline.

Run:
    uvicorn app:app --reload

Endpoints:
    GET  /health   — liveness check, lists loaded prompts.
    POST /process  — process one snippet with a versioned prompt.
    POST /evaluate — run the synthetic-dataset evaluation (mock provider).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from prompt_pipeline import PromptPipeline, evaluate  # noqa: E402
from prompt_pipeline.data import SYNTHETIC_EXAMPLES  # noqa: E402

app = FastAPI(
    title="GenAI Prompt Pipeline",
    description="Versioned prompt templates, provider abstraction, caching, "
                "and an evaluation harness. Default provider is an offline "
                "mock — no API keys required.",
    version="0.1.0",
)

_pipeline = PromptPipeline()


class ProcessRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Snippet to process")
    prompt: str = Field("classify_report", description="Prompt template name")


class ProcessResponse(BaseModel):
    output: str
    prompt_name: str
    prompt_version: str
    provider: str
    from_cache: bool
    attempts: int
    latency_seconds: float


class EvaluateResponse(BaseModel):
    accuracy: float
    n_correct: int
    n_total: int
    mean_latency_seconds: float
    p50_latency_seconds: float
    p95_latency_seconds: float
    prompt_name: str
    prompt_version: str
    provider: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "provider": _pipeline.provider.name,
        "prompts": _pipeline.registry.versions(),
    }


@app.post("/process", response_model=ProcessResponse)
def process(request: ProcessRequest) -> ProcessResponse:
    try:
        result = _pipeline.run(request.text, prompt_name=request.prompt)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return ProcessResponse(
        output=result.output,
        prompt_name=result.prompt_name,
        prompt_version=result.prompt_version,
        provider=result.provider,
        from_cache=result.from_cache,
        attempts=result.attempts,
        latency_seconds=result.latency_seconds,
    )


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate_endpoint(prompt: str = "classify_report") -> EvaluateResponse:
    result = evaluate(_pipeline, SYNTHETIC_EXAMPLES, prompt_name=prompt)
    return EvaluateResponse(
        accuracy=result.accuracy,
        n_correct=result.n_correct,
        n_total=result.n_total,
        mean_latency_seconds=result.mean_latency_seconds,
        p50_latency_seconds=result.p50_latency_seconds,
        p95_latency_seconds=result.p95_latency_seconds,
        prompt_name=result.prompt_name,
        prompt_version=result.prompt_version,
        provider=result.provider,
    )
