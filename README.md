# genai-prompt-pipeline

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**GenAI prompt pipeline with provider abstraction, evaluation harness, caching and FastAPI.**

A small, provider-agnostic prompt pipeline: versioned prompt templates,
retry with backoff, memory + disk caching, and an evaluation harness —
with a CLI and a FastAPI service. It runs fully offline with a mock
provider, and the same interface plugs in OpenAI or Claude when API keys
are available.

## Background

This project is a portfolio demo of the kind of prompt-pipeline work I do
as an AI/ML Engineer — building prompt pipelines that process reports and
member data using OpenAI and Claude APIs. The demo itself uses a
deterministic offline mock provider and a **synthetic** dataset (20
made-up report snippets), so it runs with no API keys and no real data.
No result in this repo is a result from any production system, and the
demo does not claim the accuracy improvements of any real-world pipeline.

## What it does

- **Provider abstraction** — `OpenAIProvider`, `ClaudeProvider`, and
  `MockProvider` share one `generate(prompt) -> str` interface. The real
  providers are optional extras: they are only constructed when you ask
  for them, and they raise a clear error if their SDK or API key is
  missing. The mock is a deterministic, rule-based stand-in, so the
  whole project — demo, tests, API — works with zero keys.
- **Prompt versioning** — templates live as YAML in `prompts/`, each with
  a `name` and `version`. Results always record which template version
  produced them, and cache keys include the version, so editing a prompt
  never serves a stale result from older wording.
- **Retries with backoff** — transient provider errors are retried
  (default 3 attempts) with exponential backoff.
- **Caching** — in-memory cache plus a JSON disk cache (`.cache/`).
  A repeat input returns instantly with `from_cache: True`.
- **Evaluation harness** — runs the pipeline over a labelled dataset and
  reports accuracy plus mean / p50 / p95 latency, with per-example rows.

## Architecture

![Architecture diagram](docs/architecture.svg)

Flow: entry point (CLI or FastAPI) → versioned prompt from the registry →
pipeline (cache lookup, provider call with retry, cache store) → result.
The evaluator scores runs against the synthetic dataset.

## Project structure

```
genai-prompt-pipeline/
├── main.py                     # CLI: --demo, --text, --prompt, --provider
├── app.py                      # FastAPI: GET /health, POST /process, POST /evaluate
├── requirements.txt
├── LICENSE                     # MIT
├── .gitignore
├── prompts/
│   ├── classify_report_v1.yaml # classify a snippet: billing / eligibility / claims / provider
│   └── extract_fields_v1.yaml  # extract member_id + date (YYYY-MM-DD)
├── src/prompt_pipeline/
│   ├── __init__.py
│   ├── providers.py            # LLMProvider protocol, Mock/OpenAI/Claude, FlakyProvider (tests)
│   ├── prompts.py              # PromptTemplate + PromptRegistry (versioned YAML)
│   ├── cache.py                # MemoryCache, DiskCache, cache_key
│   ├── pipeline.py             # PromptPipeline: render → cache → retry
│   ├── evaluator.py            # accuracy + latency harness
│   └── data.py                 # 20 synthetic labelled examples (clearly synthetic)
├── tests/
│   ├── conftest.py
│   ├── test_providers.py       # mock behaviour, provider factory, key errors
│   ├── test_pipeline.py        # versioning, caching, retry
│   └── test_evaluator_api.py   # eval metrics + FastAPI endpoints
├── scripts/
│   └── make_diagram.py         # regenerates docs/architecture.svg (matplotlib)
└── docs/
    └── architecture.svg
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the evaluation on the 20-example synthetic dataset
python main.py --demo

# Classify one snippet (second run is served from cache)
python main.py --text "The claim was denied and the member wants to file an appeal."
python main.py --text "Member ID MB-88412 visited on 2026-03-15." --prompt extract_fields

# List available prompt templates and versions
python main.py --list-prompts

# Use a real provider instead of the mock (needs the key in the environment)
OPENAI_API_KEY=... python main.py --provider openai --text "..."
ANTHROPIC_API_KEY=... python main.py --provider claude --text "..."

# Run the API
uvicorn app:app --reload
# GET  http://127.0.0.1:8000/health
# POST http://127.0.0.1:8000/process   {"text": "...", "prompt": "classify_report"}
# POST http://127.0.0.1:8000/evaluate
```

## Sample output

```text
$ python main.py --demo
Provider: mock | Prompt: classify_report v1.0.0
Dataset: 20 synthetic examples
accuracy 100.0% (20/20) | mean latency 2.1 ms | p50 0.4 ms | p95 34.2 ms | provider=mock prompt=classify_report v1.0.0

No failures: every example classified correctly.

$ python main.py --text "The claim was denied and the member wants to file an appeal."
Output: claims
Prompt: classify_report v1.0.0 | Provider: mock | Cached: False | Attempts: 1 | Latency: 1.3 ms

$ python main.py --text "The claim was denied and the member wants to file an appeal."
Output: claims
Prompt: classify_report v1.0.0 | Provider: mock | Cached: True | Attempts: 0 | Latency: 0.2 ms

$ python main.py --text "Member ID MB-88412 visited on 2026-03-15." --prompt extract_fields
Output: member_id: MB-88412
date: 2026-03-15
Prompt: extract_fields v1.0.0 | Provider: mock | Cached: False | Attempts: 1 | Latency: 1.0 ms
```

API smoke test (live server):

```text
$ curl http://127.0.0.1:8123/health
{"status":"ok","provider":"mock","prompts":{"classify_report":"1.0.0","extract_fields":"1.0.0"}}

$ curl -X POST http://127.0.0.1:8123/process -H "Content-Type: application/json" \
    -d '{"text": "The claim was denied and the member wants to file an appeal."}'
{"output":"claims","prompt_name":"classify_report","prompt_version":"1.0.0","provider":"mock","from_cache":false,"attempts":1,"latency_seconds":0.00049}

$ curl -X POST http://127.0.0.1:8123/evaluate
{"accuracy":1.0,"n_correct":20,"n_total":20,"mean_latency_seconds":0.00005,"p50_latency_seconds":0.00003,"p95_latency_seconds":0.00022,"prompt_name":"classify_report","prompt_version":"1.0.0","provider":"mock"}
```

## Results

Measured on this machine (Python 3.12, mock provider, 20 synthetic examples,
fresh cache — run `python main.py --demo`):

| Run | Accuracy | Mean latency | p50 | p95 |
| --- | --- | --- | --- | --- |
| Demo, fresh cache | 100.0% (20/20) | 2.1 ms | 0.4 ms | 34.2 ms |
| Demo, cached rerun | 100.0% (20/20) | 0.0 ms | 0.0 ms | 0.2 ms |

Tests:

```text
$ python -m pytest -q
......................                                                    [100%]
22 passed, 1 warning in 1.19s
```

(The one warning is a deprecation notice from Starlette's test client,
unrelated to this code.)

**Read these numbers honestly.** 100% accuracy is expected here, not
impressive: the mock provider is a keyword rule engine and the synthetic
dataset was written so its keywords line up with the labels. The point of
the harness is that the *measurement* is real — swap in a real provider
(`--provider openai` / `--provider claude`) and the same code reports that
provider's accuracy and latency on the same dataset. Latency is dominated
by first-run disk-cache writes on the fresh run and varies by machine;
the cached rerun shows the cache working, not model speed.

## Tech stack

- Python 3.12, typed where sensible, docstrings throughout
- FastAPI + Uvicorn + Pydantic (API)
- PyYAML (prompt templates)
- pytest (tests)
- matplotlib (architecture diagram)
- Optional: `openai`, `anthropic` SDKs — only needed for the real providers

## Limitations

- The mock provider is a keyword rule engine, not a language model; its
  100% on the synthetic set says nothing about real-model quality.
- The synthetic dataset is tiny (20 examples, 4 labels) and keyword-aligned;
  it exercises the harness, it does not benchmark a model.
- Cache keys cover prompt name + version + input, but not provider code
  changes: if you edit the mock's rules, delete `.cache/` (or use
  `--no-cache`) so old results are not served. A stale cache from an
  earlier code version once masked a real bug during development.
- No auth on the API — it is a local demo service, not production-ready.
- Retries cover transient errors only; a provider that fails permanently
  still raises after `max_retries` attempts.
