"""GenAI Prompt Pipeline.

A small, provider-agnostic prompt pipeline: versioned prompt templates,
retry with backoff, disk/memory caching, and a simple evaluation harness.

Providers
---------
``MockProvider`` runs fully offline and is the default, so the project works
with no API keys. ``OpenAIProvider`` and ``ClaudeProvider`` implement the
same interface and call the real APIs only when an API key is supplied
(via the ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY`` environment variables);
they are never required for the demo, tests, or evaluation.

The demo dataset is synthetic: short, made-up member-report snippets used
only to exercise the pipeline and the evaluation harness. It is not real
member data, and no result from this demo should be read as a result from
any production system.
"""

from prompt_pipeline.cache import DiskCache, MemoryCache
from prompt_pipeline.evaluator import EvaluationResult, evaluate
from prompt_pipeline.pipeline import PromptPipeline
from prompt_pipeline.prompts import PromptRegistry, PromptTemplate
from prompt_pipeline.providers import (
    ClaudeProvider,
    LLMProvider,
    MockProvider,
    OpenAIProvider,
)

__all__ = [
    "ClaudeProvider",
    "DiskCache",
    "EvaluationResult",
    "LLMProvider",
    "MemoryCache",
    "MockProvider",
    "OpenAIProvider",
    "PromptPipeline",
    "PromptRegistry",
    "PromptTemplate",
    "evaluate",
]

__version__ = "0.1.0"
