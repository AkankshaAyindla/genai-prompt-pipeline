"""The pipeline: render a versioned prompt, call a provider, cache, retry.

Flow for one input::

    input text
      -> PromptRegistry renders the versioned template
      -> cache lookup (memory, then disk) — hit returns immediately
      -> provider.generate() with retries + exponential backoff
      -> result stored in both caches, returned with metadata

``PromptPipeline.run`` returns a :class:`PipelineResult` that always says
which prompt name/version produced it, whether it came from cache, how
many attempts it took, and how long it took.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from prompt_pipeline.cache import DiskCache, MemoryCache, cache_key
from prompt_pipeline.prompts import PromptRegistry
from prompt_pipeline.providers import LLMProvider, MockProvider


@dataclass
class PipelineResult:
    """One pipeline run, with provenance metadata."""

    output: str
    prompt_name: str
    prompt_version: str
    provider: str
    from_cache: bool
    attempts: int
    latency_seconds: float


class PromptPipeline:
    """Renders prompts, calls the provider, caches results, retries."""

    def __init__(
        self,
        provider: LLMProvider | None = None,
        registry: PromptRegistry | None = None,
        prompts_dir: str | Path | None = None,
        memory_cache: MemoryCache | None = None,
        disk_cache: DiskCache | None = None,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
    ) -> None:
        self.provider: LLMProvider = provider or MockProvider()
        if registry is not None:
            self.registry = registry
        else:
            base = Path(prompts_dir) if prompts_dir else Path(__file__).resolve().parents[2] / "prompts"
            self.registry = PromptRegistry(base)
        self.memory_cache = memory_cache if memory_cache is not None else MemoryCache()
        self.disk_cache = disk_cache if disk_cache is not None else DiskCache()
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def run(self, input_text: str, prompt_name: str = "classify_report") -> PipelineResult:
        """Process ``input_text`` with the named prompt template."""
        start = time.monotonic()
        template = self.registry.get(prompt_name)
        key = cache_key(prompt_name, template.version, input_text)

        cached = self.memory_cache.get(key) or self.disk_cache.get(key)
        if cached is not None:
            self.memory_cache.set(key, cached)
            return PipelineResult(
                output=cached,
                prompt_name=prompt_name,
                prompt_version=template.version,
                provider=self.provider.name,
                from_cache=True,
                attempts=0,
                latency_seconds=time.monotonic() - start,
            )

        prompt = template.render(input_text)
        output, attempts = self._generate_with_retry(prompt, **template.model_params)

        self.memory_cache.set(key, output)
        self.disk_cache.set(key, output)
        return PipelineResult(
            output=output,
            prompt_name=prompt_name,
            prompt_version=template.version,
            provider=self.provider.name,
            from_cache=False,
            attempts=attempts,
            latency_seconds=time.monotonic() - start,
        )

    def _generate_with_retry(self, prompt: str, **kwargs: object) -> tuple[str, int]:
        """Call the provider, retrying transient errors with backoff."""
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self.provider.generate(prompt, **kwargs), attempt
            except Exception as exc:  # transient provider errors
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.backoff_seconds * (2 ** (attempt - 1)))
        raise RuntimeError(
            f"Provider failed after {self.max_retries} attempts"
        ) from last_error
