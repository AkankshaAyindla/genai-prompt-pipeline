"""LLM provider abstraction.

All providers share one interface: :meth:`LLMProvider.generate` takes a
prompt string and returns the model's raw text reply.

* ``MockProvider`` — deterministic, offline, keyword-based. Used by the
  demo, the tests, and the evaluation harness. No network, no keys.
* ``OpenAIProvider`` — calls the OpenAI chat-completions API. Requires
  the ``openai`` package and an ``OPENAI_API_KEY`` (or an explicit key).
* ``ClaudeProvider`` — calls the Anthropic messages API. Requires the
  ``anthropic`` package and an ``ANTHROPIC_API_KEY`` (or an explicit key).

The two real providers are optional extras: they are imported lazily and
raise a clear error only if actually constructed without their SDK/key.
Nothing else in the package depends on them.
"""

from __future__ import annotations

import os
import time
from typing import Protocol


class LLMProvider(Protocol):
    """Minimal interface every provider must satisfy."""

    name: str

    def generate(self, prompt: str, **kwargs: object) -> str:
        """Return the model's raw text reply for ``prompt``."""
        ...


class MockProvider:
    """Deterministic offline provider for demos, tests, and evaluation.

    It is *not* a language model. It applies simple keyword rules to the
    input text so the pipeline can be exercised end-to-end without API
    keys. Two behaviours:

    * Classification prompts (contain the word "classify"): returns one of
      ``billing``, ``eligibility``, ``claims``, ``provider``, or
      ``unknown`` based on keyword matches in the input text.
    * Extraction prompts (contain the word "extract"): returns a small
      ``key: value`` block with any member id / date found in the text.
    """

    name = "mock"

    # label -> keywords that signal it, in priority order
    _RULES: dict[str, tuple[str, ...]] = {
        "billing": ("invoice", "payment", "premium", "bill", "charged", "balance due"),
        "eligibility": ("eligible", "eligibility", "enrollment", "coverage start", "qualify"),
        "claims": ("claim", "denied", "reimbursement", "appeal", "submitted a claim"),
        "provider": ("doctor", "hospital", "clinic", "appointment", "physician"),
    }

    def generate(self, prompt: str, **kwargs: object) -> str:
        lowered = prompt.lower()
        if "classify" in lowered:
            return self._classify(prompt)
        if "extract" in lowered:
            return self._extract(prompt)
        return "mock response"

    def _classify(self, prompt: str) -> str:
        # Classify the input snippet, not the instruction text: the prompt
        # template itself lists every category name, so matching against
        # the whole prompt would always hit the first category.
        marker = "snippet:"
        idx = prompt.lower().rfind(marker)
        text = prompt[idx + len(marker):].lower() if idx != -1 else prompt.lower()
        for label, keywords in self._RULES.items():
            if any(kw in text for kw in keywords):
                return label
        return "unknown"

    def _extract(self, prompt: str) -> str:
        import re

        # Search only the snippet, not the instruction text: the template
        # itself contains the words "member id" and "date".
        marker = "snippet:"
        idx = prompt.lower().rfind(marker)
        text = prompt[idx + len(marker):] if idx != -1 else prompt
        member = re.search(r"member[ _-]?id[:\s]*([A-Za-z0-9-]+)", text, re.I)
        date = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
        lines = []
        lines.append(f"member_id: {member.group(1) if member else 'not found'}")
        lines.append(f"date: {date.group(1) if date else 'not found'}")
        return "\n".join(lines)


class OpenAIProvider:
    """OpenAI chat-completions provider (optional; needs key + SDK)."""

    name = "openai"

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAIProvider needs an API key: pass api_key or set OPENAI_API_KEY."
            )
        self.model = model
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "OpenAIProvider needs the 'openai' package: pip install openai"
            ) from exc
        self._client = OpenAI(api_key=self.api_key)

    def generate(self, prompt: str, **kwargs: object) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=float(kwargs.get("temperature", 0.0)),
            max_tokens=int(kwargs.get("max_tokens", 512)),
        )
        return response.choices[0].message.content or ""


class ClaudeProvider:
    """Anthropic Claude provider (optional; needs key + SDK)."""

    name = "claude"

    def __init__(self, api_key: str | None = None, model: str = "claude-3-5-sonnet-latest") -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError(
                "ClaudeProvider needs an API key: pass api_key or set ANTHROPIC_API_KEY."
            )
        self.model = model
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "ClaudeProvider needs the 'anthropic' package: pip install anthropic"
            ) from exc
        self._client = anthropic.Anthropic(api_key=self.api_key)

    def generate(self, prompt: str, **kwargs: object) -> str:
        response = self._client.messages.create(
            model=self.model,
            max_tokens=int(kwargs.get("max_tokens", 512)),
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if hasattr(block, "text"))


class FlakyProvider(MockProvider):
    """Test helper: a MockProvider that fails ``fail_times`` times first.

    Used by the retry tests. Not part of the public pipeline surface.
    """

    name = "flaky-mock"

    def __init__(self, fail_times: int = 1) -> None:
        self.fail_times = fail_times
        self.calls = 0

    def generate(self, prompt: str, **kwargs: object) -> str:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("simulated transient provider error")
        return super().generate(prompt, **kwargs)


def get_provider(name: str, **kwargs: object) -> LLMProvider:
    """Build a provider by name: ``mock`` (default), ``openai``, ``claude``."""
    name = name.lower()
    if name == "mock":
        return MockProvider()
    if name == "openai":
        return OpenAIProvider(**kwargs)  # type: ignore[arg-type]
    if name == "claude":
        return ClaudeProvider(**kwargs)  # type: ignore[arg-type]
    raise ValueError(f"Unknown provider: {name!r}. Choose mock, openai, or claude.")
