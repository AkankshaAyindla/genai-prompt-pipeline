"""Tests for the provider abstraction."""

import pytest

from prompt_pipeline.providers import (
    ClaudeProvider,
    FlakyProvider,
    MockProvider,
    OpenAIProvider,
    get_provider,
)


def test_mock_classifies_each_label():
    provider = MockProvider()
    cases = {
        "Classify this: the invoice payment was charged twice": "billing",
        "Classify this: is the member eligible for coverage": "eligibility",
        "Classify this: the claim was denied, file an appeal": "claims",
        "Classify this: book an appointment with the doctor": "provider",
        "Classify this: something with no keywords at all": "unknown",
    }
    for prompt, expected in cases.items():
        assert provider.generate(prompt) == expected


def test_mock_extracts_member_id_and_date():
    provider = MockProvider()
    out = provider.generate(
        "Extract the fields. Member ID: MB-12345, visit on 2026-03-15."
    )
    assert "member_id: MB-12345" in out
    assert "date: 2026-03-15" in out


def test_mock_is_deterministic():
    provider = MockProvider()
    prompt = "Classify this: the claim was denied"
    assert provider.generate(prompt) == provider.generate(prompt)


def test_get_provider_factory():
    assert isinstance(get_provider("mock"), MockProvider)
    with pytest.raises(ValueError, match="Unknown provider"):
        get_provider("not-a-provider")


def test_real_providers_need_keys(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        OpenAIProvider()
    with pytest.raises(ValueError, match="API key"):
        ClaudeProvider()


def test_flaky_provider_fails_then_recovers():
    provider = FlakyProvider(fail_times=2)
    with pytest.raises(RuntimeError):
        provider.generate("Classify this: the claim was denied")
    with pytest.raises(RuntimeError):
        provider.generate("Classify this: the claim was denied")
    assert provider.generate("Classify this: the claim was denied") == "claims"
