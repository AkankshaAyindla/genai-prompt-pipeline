"""Tests for prompt versioning, memory/disk caching, and retries."""

from pathlib import Path

from prompt_pipeline import PromptPipeline
from prompt_pipeline.cache import DiskCache, MemoryCache, cache_key
from prompt_pipeline.prompts import PromptRegistry
from prompt_pipeline.providers import FlakyProvider, MockProvider

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"


def _pipeline(tmp_path, provider=None, **kwargs):
    return PromptPipeline(
        provider=provider or MockProvider(),
        disk_cache=DiskCache(tmp_path / "cache"),
        **kwargs,
    )


def test_registry_loads_versions(tmp_path):
    registry = PromptRegistry(PROMPTS_DIR)
    assert set(registry.list()) == {"classify_report", "extract_fields"}
    assert registry.versions() == {
        "classify_report": "1.0.0",
        "extract_fields": "1.0.0",
    }
    template = registry.get("classify_report")
    assert "{input}" in template.template
    assert "member" in template.render("member text").lower()


def test_registry_unknown_prompt_raises():
    registry = PromptRegistry(PROMPTS_DIR)
    try:
        registry.get("does_not_exist")
    except KeyError as exc:
        assert "does_not_exist" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected KeyError")


def test_cache_key_changes_with_version():
    assert cache_key("p", "1.0.0", "x") != cache_key("p", "2.0.0", "x")
    assert cache_key("p", "1.0.0", "x") == cache_key("p", "1.0.0", "x")


def test_memory_cache_roundtrip():
    cache = MemoryCache()
    assert cache.get("k") is None
    cache.set("k", "v")
    assert cache.get("k") == "v"
    assert len(cache) == 1


def test_disk_cache_roundtrip(tmp_path):
    cache = DiskCache(tmp_path / "disk")
    assert cache.get("k") is None
    cache.set("k", "v")
    assert cache.get("k") == "v"
    # A fresh DiskCache over the same dir sees the same entry.
    assert DiskCache(tmp_path / "disk").get("k") == "v"


def test_extract_prompt_uses_snippet_not_instructions(tmp_path):
    # The template itself contains the words "member id" and "date", so the
    # mock must read the snippet, not the instruction text.
    pipeline = _pipeline(tmp_path)
    result = pipeline.run(
        "Member ID MB-88412 visited on 2026-03-15.", prompt_name="extract_fields"
    )
    assert "member_id: MB-88412" in result.output
    assert "date: 2026-03-15" in result.output


def test_second_run_is_served_from_cache(tmp_path):
    pipeline = _pipeline(tmp_path)
    text = "The invoice payment was charged twice."
    first = pipeline.run(text)
    second = pipeline.run(text)
    assert first.output == "billing"
    assert second.from_cache is True
    assert second.attempts == 0
    # Disk cache survives a new pipeline instance.
    again = _pipeline(tmp_path).run(text)
    assert again.from_cache is True


def test_retry_succeeds_after_transient_failures(tmp_path):
    pipeline = _pipeline(tmp_path, provider=FlakyProvider(fail_times=2),
                         backoff_seconds=0.01)
    result = pipeline.run("The claim was denied, please appeal.")
    assert result.output == "claims"
    assert result.attempts == 3


def test_retry_gives_up_after_max_retries(tmp_path):
    pipeline = _pipeline(tmp_path, provider=FlakyProvider(fail_times=99),
                         max_retries=2, backoff_seconds=0.01)
    try:
        pipeline.run("The claim was denied.")
    except RuntimeError as exc:
        assert "2 attempts" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected RuntimeError")
