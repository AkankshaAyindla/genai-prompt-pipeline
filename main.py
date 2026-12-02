"""CLI for the GenAI prompt pipeline.

Usage:
    python main.py --demo                    # run the evaluation on the synthetic dataset
    python main.py --text "..."              # classify one snippet
    python main.py --text "..." --prompt extract_fields
    python main.py --provider openai --text "..."   # needs OPENAI_API_KEY
    python main.py --list-prompts
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from prompt_pipeline import (  # noqa: E402
    DiskCache,
    PromptPipeline,
    evaluate,
)
from prompt_pipeline.data import SYNTHETIC_EXAMPLES  # noqa: E402
from prompt_pipeline.providers import get_provider  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GenAI prompt pipeline CLI")
    parser.add_argument("--demo", action="store_true",
                        help="run the evaluation on the 20-example synthetic dataset")
    parser.add_argument("--text", type=str, default=None,
                        help="a single snippet to process")
    parser.add_argument("--prompt", type=str, default="classify_report",
                        help="prompt template name (default: classify_report)")
    parser.add_argument("--provider", type=str, default="mock",
                        choices=["mock", "openai", "claude"],
                        help="LLM provider (default: mock, no API key needed)")
    parser.add_argument("--no-cache", action="store_true",
                        help="skip the disk cache (memory cache still used)")
    parser.add_argument("--list-prompts", action="store_true",
                        help="list available prompt templates and versions")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    provider = get_provider(args.provider)
    # --no-cache routes disk caching to a throwaway temp dir.
    disk_cache = DiskCache(tempfile.mkdtemp()) if args.no_cache else None
    pipeline = PromptPipeline(provider=provider, disk_cache=disk_cache)

    if args.list_prompts:
        for name, version in pipeline.registry.versions().items():
            print(f"{name}  v{version}")
        return 0

    if args.demo:
        result = evaluate(pipeline, SYNTHETIC_EXAMPLES, prompt_name=args.prompt)
        print(f"Provider: {result.provider} | Prompt: {result.prompt_name} v{result.prompt_version}")
        print(f"Dataset: {result.n_total} synthetic examples")
        print(result.summary())
        failures = [r for r in result.rows if not r.correct]
        if failures:
            print(f"\nFailures ({len(failures)}):")
            for row in failures:
                print(f"  - expected={row.expected!r} predicted={row.predicted!r} :: {row.text[:80]}")
        else:
            print("\nNo failures: every example classified correctly.")
        return 0

    if args.text:
        result = pipeline.run(args.text, prompt_name=args.prompt)
        print(f"Output: {result.output}")
        print(f"Prompt: {result.prompt_name} v{result.prompt_version} | "
              f"Provider: {result.provider} | Cached: {result.from_cache} | "
              f"Attempts: {result.attempts} | Latency: {result.latency_seconds * 1000:.1f} ms")
        return 0

    build_parser().print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
