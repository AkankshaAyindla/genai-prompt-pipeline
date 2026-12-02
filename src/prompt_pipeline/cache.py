"""Caching: in-memory and on-disk, keyed by (prompt version, input).

Both caches share the same key scheme so a result cached in memory and a
result cached on disk are interchangeable. Keys are SHA-256 hashes of
``"<prompt_name>:<version>:<input_text>"`` — the prompt version is part of
the key, so editing a template (and bumping its version) never serves a
stale result from an older wording.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def cache_key(prompt_name: str, version: str, input_text: str) -> str:
    """Stable cache key for one (template version, input) pair."""
    raw = f"{prompt_name}:{version}:{input_text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class MemoryCache:
    """Simple in-process dict cache."""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self._store.get(key)

    def set(self, key: str, value: str) -> None:
        self._store[key] = value

    def __len__(self) -> int:
        return len(self._store)


class DiskCache:
    """JSON-file cache: one file per key, under ``cache_dir``.

    Values are stored as ``{"value": ...}`` so the format can grow later
    (e.g. timestamps) without breaking old entries.
    """

    def __init__(self, cache_dir: str | Path = ".cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> str | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)["value"]
        except (json.JSONDecodeError, KeyError, OSError):
            return None

    def set(self, key: str, value: str) -> None:
        with open(self._path(key), "w", encoding="utf-8") as fh:
            json.dump({"value": value}, fh)

    def __len__(self) -> int:
        return len(list(self.cache_dir.glob("*.json")))
