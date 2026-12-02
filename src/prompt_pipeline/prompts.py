"""Versioned prompt registry.

Prompt templates live as YAML files under ``prompts/``. Each file carries:

* ``name`` — registry key, e.g. ``classify_report``.
* ``version`` — semantic-ish version string, e.g. ``1.0.0``. Bumping the
  version when the wording changes keeps runs reproducible: a result can
  always be traced back to the exact template that produced it.
* ``description`` — what the prompt is for.
* ``template`` — the prompt text, with ``{input}`` as the placeholder for
  the text being processed.
* ``model_params`` — optional defaults (temperature, max_tokens).

Templates are rendered with ``str.format``; only ``{input}`` is
substituted, so prompt authors write plain text otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class PromptTemplate:
    """One versioned prompt template."""

    name: str
    version: str
    description: str
    template: str
    model_params: dict = field(default_factory=dict)

    def render(self, input_text: str) -> str:
        """Fill the ``{input}`` placeholder with the text to process."""
        return self.template.format(input=input_text)


class PromptRegistry:
    """Loads and serves versioned prompt templates from a directory."""

    def __init__(self, prompts_dir: str | Path) -> None:
        self.prompts_dir = Path(prompts_dir)
        self._templates: dict[str, PromptTemplate] = {}
        self.load_all()

    def load_all(self) -> None:
        """(Re)load every ``*.yaml`` / ``*.yml`` file in the prompts dir."""
        self._templates.clear()
        for path in sorted(self.prompts_dir.glob("*.y*ml")):
            with open(path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
            template = PromptTemplate(
                name=data["name"],
                version=str(data["version"]),
                description=data.get("description", ""),
                template=data["template"],
                model_params=data.get("model_params", {}),
            )
            self._templates[template.name] = template

    def get(self, name: str) -> PromptTemplate:
        """Return the template ``name`` or raise ``KeyError``."""
        try:
            return self._templates[name]
        except KeyError as exc:
            raise KeyError(
                f"Unknown prompt {name!r}. Available: {sorted(self._templates)}"
            ) from exc

    def list(self) -> list[str]:
        """Names of all loaded templates, sorted."""
        return sorted(self._templates)

    def versions(self) -> dict[str, str]:
        """Mapping of template name -> version string."""
        return {name: t.version for name, t in sorted(self._templates.items())}
