"""Generate docs/architecture.svg with matplotlib.

Run: python scripts/make_diagram.py

Boxes are placed on a grid and every arrow is drawn between explicit
edge points, so no arrow crosses an unrelated box.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "architecture.svg"

# (label, sublabel, x, y, width, height, color) — x, y are the bottom-left corner.
BOXES = [
    ("CLI  (main.py)", "demo / --text", 0.4, 8.4, 2.7, 1.2, "#dbeafe"),
    ("FastAPI  (app.py)", "POST /process  ·  /health", 0.4, 6.4, 2.7, 1.2, "#dbeafe"),
    ("Prompt Registry", "prompts/*.yaml · versioned", 4.2, 8.4, 2.9, 1.2, "#dcfce7"),
    ("Prompt Pipeline", "render → cache → retry", 8.4, 8.4, 3.0, 1.2, "#fef3c7"),
    ("Provider", "Mock (offline) · OpenAI · Claude", 8.4, 5.4, 3.0, 1.2, "#ede9fe"),
    ("Cache", "memory + disk (.cache/)", 4.2, 5.4, 2.9, 1.2, "#fce7f3"),
    ("Evaluator", "accuracy + latency (p50/p95)", 4.2, 2.8, 2.9, 1.2, "#dcfce7"),
    ("Synthetic dataset", "20 labelled examples", 0.4, 2.8, 2.7, 1.2, "#f3f4f6"),
]

# (x1, y1, x2, y2, label, label_offset_y)
ARROWS = [
    (3.1, 9.0, 4.2, 9.0, "", 0.0),          # CLI -> Registry
    (7.1, 9.0, 8.4, 9.0, "render", 0.22),   # Registry -> Pipeline
    (3.1, 7.0, 8.4, 8.4, "calls", 0.18),    # FastAPI -> Pipeline (under Registry)
    (9.9, 8.4, 9.9, 6.6, "generate", 0.0),  # Pipeline -> Provider
    (8.8, 8.4, 7.1, 6.6, "lookup / store", 0.15),  # Pipeline -> Cache
    (9.0, 8.4, 7.1, 4.0, "score", 0.12),    # Pipeline -> Evaluator
    (3.1, 3.4, 4.2, 3.4, "examples", 0.22),  # Dataset -> Evaluator
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 9.5))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(1.8, 10.2)
    ax.axis("off")
    ax.set_title("GenAI Prompt Pipeline — Architecture", fontsize=16, pad=16)

    for label, sub, x, y, w, h, color in BOXES:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.08,rounding_size=0.15",
                facecolor=color, edgecolor="#334155", linewidth=1.2,
            )
        )
        ax.text(x + w / 2, y + h / 2 + 0.22, label, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#111827")
        ax.text(x + w / 2, y + h / 2 - 0.32, sub, ha="center", va="center",
                fontsize=9, color="#374151")

    for x1, y1, x2, y2, label, dy in ARROWS:
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="->", mutation_scale=14, linewidth=1.4,
            color="#475569", shrinkA=2, shrinkB=2,
        ))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label,
                    ha="center", va="center", fontsize=8.5, color="#475569")

    ax.text(5.9, 2.1,
            "Flow: entry point → versioned prompt → pipeline (cache, retry) → provider → result; evaluator scores runs on the synthetic dataset.",
            ha="center", va="center", fontsize=9, color="#475569", style="italic")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150, bbox_inches="tight")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
