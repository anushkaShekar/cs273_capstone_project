"""Simple Similar skills (MiniLM) diagram for the slides and report.

Shows only the core idea: each skill -> MiniLM -> one vector per skill -> average ->
user vector -> cosine similarity with every job vector -> top 5 jobs.
The colour strips are the real first 12 of 384 numbers for each example skill.
(scripts/make_minilm_figure.py draws the detailed version.)

Saves docs/figures/minilm_simple.png and .pdf.

Run from the repo root (OMP_NUM_THREADS=1 avoids a thread deadlock on macOS):
    OMP_NUM_THREADS=1 python scripts/make_minilm_simple.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from make_minilm_figure import DEEP, INK, MID, PALE, TEAL, arrow, box, strip  # noqa: E402
from worked_example import EXAMPLE_SKILLS  # noqa: E402


def main():
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = encoder.encode(EXAMPLE_SKILLS, normalize_embeddings=True)

    fig, ax = plt.subplots(figsize=(12, 3.9))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 39)
    ax.axis("off")

    # Stage labels
    for x, label in [(0, "Skills"), (21, "MiniLM encoder"), (41, "Skill vectors"),
                     (66, "Combine"), (84, "Compare"), (104, "Result")]:
        ax.text(x, 37.5, label, fontsize=12, fontweight="bold", color=DEEP, va="center")

    # Skills -> MiniLM -> vectors
    ys = [30, 24, 18, 12, 6]
    for s, y, v in zip(EXAMPLE_SKILLS, ys, vectors):
        box(ax, 0, y, 17, 4, s, fill="white", size=11)
        arrow(ax, (17, y + 2), (20.8, y + 2))
        arrow(ax, (37, y + 2), (40.5, y + 2))
        strip(ax, 41, y + 0.7, v, w=15, h=2.6)
        arrow(ax, (57.5, y + 2), (65.5, 19.5))
    box(ax, 21, 5, 16, 30, "all-MiniLM-\nL6-v2\n\n6 transformer\nlayers\n\none skill\nat a time",
        fill=PALE, edge=DEEP, size=11, color=INK, lw=1.8)
    ax.text(41, 3.2, "384 numbers per skill", fontsize=10, color=MID, style="italic")

    # Average -> cosine with every job -> top 5
    box(ax, 66, 13, 14, 13, "Average\nthe vectors,\nthen\nnormalize", fill="white", size=11)
    arrow(ax, (80, 19.5), (83.5, 19.5))
    box(ax, 84, 13, 16, 13, "Cosine\nsimilarity\nwith every job", fill=PALE, edge=DEEP, size=11,
        weight="bold", color=DEEP)
    box(ax, 84, 1, 16, 8, "716 job vectors,\nbuilt the same way", fill="white", size=10)
    arrow(ax, (92, 9), (92, 12.5))
    arrow(ax, (100, 19.5), (103.5, 19.5))
    box(ax, 104, 14, 15, 11, "Top 5\njobs", fill=TEAL, edge=TEAL, color="white", size=13, weight="bold")

    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"minilm_simple.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
    print(f"Saved {out / 'minilm_simple.png'} and .pdf")


if __name__ == "__main__":
    main()
