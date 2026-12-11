"""Draw the Similar skills (MiniLM) architecture figure, using the worked example's skills.

The colour strips are the real first 12 of 384 numbers from the model.
Saves docs/figures/minilm_architecture.png and .pdf (for the LaTeX report), and
minilm_architecture_slide.png (no title, for the slide deck).

Run from the repo root (OMP_NUM_THREADS=1 avoids a thread deadlock on macOS):
    OMP_NUM_THREADS=1 python scripts/make_minilm_figure.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_modes import Scorer  # noqa: E402
from models import build_models  # noqa: E402
from worked_example import EXAMPLE_JOB, EXAMPLE_SKILLS  # noqa: E402

# Colours from the slide deck's theme
INK, DEEP, PALE, TEAL, ORANGE, MID = "#17272E", "#0F4C5C", "#E8F1F3", "#17667A", "#E08E2B", "#4C6670"
STRIP = LinearSegmentedColormap.from_list("strip", [ORANGE, "#FFFFFF", TEAL])
CELLS = 12
plt.rcParams["font.family"] = "Arial"


def box(ax, x, y, w, h, text="", fill=PALE, edge=TEAL, color=INK, size=11, weight="normal", dashed=False, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=fill, ec=edge, lw=lw, ls="--" if dashed else "-"))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size,
                fontweight=weight, linespacing=1.35)


def arrow(ax, start, end, color=MID, rad=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def strip(ax, x, y, values, w=19, h=2.6):
    cell = w / (CELLS + 1.5)
    for i, v in enumerate(values[:CELLS]):
        ax.add_patch(Rectangle((x + i * cell, y), cell, h, fc=STRIP(0.5 + v / 0.24), ec="white", lw=0.6))
    ax.text(x + CELLS * cell + 0.4, y + h / 2, "…", va="center", fontsize=11, color=MID)


def main():
    profiles = pd.read_csv(ROOT / "backend" / "data" / "occupation_skill_profiles.csv").reset_index(drop=True)
    fitted = build_models(profiles, SentenceTransformer("all-MiniLM-L6-v2"))
    scorer = Scorer(profiles, fitted)
    vectors = fitted["three"]["skill_vectors"]
    job = profiles["occupation_title"].tolist().index(EXAMPLE_JOB)
    n_job_skills = len(profiles.loc[job, "skill_profile"].split(" | "))
    scores = scorer.all_scores(EXAMPLE_SKILLS)
    rank = lambda key: int((scores[key] > scores[key][job]).sum()) + 1  # noqa: E731
    idf = dict(zip(fitted["feature_names"], fitted["one"]["vectorizer"].idf_))
    weights = np.array([idf[s] for s in EXAMPLE_SKILLS])
    weights = weights / weights.sum()
    mean = np.mean([vectors[s] for s in EXAMPLE_SKILLS], axis=0)
    user = mean / np.linalg.norm(mean)

    fig, ax = plt.subplots(figsize=(17.6, 9))
    ax.set_xlim(0, 176)
    ax.set_ylim(0, 90)
    ax.axis("off")

    titles = [
        ax.text(2, 86, "Similar skills mode: how MiniLM turns a skill list into one vector", fontsize=19,
                fontweight="bold", color=INK, va="center"),
        ax.text(2, 81.5, f"Example user from the worked example, compared with the {EXAMPLE_JOB} job",
                fontsize=12, color=MID, va="center"),
    ]

    # Stage labels
    for x, label in [(2, "1  Skills as text"), (28, "2  Encode each skill"), (64, "3  One vector per skill"),
                     (95, "4  Combine"), (122, "5  User vector"), (143, "6  Rank jobs")]:
        ax.text(x, 75.5, label, fontsize=12, fontweight="bold", color=DEEP, va="center")

    # 1. Skill pills
    ys = [66, 60, 54, 48, 42]
    for s, y in zip(EXAMPLE_SKILLS, ys):
        box(ax, 2, y, 20, 4.4, s, fill="white", size=11)

    # 2. MiniLM encoder
    box(ax, 28, 37.5, 31, 34, fill=PALE, edge=DEEP, lw=1.8)
    ax.text(43.5, 68.6, "all-MiniLM-L6-v2", ha="center", fontsize=13, fontweight="bold", color=DEEP)
    ax.text(43.5, 65.6, "run once per skill, at app start-up", ha="center", fontsize=9.5, color=MID, style="italic")
    steps = ["Tokenize into word pieces\n\"tableau\" → [table] [##au]",
             "6 transformer layers\n(self-attention, 384 wide)",
             "Mean pooling\naverage the token vectors",
             "Normalize to length 1"]
    for i, step in enumerate(steps):
        y = 57.5 - i * 6.6
        box(ax, 30.5, y, 26, 5.4, step, fill="white", edge=TEAL, size=9.5, lw=1.1)
        if i:
            arrow(ax, (43.5, y + 6.6), (43.5, y + 5.4), lw=1.1)
    for y in ys:
        arrow(ax, (22, y + 2.2), (27.8, y + 2.2))

    # 3. Skill vectors
    for s, y in zip(EXAMPLE_SKILLS, ys):
        ax.text(64, y + 3.9, s, fontsize=9.5, color=INK)
        strip(ax, 64, y + 0.4, vectors[s])
    arrow(ax, (59, 54.5), (63.3, 54.5))
    ax.text(64, 38.3, "384 numbers each (first 12 shown)", fontsize=9.5, color=MID, style="italic")

    # 4. Combine
    box(ax, 93, 55, 25, 12, "Average the 5 vectors\neach skill counts 20%", fill="white", edge=TEAL, size=11)
    box(ax, 93, 37, 25, 15, "", fill="#FDF3E7", edge=ORANGE, dashed=True)
    ax.text(105.5, 49.6, "Proposed fix: IDF-weighted", ha="center", fontsize=9.8, fontweight="bold", color="#B4531F")
    for i, (s, w) in enumerate(zip(EXAMPLE_SKILLS, weights)):
        ax.text(96, 46.4 - i * 2, s, fontsize=8.8, color=INK, va="center")
        ax.add_patch(Rectangle((108.5, 45.7 - i * 2), w * 12, 1.4, fc=ORANGE, ec="none"))
        ax.text(109 + w * 12, 46.4 - i * 2, f"{w:.0%}", fontsize=8.5, color=INK, va="center")
    arrow(ax, (86, 54.5), (92.5, 61))
    arrow(ax, (86, 54.5), (92.5, 45), color=ORANGE)

    # 5. User vector
    box(ax, 121, 55, 18, 12, "", fill="white", edge=TEAL)
    ax.text(130, 64, "Normalize", ha="center", fontsize=11, color=INK)
    strip(ax, 122, 58.5, user, w=15.5, h=2.4)
    ax.text(130, 56.4, "384 numbers", ha="center", fontsize=9, color=MID, style="italic")
    arrow(ax, (118, 61), (120.5, 61))
    arrow(ax, (118, 45), (130, 54.5), color=ORANGE, rad=0.25)

    # 6. Cosine + top 5
    box(ax, 143, 55, 15, 12, "Cosine\nsimilarity\nwith every job", fill=PALE, edge=DEEP, size=11, weight="bold",
        color=DEEP)
    box(ax, 161, 56.5, 13, 9, "Top 5 jobs", fill=TEAL, edge=TEAL, color="white", size=12, weight="bold")
    arrow(ax, (139, 61), (142.5, 61))
    arrow(ax, (158, 61), (160.5, 61))

    # Job lane
    ax.plot([2, 174], [31.5, 31.5], color="#BFD6DC", lw=1)
    ax.text(2, 28, "Every job is built the same way, once, at start-up", fontsize=12, fontweight="bold",
            color=DEEP, va="center")
    lane = [(2, 26, f"716 job skill profiles\ne.g. {EXAMPLE_JOB}:\n{n_job_skills} skills"),
            (33, 24, "Same MiniLM encoder\non each skill"),
            (62, 26, "Average the job's\nskill vectors,\nthen normalize"),
            (93, 25, "716 job vectors\n(716 × 384 matrix)")]
    for x, w, text in lane:
        box(ax, x, 12, w, 11, text, fill="white", edge=TEAL, size=10.5)
    for (x1, w1, _), (x2, _, _) in zip(lane, lane[1:]):
        arrow(ax, (x1 + w1, 17.5), (x2 - 0.5, 17.5))
    ax.plot([118, 150.5], [14.5, 14.5], color=MID, lw=1.4)
    arrow(ax, (150.5, 14.5), (150.5, 54.5))

    # Example result
    lines = [(f"{EXAMPLE_JOB}, this user", INK, "bold"),
             (f"Plain average: cosine {scores['three'][job]:.3f}", INK, "normal"),
             (f"    → rank #{rank('three')} of 716", INK, "normal"),
             (f"IDF-weighted: cosine {scores['three_idf'][job]:.3f}", "#B4531F", "bold"),
             (f"    → rank #{rank('three_idf')} of 716", "#B4531F", "bold")]
    for i, (text, color, weight) in enumerate(lines):
        ax.text(121, 28 - i * 2.6, text, fontsize=10.5, color=color, fontweight=weight, va="center")
    ax.text(2, 5, "Averaging many skills pulls every job vector towards a generic \"software\" direction: with plain "
            f"averaging, all 716 jobs score between {scores['three'].min():.2f} and {scores['three'].max():.2f} for "
            "this user, with a median of "
            f"{np.median(scores['three']):.2f}.\nWeighting rare skills more keeps specialist tools like pandas "
            "from being drowned out.", fontsize=10.5, color=MID, linespacing=1.5)

    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "minilm_architecture.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(out / "minilm_architecture.pdf", bbox_inches="tight", facecolor="white")
    # Slide version: the slide has its own title
    for text in titles:
        text.remove()
    ax.set_ylim(0, 79)  # crop the empty title band, keeping the same scale
    fig.set_size_inches(17.6, 9 * 79 / 90)
    fig.savefig(out / "minilm_architecture_slide.png", dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved {out / 'minilm_architecture.png'}, .pdf and minilm_architecture_slide.png")


if __name__ == "__main__":
    main()
