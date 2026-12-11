"""Report figures for the mode analysis, in the same style as the report's existing charts.

  docs/figures/ndcg_results.pdf  - Fig. 3 redrawn without the random line (1.2% is the
                                    random baseline for precision, not for nDCG)
  docs/figures/fix_results.pdf   - precision and hit rate for the current modes and the fixes

Numbers come from docs/mode_analysis_results.json (run scripts/analyze_modes.py first).

    python scripts/make_report_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
TEAL, INK, ACCENT, GRID, ORANGE = "#17667A", "#22313A", "#B4531F", "#E3E8EA", "#E08E2B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

# nDCG@5 as reported in Table I (from backend/metrics/metrics_log.jsonl)
NDCG = {"Exact skills": 24.0, "Same field": 23.8, "Similar skills": 22.8}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def ndcg_chart():
    fig, ax = plt.subplots(figsize=(4.4, 2.9), dpi=300)
    names, values = list(NDCG), list(NDCG.values())
    ax.bar(range(3), values, width=0.5, color=TEAL)
    for i, v in enumerate(values):
        ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(3), names)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 30)
    ax.set_ylabel("nDCG (%)")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "ndcg_results.pdf")
    plt.close(fig)


def fix_chart():
    results = json.loads((ROOT / "docs" / "mode_analysis_results.json").read_text())["fixes"]["10"]["means"]
    rows = [("Exact\nskills", "TF-IDF", TEAL), ("Same\nfield", "Same field", TEAL),
            ("Similar\nskills", "MiniLM", TEAL), ("Similar\n+ IDF", "MiniLM, IDF-weighted", ORANGE),
            ("Hybrid", "Hybrid TF-IDF + MiniLM IDF", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), dpi=300)
    for ax, (metric, label, top) in zip(axes, [("p5", "Precision (%)", 30), ("hit5", "Hit rate (%)", 80)]):
        values = [results[key][metric] * 100 for _, key, _ in rows]
        ax.bar(range(len(rows)), values, width=0.6, color=[c for _, _, c in rows])
        for i, v in enumerate(values):
            ax.text(i, v + top * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(len(rows)), [n for n, _, _ in rows], fontsize=8)
        ax.set_ylim(0, top)
        ax.set_ylabel(label)
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fix_results.pdf")
    fig.savefig(OUT / "fix_results.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ndcg_chart()
    fix_chart()
    print(f"Saved ndcg_results.pdf and fix_results.pdf/.png to {OUT}")
