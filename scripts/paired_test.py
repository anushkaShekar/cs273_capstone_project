"""Paired comparison of the three recommendation modes.

evaluate.py reports each mode's precision@5 with its own confidence interval.
Those intervals overlap, but every mode is tested on the same simulated users,
so a paired test is more sensitive: it compares the modes user by user.

For each pair of modes this prints, per hidden occupation (averaged over seeds):
  - the mean difference in P@5 and Hit@5, with a 95% paired bootstrap CI
  - a Wilcoxon signed-rank p-value
  - how often each mode wins, and how often they tie

Run from the repo root:
    python scripts/paired_test.py --related "Related Occupations.txt"
(the O*NET file can be the .xlsx, the tab-separated .txt, or a .csv with the same columns)
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

import recommender  # noqa: E402
from evaluate import QUERY_SIZE, SEEDS, TOP_JOBS, score_jobs  # noqa: E402
from models import build_models  # noqa: E402

MODES = {
    "one": ("TF-IDF", recommender.recommender_one),
    "two": ("Same field", recommender.recommender_two),
    "three": ("MiniLM", recommender.recommender_three),
}
BOOTSTRAP = 5000


def load_related(path):
    if path.endswith(".xlsx"):
        rel = pd.read_excel(path)
    else:
        rel = pd.read_csv(path, sep="\t" if path.endswith(".txt") else ",")
    rel = rel[rel["Relatedness Tier"].str.startswith("Primary")]
    return rel.groupby("O*NET-SOC Code")["Related O*NET-SOC Code"].apply(set).to_dict()


# Score every mode on the same simulated users; return one row per (mode, occupation)
def collect_scores(profiles, related, encoder, query_size):
    fitted = build_models(profiles, encoder)
    codes = profiles["occupation_code"].tolist()
    title_of = dict(zip(codes, profiles["occupation_title"]))
    skills_of = {c: p.lower().split(" | ") for c, p in zip(codes, profiles["skill_profile"])}
    sources = [c for c in codes if (related.get(c, set()) & set(codes)) - {c}]

    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for source in sources:
            pool = skills_of[source]
            query = sorted(rng.choice(pool, size=min(query_size, len(pool)), replace=False).tolist())
            relevant = {title_of[c] for c in (related[source] & set(codes)) - {source}}
            for mode, (_, recommend) in MODES.items():
                results = [r for r in recommend(query, fitted[mode], profiles, top_n=TOP_JOBS + 1)
                           if r["occupation_title"] != title_of[source]][:TOP_JOBS]
                score = score_jobs([r["occupation_title"] for r in results], relevant)
                rows.append({"mode": mode, "source": source, "seed": seed,
                             "p5": score["p5"], "hit5": score["hit5"]})

    # Average the seeds, so each hidden occupation counts once
    frame = pd.DataFrame(rows).groupby(["mode", "source"])[["p5", "hit5"]].mean()
    return frame, len(sources)


def compare(a, b):
    diff = a - b
    rng = np.random.default_rng(0)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOTSTRAP)]
    nonzero = diff[diff != 0]
    p = wilcoxon(nonzero).pvalue if len(nonzero) else 1.0
    return {
        "mean_diff": diff.mean(),
        "ci": (np.percentile(means, 2.5), np.percentile(means, 97.5)),
        "p": p,
        "a_wins": int((diff > 0).sum()),
        "b_wins": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--related", default=str(ROOT / "backend" / "data" / "related_occupations.csv"),
                        help="O*NET Related Occupations (.xlsx, .txt or .csv)")
    parser.add_argument("--query-size", type=int, default=QUERY_SIZE)
    args = parser.parse_args()

    related = load_related(args.related)
    profiles = pd.read_csv(ROOT / "backend" / "data" / "occupation_skill_profiles.csv").reset_index(drop=True)
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    frame, n = collect_scores(profiles, related, encoder, args.query_size)

    print(f"\n{n} hidden occupations x {len(SEEDS)} seeds, {args.query_size} skills per user\n")
    for mode, (name, _) in MODES.items():
        m = frame.loc[mode]
        print(f"  {name:11s} P@5 {m['p5'].mean():.4f}   Hit@5 {m['hit5'].mean():.4f}")

    for metric in ["p5", "hit5"]:
        print(f"\nPaired differences in {'P@5' if metric == 'p5' else 'Hit@5'} (A minus B):")
        for x, y in combinations(MODES, 2):
            a = frame.loc[x][metric].values
            b = frame.loc[y][metric].values
            r = compare(a, b)
            verdict = "significant" if r["p"] < 0.05 and not (r["ci"][0] <= 0 <= r["ci"][1]) else "not significant"
            print(f"  {MODES[x][0]:11s} vs {MODES[y][0]:11s} diff {r['mean_diff']:+.4f} "
                  f"CI [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]  p={r['p']:.4f}  ({verdict})  "
                  f"A wins {r['a_wins']}, B wins {r['b_wins']}, ties {r['ties']}")


if __name__ == "__main__":
    main()
