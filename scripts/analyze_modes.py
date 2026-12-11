"""Why do the three recommendation modes have similar precision@5?

Runs steps 2-6 of the analysis on the same simulated users as evaluate.py
(10 skills sampled from a hidden occupation, scored against O*NET's Primary
related occupations), and saves every number to docs/mode_analysis_results.json.

  2. Overlap      - how many of the top-5 jobs each pair of modes shares
  3. Where        - P@5 per SOC major group and per profile size
  4. Query size   - P@5 when users have 3, 5, 10 or 20 skills
  5. Ceiling      - best possible P@5, and how well skill similarity tracks O*NET relatedness
  6. Fixes        - IDF-weighted MiniLM and rank-fusion hybrids, paired against TF-IDF

The three app modes are re-implemented here as score vectors so the experimental
variants can be ranked the same way. The 10-skill numbers reproduce evaluate.py.

Run from the repo root (OMP_NUM_THREADS=1 avoids a thread deadlock on macOS):
    OMP_NUM_THREADS=1 python scripts/analyze_modes.py --related "Related Occupations.xlsx"
"""
import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import SEEDS, TOP_JOBS, score_jobs  # noqa: E402
from models import build_models  # noqa: E402
from paired_test import compare, load_related  # noqa: E402
from recommender import embed_skills, match_skills  # noqa: E402

BASE = {"one": "TF-IDF", "two": "Same field", "three": "MiniLM"}
EXPERIMENTS = {
    "three_idf": "MiniLM, IDF-weighted",
    "rrf_one_three": "Hybrid TF-IDF + MiniLM",
    "rrf_one_three_idf": "Hybrid TF-IDF + MiniLM IDF",
    "rrf_all": "Hybrid of all three",
}
QUERY_SIZES = [3, 5, 10, 20]
RRF_K = 60

SOC_GROUPS = {
    "11": "Management", "13": "Business & Financial", "15": "Computer & Math",
    "17": "Architecture & Engineering", "19": "Life, Physical & Social Science",
    "21": "Community & Social Service", "23": "Legal", "25": "Education & Library",
    "27": "Arts, Design & Media", "29": "Healthcare Practitioners", "31": "Healthcare Support",
    "33": "Protective Service", "35": "Food Preparation", "37": "Building & Grounds",
    "39": "Personal Care", "41": "Sales", "43": "Office & Admin Support",
    "45": "Farming, Fishing & Forestry", "47": "Construction & Extraction",
    "49": "Installation & Repair", "51": "Production", "53": "Transportation",
}


class Scorer:
    """Turns a skill list into a score for every job, for each mode."""

    def __init__(self, profiles, fitted):
        self.one, self.two, self.three = fitted["one"], fitted["two"], fitted["three"]
        self.features = fitted["feature_names"]
        vectorizer = self.one["vectorizer"]
        self.idf = dict(zip(self.features, vectorizer.idf_))
        self.n = len(profiles)

        # IDF-weighted MiniLM: rare skills count more in the average, as in TF-IDF
        job_skills = profiles["skill_profile"].str.lower().str.split(" | ", regex=False)
        self.job_idf_embeddings = np.vstack([self.idf_embed(s) for s in job_skills])

    def idf_embed(self, skills):
        vectors = self.three["skill_vectors"]
        weights = np.array([self.idf[s] for s in skills])
        vector = (weights[:, None] * np.array([vectors[s] for s in skills])).sum(axis=0)
        return vector / np.linalg.norm(vector)

    def all_scores(self, skills):
        matched = match_skills(skills, self.features)
        user_tfidf = self.one["vectorizer"].transform([" | ".join(matched)])
        scores = {"one": (self.one["tfidf_matrix"] @ user_tfidf.T).toarray().ravel()}

        user_svd = normalize(self.two["svd"].transform(user_tfidf))
        cluster = self.two["kmeans"].predict(user_svd)[0]
        in_cluster = self.two["kmeans"].labels_ == cluster
        two = np.full(self.n, -np.inf)
        two[in_cluster] = self.two["svd_matrix"][in_cluster] @ user_svd.ravel()
        scores["two"] = two

        scores["three"] = self.three["embeddings"] @ embed_skills(matched, self.three["skill_vectors"])
        scores["three_idf"] = self.job_idf_embeddings @ self.idf_embed(matched)

        scores["rrf_one_three"] = rrf(scores["one"], scores["three"])
        scores["rrf_one_three_idf"] = rrf(scores["one"], scores["three_idf"])
        scores["rrf_all"] = rrf(scores["one"], scores["two"], scores["three"])
        return scores


def ranked(scores):
    """Job indices best first, leaving out jobs with no similarity (as top_jobs does)."""
    order = np.argsort(-scores, kind="stable")
    return order[scores[order] > 0]


def rrf(*score_lists):
    """Reciprocal rank fusion: add 1 / (60 + rank) from each mode."""
    fused = np.zeros(len(score_lists[0]))
    for scores in score_lists:
        order = ranked(scores)
        fused[order] += 1 / (RRF_K + np.arange(1, len(order) + 1))
    return fused


def top_five(scores, source_idx):
    scores = scores.copy()
    scores[source_idx] = -np.inf  # hide the occupation the skills came from
    return ranked(scores)[:TOP_JOBS].tolist()


def simulate(data, scorer, size):
    """One record per (seed, hidden occupation) with each mode's top-5 job indices."""
    records = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for source in data["sources"]:
            pool = data["skills"][source]
            n = len(pool) if size is None else min(size, len(pool))
            query = sorted(rng.choice(pool, size=n, replace=False).tolist())
            s = data["row"][source]
            scores = scorer.all_scores(query)
            records.append({"seed": seed, "source": source,
                            "top": {mode: top_five(v, s) for mode, v in scores.items()}})
        if size is None:
            break  # the full profile has no randomness, one pass is enough
    return records


def per_source(records, data, modes):
    """Mean P@5 and Hit@5 per hidden occupation (seeds averaged), for each mode."""
    rows = []
    for r in records:
        relevant = data["relevant"][r["source"]]
        for mode in modes:
            score = score_jobs([data["titles"][j] for j in r["top"][mode]], relevant)
            rows.append({"mode": mode, "source": r["source"], "p5": score["p5"], "hit5": score["hit5"]})
    return pd.DataFrame(rows).groupby(["mode", "source"])[["p5", "hit5"]].mean()


def overlap(records, data):
    result = {}
    for a, b in combinations(BASE, 2):
        shared = np.array([len(set(r["top"][a]) & set(r["top"][b])) for r in records])
        result[f"{a}_vs_{b}"] = {
            "mean_shared_of_5": round(float(shared.mean()), 3),
            "identical_sets_pct": round(float((shared == 5).mean() * 100), 1),
            "no_overlap_pct": round(float((shared == 0).mean() * 100), 1),
            "distribution_pct": {k: round(float((shared == k).mean() * 100), 1) for k in range(6)},
        }

    # If each user could pick the best mode, or see the union of all three lists
    best_of_three, found_any, found = [], [], defaultdict(list)
    for r in records:
        relevant = data["relevant"][r["source"]]
        hits = {m: {j for j in r["top"][m] if data["titles"][j] in relevant} for m in BASE}
        best_of_three.append(max(len(h) for h in hits.values()) / TOP_JOBS)
        union = set().union(*hits.values())
        found_any.append(len(union))
        for m in BASE:
            found[m].append(len(hits[m]))
    result["best_of_three_p5"] = round(float(np.mean(best_of_three)), 4)
    result["correct_jobs_found_per_user"] = {BASE[m]: round(float(np.mean(v)), 3) for m, v in found.items()}
    result["correct_jobs_found_by_any_mode"] = round(float(np.mean(found_any)), 3)
    return result


def breakdown(frame, data, key_of):
    table = frame["p5"].unstack(0)[list(BASE)]
    table["group"] = [key_of(s) for s in table.index]
    grouped = table.groupby("group")
    out = grouped.mean().round(4)
    out["n"] = grouped.size()
    out["best"] = out[list(BASE)].idxmax(axis=1).map(BASE)
    out["spread"] = (out[list(BASE)].max(axis=1) - out[list(BASE)].min(axis=1)).round(4)
    return out.rename(columns=BASE)


def separation(data, fitted):
    """How well does skill similarity alone pick out O*NET's related jobs? (AUC, 0.5 = chance)"""
    tfidf = fitted["one"]["tfidf_matrix"]
    tfidf_sim = (tfidf @ tfidf.T).toarray()
    emb = fitted["three"]["embeddings"]
    minilm_sim = emb @ emb.T
    skill_sets = [set(data["skills"][c]) for c in data["codes"]]

    result = {}
    for name, sim in [("TF-IDF", tfidf_sim), ("MiniLM", minilm_sim)]:
        aucs, rel_mean, other_mean = [], [], []
        for source in data["sources"]:
            s = data["row"][source]
            labels = np.array([data["titles"][j] in data["relevant"][source] for j in range(len(data["codes"]))])
            mask = np.arange(len(labels)) != s
            aucs.append(roc_auc_score(labels[mask], sim[s][mask]))
            rel_mean.append(sim[s][mask & labels].mean())
            other_mean.append(sim[s][mask & ~labels].mean())
        result[name] = {"auc": round(float(np.mean(aucs)), 4),
                        "similarity_to_related": round(float(np.mean(rel_mean)), 4),
                        "similarity_to_unrelated": round(float(np.mean(other_mean)), 4)}

    no_shared = []
    for source in data["sources"]:
        s = data["row"][source]
        rel_rows = [data["row"][c] for c in data["related_codes"][source]]
        no_shared.append(np.mean([not (skill_sets[s] & skill_sets[j]) for j in rel_rows]))
    result["related_jobs_sharing_no_skill_pct"] = round(float(np.mean(no_shared) * 100), 1)
    return result


def paired_rows(frame, modes, baseline="one"):
    rows = {}
    for mode in modes:
        if mode == baseline:
            continue
        entry = {}
        for metric in ["p5", "hit5"]:
            r = compare(frame.loc[mode][metric].values, frame.loc[baseline][metric].values)
            entry[metric] = {"diff_vs_tfidf": round(float(r["mean_diff"]), 4),
                             "ci95": [round(float(x), 4) for x in r["ci"]],
                             "p": round(float(r["p"]), 4),
                             "wins": r["a_wins"], "losses": r["b_wins"], "ties": r["ties"]}
        rows[mode] = entry
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--related", default=str(ROOT / "backend" / "data" / "related_occupations.csv"),
                        help="O*NET Related Occupations (.xlsx, .txt or .csv)")
    parser.add_argument("--out", default=str(ROOT / "docs" / "mode_analysis_results.json"))
    args = parser.parse_args()

    related = load_related(args.related)
    profiles = pd.read_csv(ROOT / "backend" / "data" / "occupation_skill_profiles.csv").reset_index(drop=True)
    fitted = build_models(profiles, SentenceTransformer("all-MiniLM-L6-v2"))
    scorer = Scorer(profiles, fitted)

    codes = profiles["occupation_code"].tolist()
    titles = profiles["occupation_title"].tolist()
    data = {
        "codes": codes, "titles": titles,
        "row": {c: i for i, c in enumerate(codes)},
        "skills": {c: p.lower().split(" | ") for c, p in zip(codes, profiles["skill_profile"])},
        "sources": [c for c in codes if (related.get(c, set()) & set(codes)) - {c}],
    }
    data["related_codes"] = {c: (related[c] & set(codes)) - {c} for c in data["sources"]}
    data["relevant"] = {c: {titles[data["row"][r]] for r in data["related_codes"][c]} for c in data["sources"]}
    all_modes = list(BASE) + list(EXPERIMENTS)
    names = {**BASE, **EXPERIMENTS}
    out = {}

    print("Simulating users...", flush=True)
    runs = {size: simulate(data, scorer, size) for size in QUERY_SIZES}
    frames = {size: per_source(recs, data, all_modes) for size, recs in runs.items()}
    main_frame = frames[10]

    # Sanity check: the app's three modes must reproduce evaluate.py
    out["check_10_skills_p5"] = {BASE[m]: round(float(main_frame.loc[m]["p5"].mean()), 4) for m in BASE}
    print("\nCheck (should match evaluate.py: 0.2074 / 0.2108 / 0.2019):", out["check_10_skills_p5"])

    # Step 2
    out["overlap"] = overlap(runs[10], data)
    print("\n[2] Top-5 overlap (10 skills)")
    for pair, v in out["overlap"].items():
        if isinstance(v, dict) and "mean_shared_of_5" in v:
            print(f"  {pair:15s} shared {v['mean_shared_of_5']:.2f}/5, identical {v['identical_sets_pct']}%, "
                  f"no overlap {v['no_overlap_pct']}%")
    print(f"  best-of-three P@5 {out['overlap']['best_of_three_p5']}, correct jobs found: "
          f"{out['overlap']['correct_jobs_found_per_user']}, by any mode {out['overlap']['correct_jobs_found_by_any_mode']}")

    # Step 3
    by_group = breakdown(main_frame, data, lambda c: SOC_GROUPS.get(c[:2], c[:2]))
    counts = profiles.set_index("occupation_code")["skill_count"]
    bins = pd.qcut(counts, 4, labels=["smallest 25%", "25-50%", "50-75%", "largest 25%"])
    by_size = breakdown(main_frame, data, lambda c: f"{bins[c]} ({int(counts[bins == bins[c]].min())}-{int(counts[bins == bins[c]].max())} skills)")
    out["by_soc_group"] = by_group.reset_index().to_dict("records")
    out["by_profile_size"] = by_size.reset_index().to_dict("records")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n[3] P@5 by SOC major group\n", by_group.sort_values("spread", ascending=False))
        print("\n[3] P@5 by profile size\n", by_size)

    # Step 4
    out["by_query_size"] = {size: {names[m]: {"p5": round(float(f.loc[m]["p5"].mean()), 4),
                                              "hit5": round(float(f.loc[m]["hit5"].mean()), 4)}
                                   for m in BASE}
                            for size, f in frames.items()}
    out["by_query_size_paired"] = {size: paired_rows(f, list(BASE)) for size, f in frames.items()}
    print("\n[4] By query size")
    for size, v in out["by_query_size"].items():
        print(f"  {size:2d} skills: " + "  ".join(f"{k} P@5 {x['p5']:.4f} Hit@5 {x['hit5']:.4f}" for k, x in v.items()))

    # Step 5
    full = per_source(simulate(data, scorer, None), data, list(BASE))
    perfect = np.mean([min(TOP_JOBS, len(data["relevant"][c])) / TOP_JOBS for c in data["sources"]])
    out["ceiling"] = {
        "perfect_ranking_p5": round(float(perfect), 4),
        "mean_related_jobs": round(float(np.mean([len(data["relevant"][c]) for c in data["sources"]])), 2),
        "full_profile_p5": {BASE[m]: round(float(full.loc[m]["p5"].mean()), 4) for m in BASE},
        "separation": separation(data, fitted),
    }
    print("\n[5] Ceiling:", json.dumps(out["ceiling"], indent=2))

    # Step 6
    out["fixes"] = {}
    for size in [3, 10]:
        f = frames[size]
        out["fixes"][size] = {
            "means": {names[m]: {"p5": round(float(f.loc[m]["p5"].mean()), 4),
                                 "hit5": round(float(f.loc[m]["hit5"].mean()), 4)} for m in all_modes},
            "paired_vs_tfidf": {names[m]: v for m, v in paired_rows(f, all_modes).items()},
        }
        print(f"\n[6] Fixes, {size} skills (paired against TF-IDF)")
        for m in all_modes:
            mean = out["fixes"][size]["means"][names[m]]
            line = f"  {names[m]:28s} P@5 {mean['p5']:.4f}  Hit@5 {mean['hit5']:.4f}"
            if m != "one":
                pr = out["fixes"][size]["paired_vs_tfidf"][names[m]]
                line += (f"   dP@5 {pr['p5']['diff_vs_tfidf']:+.4f} {pr['p5']['ci95']} p={pr['p5']['p']:.3f}"
                         f"   dHit@5 {pr['hit5']['diff_vs_tfidf']:+.4f} p={pr['hit5']['p']:.3f}")
            print(line)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
