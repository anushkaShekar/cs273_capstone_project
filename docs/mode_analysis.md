# Why the three modes have similar precision@5

**Question:** Exact skills (TF-IDF), Same field (SVD + k-means) and Similar skills (MiniLM) all score about 0.20 precision@5. Why, and can it be improved?

**Short answer:** The tie is real, but the three modes don't behave the same way. Each one recommends different jobs and gets a different third of the occupations right, and these wins and losses cancel out in the average. All three run into the same limit: software skills only loosely predict which jobs O\*NET calls "related," so even a user who lists every skill of their job gets only about 1 in 4 recommendations right. Similar skills (MiniLM) was also held back by plain averaging, which makes every job look alike. Weighting each skill by its rarity (IDF) and combining it with Exact skills raises precision@5 from 0.207 to 0.243, and the gain is significant.

## Setup

These results use the same test as `scripts/evaluate.py`:
- **Users:** each simulated user gets 10 skills sampled from one occupation, and that occupation is hidden from the results.
- **Scoring:** the top 5 jobs are scored against O\*NET 31.0's *Primary* related occupations.
- **Scale:** 715 occupations × 3 seeds.

Every comparison is **paired**: all modes are scored on the same users, and the differences are tested per occupation. Each one reports a 95% bootstrap confidence interval (CI) and a Wilcoxon signed-rank p-value.

- **Scripts:** [`scripts/paired_test.py`](../scripts/paired_test.py) (step 1) and [`scripts/analyze_modes.py`](../scripts/analyze_modes.py) (steps 2–6).
- **Raw numbers:** [`mode_analysis_results.json`](mode_analysis_results.json).
- **Check:** the three app modes reproduce the logged P@5 exactly (0.2074 / 0.2108 / 0.2019).

## 1. Is the tie real?

On P@5, yes. No pair of modes differs significantly.

| Comparison | P@5 difference | 95% CI | p | A wins / B wins / ties |
|---|---|---|---|---|
| Exact skills − Same field | −0.003 | [−0.014, +0.007] | 0.85 | 240 / 239 / 236 |
| Exact skills − Similar skills | +0.006 | [−0.006, +0.016] | 0.12 | 251 / 233 / 231 |
| Same field − Similar skills | +0.009 | [−0.003, +0.021] | 0.10 | 254 / 240 / 221 |

On Hit@5 (whether at least one correct job appears in the top 5), Exact skills is significantly better:
- **vs Same field:** +7.9 points (p < 0.001).
- **vs Similar skills:** +4.5 points (p = 0.001).

The win/loss columns show that each mode beats each other mode on roughly a third of the occupations. The modes are tied on average, but they are not interchangeable.

## 2. Do the modes recommend the same jobs?

Mostly not.

| Pair | Jobs shared (of 5) | Identical top 5 | No overlap |
|---|---|---|---|
| Exact skills & Same field | 1.96 | 1.9% | 11.6% |
| Exact skills & Similar skills | 1.54 | 0.6% | 18.9% |
| Same field & Similar skills | 1.37 | 0.7% | 29.1% |

Each mode finds about one correct job per user (Exact skills 1.04, Same field 1.05, Similar skills 1.01). Together, the three modes find **1.82** different correct jobs per user. If each user could choose the best of the three lists, P@5 would be **0.31** instead of about 0.21. The modes are finding *different* correct answers in roughly equal numbers, which is why their averages match. It also suggests that combining them could help (section 6).

## 3. Where does each mode win?

**By field (SOC major group).** No mode wins everywhere. The groups with the biggest gaps:

| Field | n | Exact skills | Same field | Similar skills | Best |
|---|---|---|---|---|---|
| Construction & Extraction | 33 | 0.25 | **0.29** | 0.20 | Same field |
| Computer & Math | 36 | 0.25 | 0.31 | **0.33** | Similar skills |
| Healthcare Practitioners | 81 | 0.29 | **0.29** | 0.23 | Same field |
| Architecture & Engineering | 56 | 0.20 | 0.22 | **0.23** | Similar skills |
| Business & Financial | 48 | 0.18 | 0.19 | **0.21** | Similar skills |
| Community & Social Service | 14 | **0.15** | 0.10 | 0.10 | Exact skills |
| Sales | 19 | **0.16** | 0.11 | 0.12 | Exact skills |

Similar skills tends to win in software-heavy fields, where many tools have related names and meanings (Computer & Math, Engineering, Business). Exact skills tends to win in fields with fewer, more distinctive tools (Sales, Community Service, Protective Service). Same field does best where occupations form tight families (Construction, Healthcare). The full table is in the JSON file.

**By the size of the hidden job's skill profile:**

| Profile size | n | Exact skills | Same field | Similar skills |
|---|---|---|---|---|
| 1–13 skills | 199 | **0.157** | 0.150 | 0.123 |
| 14–21 skills | 164 | **0.196** | 0.176 | 0.172 |
| 22–36 skills | 175 | **0.271** | 0.268 | 0.258 |
| 37–423 skills | 177 | 0.212 | 0.255 | **0.263** |

Exact skills is best for jobs with small skill profiles, and Similar skills is best for jobs with large ones. When the two are averaged together, these opposite trends hide each other.

## 4. Does the number of skills a user enters matter?

| Skills given | Exact skills | Same field | Similar skills |
|---|---|---|---|
| 3 | 0.130 | **0.145** | 0.122 |
| 5 | 0.162 | **0.172** | 0.146 |
| 10 | 0.207 | 0.211 | 0.202 |
| 20 | **0.244** | 0.242 | 0.238 |

All three modes improve at the same rate as users enter more skills. The only significant P@5 difference appears with very short lists: with 3 skills, Same field beats Exact skills by 1.5 points (p = 0.008). Clustering helps when there is little information to go on, but it also costs Hit@5 at every size, because it can never recommend a job outside the user's cluster. We expected Similar skills to pull ahead with short lists. It did not, which points to a problem with how it builds its vectors (section 5).

## 5. Is something limiting all three modes?

- **The answer key is not the limit.** A perfect ranking would score P@5 = **0.98**, because occupations have 8.8 related jobs on average.
- **The skills are the limit.** Even when the user enters *every* skill of the hidden job, P@5 only reaches **0.27 / 0.26 / 0.25** for Exact skills / Same field / Similar skills. O\*NET defines "related" by work activities, knowledge and tasks, not by software. Software skill similarity predicts relatedness reasonably well, but not precisely: a related job ranks above an unrelated one about 80% of the time (AUC: Exact skills 0.82, Similar skills 0.80). All three modes reach about the same level because they all use the same information.
- **Averaging blurs Similar skills.** With plain averaging, a job's MiniLM similarity to its related jobs is 0.875, and to unrelated jobs it is 0.805. That gap is only 0.07, so every job vector ends up near a generic "software" vector. Common tools like Excel and Outlook count just as much as specialist ones. Exact skills (TF-IDF) avoids this by giving rare skills more weight: 0.19 for related jobs vs 0.05 for unrelated ones.

## 6. Fixes we tried

All the fixes were tested on the same users and compared against Exact skills:
- **Similar skills, IDF-weighted:** each skill's embedding is weighted by its TF-IDF rarity (IDF) before averaging, for both jobs and users.
- **Hybrids:** two or three modes combined with reciprocal rank fusion (each mode adds 1 / (60 + rank) to a job's score). No settings were tuned.

**10 skills**

| Variant | P@5 | Hit@5 | P@5 change vs Exact skills | p |
|---|---|---|---|---|
| Exact skills (current) | 0.207 | 0.625 | — | — |
| Similar skills (current) | 0.202 | 0.580 | −0.006 | 0.12 |
| Similar skills, IDF-weighted | 0.227 | 0.635 | **+0.020** | 0.001 |
| Hybrid Exact + Similar skills | 0.220 | 0.619 | +0.012 | 0.02 |
| **Hybrid Exact + IDF-weighted Similar skills** | **0.243** | **0.675** | **+0.036** | **<0.001** |
| Hybrid of all three | 0.204 | 0.560 | −0.004 | 0.26 |

**3 skills:** the best hybrid again does best, with P@5 0.151 vs 0.130 and Hit@5 0.485 vs 0.450, both p ≤ 0.001.

**What this shows:**
1. IDF weighting alone turns Similar skills from the weakest mode into one that beats Exact skills. This confirms that averaging was its main problem.
2. Combining Exact skills with IDF-weighted Similar skills gives the best result. Each mode finds different correct jobs (section 2), and fusion picks up both. P@5 improves by 17% (0.207 → 0.243) and Hit@5 by 5 points.
3. Adding Same field to the hybrid makes it worse, because its cluster restriction removes good jobs from other fields.

**Caveat:** the fixes were chosen and tested on the same simulated users. Only four simple variants were tried and nothing was tuned, so the risk of overfitting is small, but a held-out check would make the result stronger.

## When to use which mode

- **Exact skills:** best when the user's tools are distinctive and they want jobs that use the *same* tools. It also has the best Hit@5, so it most reliably returns at least one good job.
- **Same field:** best when the user has entered only a few skills and wants to stay within one career family. It is weaker for career changes, because it never leaves the user's cluster.
- **Similar skills:** best for exploring jobs that use *similar* tools under different names, especially in software-heavy fields. It needs the IDF weighting to work well.
- **Hybrid (Exact skills + IDF-weighted Similar skills):** the best overall default in these tests. It isn't in the app yet.

## Notes

- The 10-skill filter is applied *before* rare skills are dropped, so 67 occupations end up with fewer than 10 skills (the smallest has 1). For those occupations, simulated users get every skill the job has.
- A step-by-step example of all three modes on one job and one skill list, with the top 5 from each mode side by side, is in [`worked_example.md`](worked_example.md).
- On macOS the scripts can hang inside scipy, because two thread pools lock up waiting on each other. Run them with `OMP_NUM_THREADS=1`.
- The answer key is `backend/data/related_occupations.csv`, the O\*NET 31.0 Related Occupations file ([source](https://www.onetcenter.org/dl_files/database/db_31_0_excel/Related%20Occupations.xlsx), saved as CSV; O\*NET data is CC BY 4.0, from the U.S. Department of Labor/ETA). `paired_test.py` and `analyze_modes.py` use it by default, and `evaluate.py` takes it with `--related backend/data/related_occupations.csv`. To reproduce: `OMP_NUM_THREADS=1 python scripts/paired_test.py` and `OMP_NUM_THREADS=1 python scripts/analyze_modes.py`.
