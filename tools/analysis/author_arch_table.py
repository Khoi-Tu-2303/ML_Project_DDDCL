"""Summarise outputs/runs_author_arch: the official R1 protocol with the authors' architecture.

Compares, per dataset and strategy (30 seeds each, sigma = population std, ddof=0):
  paper (Table 1/2)  |  group, fixed MLP (64, 32)  = outputs/single_model  |  group, authors' architecture = outputs/runs_author_arch
with Welch p-values against the paper, and per dataset the mean over the 6 strategies and the paired
(per-seed) change caused by the architecture alone.

Run from ML_Project_DDDCL/:  python tools/analysis/author_arch_table.py
Writes outputs/runs_author_arch/summary_by_strategy.csv and summary_by_dataset.csv.
"""
import csv
import json
import math
import statistics as st
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs" / "single_model"
AUTH = ROOT / "outputs" / "runs_author_arch"
SUFFIX = "_author_arch"
STRATS = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
DATASETS = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic", "cancer", "liver", "pima", "clean1"]
PAPER_SD = {  # sigma of Table 1/2 of the paper, in STRATS order (same values as paper_vs_group_table.py)
    "haberman": [8.898, 10.353, 9.424, 8.785, 10.741, 10.054], "new_thyroid": [5.280, 5.409, 5.683, 4.488, 4.882, 6.609],
    "banknote": [0.309, 0.261, 0.217, 0.227, 0.296, 0.371], "breast_cancer_diagnostic": [2.442, 2.673, 2.953, 2.185, 3.062, 2.293],
    "cancer": [3.993, 2.658, 3.100, 3.789, 2.999, 2.526], "liver": [6.477, 9.052, 6.098, 8.347, 9.237, 8.337],
    "pima": [6.658, 5.933, 5.460, 5.131, 6.468, 5.967], "clean1": [4.359, 5.489, 5.063, 3.946, 4.160, 3.077],
}
PAPER_MEAN = {}
with open(ROOT / "outputs" / "gap_analysis" / "three_way.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        PAPER_MEAN[(r["ds"], r["strat"])] = float(r["paper"])


def accs(directory: Path, ds: str, strat: str, suffix: str):
    out = {}
    for seed in range(30):
        p = directory / f"{ds}_{strat}_s{seed}{suffix}" / "metrics.json"
        if p.is_file():
            out[seed] = json.loads(p.read_text())["test_accuracy"] * 100
    return out


def welch_p(m1, s1, m2, s2, n=30):
    return stats.ttest_ind_from_stats(m1, s1, n, m2, s2, n, equal_var=False)[1]


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


by_strategy, by_dataset = [], []
for ds in DATASETS:
    means = {"paper": [], "base": [], "auth": []}
    paired = []  # per-seed mean over strategies of (author arch - base)
    per_seed = {}
    for i, s in enumerate(STRATS):
        a = accs(AUTH, ds, s, SUFFIX)
        b = accs(BASE, ds, s, "")
        if len(a) < 30 or len(b) < 30:
            print(f"{ds}/{s}: incomplete (author arch {len(a)}/30, base {len(b)}/30) - skipped")
            continue
        pm, ps = PAPER_MEAN[(ds, s)], PAPER_SD[ds][i]
        am, asd = st.mean(a.values()), st.pstdev(a.values())
        bm, bsd = st.mean(b.values()), st.pstdev(b.values())
        pa = welch_p(am, asd, pm, ps) if asd > 0 or ps > 0 else float("nan")
        pb = welch_p(bm, bsd, pm, ps) if bsd > 0 or ps > 0 else float("nan")
        by_strategy.append({"dataset": ds, "strategy": s, "paper_mean": pm, "paper_sd": ps,
                            "base_mean": round(bm, 2), "base_sd": round(bsd, 2), "base_p_vs_paper": round(pb, 3),
                            "author_arch_mean": round(am, 2), "author_arch_sd": round(asd, 2), "author_arch_p_vs_paper": round(pa, 3),
                            "arch_effect": round(am - bm, 2)})
        means["paper"].append(pm); means["base"].append(bm); means["auth"].append(am)
        for seed in range(30):
            per_seed.setdefault(seed, []).append(a[seed] - b[seed])
    if len(means["auth"]) < len(STRATS):
        continue
    d = [st.mean(per_seed[k]) for k in range(30)]
    se = st.stdev(d) / math.sqrt(30)
    t_crit = stats.t.ppf(0.975, 29)
    p_pair = stats.ttest_1samp(d, 0)[1] if se > 0 else float("nan")
    by_dataset.append({"dataset": ds, "paper_mean": round(st.mean(means["paper"]), 2), "base_mean": round(st.mean(means["base"]), 2),
                       "author_arch_mean": round(st.mean(means["auth"]), 2),
                       "base_minus_paper": round(st.mean(means["base"]) - st.mean(means["paper"]), 2),
                       "author_arch_minus_paper": round(st.mean(means["auth"]) - st.mean(means["paper"]), 2),
                       "arch_effect": round(st.mean(d), 2), "arch_effect_ci95_low": round(st.mean(d) - t_crit * se, 2),
                       "arch_effect_ci95_high": round(st.mean(d) + t_crit * se, 2), "arch_effect_paired_p": fmt_p(p_pair) if p_pair == p_pair else "nan"})

for name, rows in (("summary_by_strategy.csv", by_strategy), ("summary_by_dataset.csv", by_dataset)):
    if rows:
        with open(AUTH / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

print("dataset | paper | (64,32) | author arch | (64,32)-paper | author-paper | arch effect [95% CI] paired p")
for r in by_dataset:
    print(f"{r['dataset']:26s} {r['paper_mean']:6.2f} {r['base_mean']:6.2f} {r['author_arch_mean']:6.2f}  {r['base_minus_paper']:+5.2f}  {r['author_arch_minus_paper']:+5.2f}  "
          f"{r['arch_effect']:+5.2f} [{r['arch_effect_ci95_low']:+.2f}, {r['arch_effect_ci95_high']:+.2f}] p={r['arch_effect_paired_p']}")
