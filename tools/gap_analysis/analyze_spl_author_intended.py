"""Compare author-intended SPL (spl_author_intended.py) with the paper and with the group's official runs.

Usage: python analyze_spl_author_intended.py <run_dir: .../optical_digits_default>
Paper values: dynamic-ddcl.pdf Table 2 (Optical Digits), sigma = population SD, n = 30.
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import ttest_ind_from_stats, wilcoxon

PROJ = Path(__file__).resolve().parents[2]
PAPER = {"no_curriculum": (98.170, 0.790), "self_paced": (98.344, 0.701),
         "sp_ddcl_density": (98.355, 0.711), "sp_ddcl_point": (98.169, 0.822)}
NAME = {"self_paced": "Self-Paced", "sp_ddcl_density": "SP DDCL-Density", "sp_ddcl_point": "SP DDCL-Point"}


def load(d, ds, strat):
    out = {}
    for f in Path(d).glob(f"{ds}_{strat}_s*/metrics.json"):
        m = json.loads(f.read_text())
        out[m["seed"]] = (100 * m["test_accuracy"], m.get("total_optimizer_steps"))
    return out


def paired(a, b, rng):
    ks = sorted(set(a) & set(b)); x = np.array([a[k][0] - b[k][0] for k in ks])
    bs = rng.choice(x, (5000, len(x))).mean(1)
    p = wilcoxon(x).pvalue if np.any(x != 0) else 1.0
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p, len(ks)


def main(run_dir):
    run_dir = Path(run_dir); ds = "optical_digits"; rng = np.random.default_rng(0)
    off = PROJ / "outputs/single_model"
    nocl = load(off, ds, "no_curriculum")
    print("| Chien luoc | Paper | Nhom chinh thuc | Y dinh tac gia | D vs paper (p Welch) | D vs chinh thuc [KTC], p | D vs NoCL nhom [KTC], p | Buoc TB |")
    print("|---|---|---|---|---|---|---|---|")
    for s in NAME:
        new, cur = load(run_dir, ds, s), load(off, ds, s)
        if not new: continue
        a = np.array([v[0] for v in new.values()]); c = np.array([v[0] for v in cur.values()])
        pm, ps = PAPER[s]
        pw = ttest_ind_from_stats(a.mean(), a.std(ddof=1), len(a), pm, ps * np.sqrt(30 / 29), 30, equal_var=False).pvalue
        d1 = paired(new, cur, rng); d2 = paired(new, nocl, rng)
        steps = np.mean([v[1] for v in new.values()])
        print(f"| {NAME[s]} (n={len(a)}) | {pm:.2f} ± {ps:.2f} | {c.mean():.2f} ± {c.std():.2f} | {a.mean():.2f} ± {a.std():.2f} | "
              f"{a.mean()-pm:+.2f} (p={pw:.2f}) | {d1[0]:+.2f} [{d1[1]:+.2f}, {d1[2]:+.2f}], p={d1[3]:.3f} | "
              f"{d2[0]:+.2f} [{d2[1]:+.2f}, {d2[2]:+.2f}], p={d2[3]:.3f} | {steps:.0f} |")
    a = np.array([v[0] for v in nocl.values()])
    print(f"\nNoCL nhom chinh thuc: {a.mean():.2f} ± {a.std():.2f} (paper 98.17 ± 0.79)")


if __name__ == "__main__":
    main(sys.argv[1])
