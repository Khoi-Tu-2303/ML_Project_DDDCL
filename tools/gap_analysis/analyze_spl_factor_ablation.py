"""Summarise the SPL factor ablation (spl_factor_ablation.py) against the paper and the group's official runs.

Usage: python analyze_spl_factor_ablation.py [out_dir=outputs/gap_analysis/spl_factor_ablation] [dataset=optical_digits]
The 'both' variant is read from outputs/gap_analysis/spl_author_intended (same code path, bit-identical on seeds 0-1).
Paper values: dynamic-ddcl.pdf Table 2 (Optical Digits); sigma = population SD, n = 30.
Writes <out_dir>/summary.md and <out_dir>/summary.csv.
"""
import sys, json, csv
from pathlib import Path
import numpy as np
from scipy.stats import ttest_ind_from_stats, wilcoxon

PROJ = Path(__file__).resolve().parents[2]
PAPER = {"no_curriculum": (98.170, 0.790), "self_paced": (98.344, 0.701),
         "sp_ddcl_density": (98.355, 0.711), "sp_ddcl_point": (98.169, 0.822)}
NAME = {"self_paced": "Self-Paced", "sp_ddcl_density": "SP DDCL-Density", "sp_ddcl_point": "SP DDCL-Point"}
LABEL = {"group": "Nhóm hiện tại", "warmup_only": "Chỉ đổi warm-up", "author_only": "Chỉ đổi cách huấn luyện",
         "both": "Đổi cả 2"}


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
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


def main(out_dir, ds):
    out_dir = Path(out_dir); rng = np.random.default_rng(0)
    off = PROJ / "outputs/single_model"
    nocl = load(off, ds, "no_curriculum")
    dirs = {"group": off, "warmup_only": out_dir / "warmup_only" / f"{ds}_default",
            "author_only": out_dir / "author_only" / f"{ds}_default",
            "both": PROJ / "outputs/gap_analysis/spl_author_intended" / f"{ds}_default"}
    rows, md = [], []
    md.append(f"# SPL factor ablation: {ds}\n")
    md.append("Δ = nhóm − paper (điểm %). p(paper) = Welch từ (TB, σ, n=30) của hai bên. "
              "Δ vs hiện tại = hiệu ghép cặp theo seed so với SPL chính thức của nhóm, KTC bootstrap 95%, p Wilcoxon. "
              "Δ vs NoCL = hiệu ghép cặp so với No Curriculum của nhóm (cùng split, cùng khởi tạo).\n")
    for s in NAME:
        pm, ps = PAPER[s]
        md.append(f"\n## {NAME[s]} (paper {pm:.2f} ± {ps:.2f})\n")
        md.append("| Biến thể | n | Accuracy | Δ vs paper | p (paper) | Δ vs hiện tại [KTC], p | Δ vs NoCL [KTC], p | Bước TB |")
        md.append("|---|---|---|---|---|---|---|---|")
        cur = load(dirs["group"], ds, s)
        for v in ("group", "warmup_only", "author_only", "both"):
            r = load(dirs[v], ds, s)
            if not r:
                md.append(f"| {LABEL[v]} | 0 | chưa có | | | | | |"); continue
            a = np.array([x[0] for x in r.values()])
            pw = ttest_ind_from_stats(a.mean(), a.std(ddof=1), len(a), pm, ps * np.sqrt(30 / 29), 30, equal_var=False).pvalue
            d1 = paired(r, cur, rng) if v != "group" else None
            d2 = paired(r, nocl, rng)
            steps = np.mean([x[1] for x in r.values()])
            f1 = "–" if d1 is None else f"{d1[0]:+.2f} [{d1[1]:+.2f}, {d1[2]:+.2f}], p={d1[3]:.3f}"
            md.append(f"| {LABEL[v]} | {len(a)} | {a.mean():.2f} ± {a.std():.2f} | {a.mean()-pm:+.2f} | {pw:.3f} | {f1} | "
                      f"{d2[0]:+.2f} [{d2[1]:+.2f}, {d2[2]:+.2f}], p={d2[3]:.3f} | {steps:.0f} |")
            rows.append(dict(strategy=s, variant=v, n=len(a), mean=round(a.mean(), 4), std=round(a.std(), 4),
                             paper=pm, delta_paper=round(a.mean() - pm, 4), p_paper=round(pw, 4),
                             delta_vs_current=None if d1 is None else round(d1[0], 4),
                             p_vs_current=None if d1 is None else round(d1[3], 4),
                             delta_vs_nocl=round(d2[0], 4), p_vs_nocl=round(d2[3], 4), steps=round(steps)))
    a = np.array([x[0] for x in nocl.values()])
    md.append(f"\nNo Curriculum của nhóm: {a.mean():.2f} ± {a.std():.2f} (paper {PAPER['no_curriculum'][0]:.2f} ± {PAPER['no_curriculum'][1]:.2f}).")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else PROJ / "outputs/gap_analysis/spl_factor_ablation",
         sys.argv[2] if len(sys.argv) > 2 else "optical_digits")
