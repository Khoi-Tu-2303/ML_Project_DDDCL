"""Builds the R1 side-by-side table (paper vs group) with relative deviation, as markdown.
Inputs: three_way.csv (paper mean, group mean/sd), welch.csv (p-values), paper sigma typed from Table 1/2.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

S = Path(sys.argv[1])
T = pd.read_csv(S / "three_way.csv"); W = pd.read_csv(S / "welch.csv")
ORDER = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
NAME = dict(zip(ORDER, ["No Curriculum", "DDCL-Density", "DDCL-Point", "Self-Paced", "SP DDCL-Density", "SP DDCL-Point"]))
PSD = {
 "haberman": [8.898, 10.353, 9.424, 8.785, 10.741, 10.054], "new_thyroid": [5.280, 5.409, 5.683, 4.488, 4.882, 6.609],
 "banknote": [0.309, 0.261, 0.217, 0.227, 0.296, 0.371], "breast_cancer_diagnostic": [2.442, 2.673, 2.953, 2.185, 3.062, 2.293],
 "cancer": [3.993, 2.658, 3.100, 3.789, 2.999, 2.526], "liver": [6.477, 9.052, 6.098, 8.347, 9.237, 8.337],
 "pima": [6.658, 5.933, 5.460, 5.131, 6.468, 5.967], "isolet": [0.464, 0.872, 0.495, 0.654, 0.738, 0.752],
 "optical_digits": [0.790, 0.703, 0.696, 0.701, 0.711, 0.822], "clean1": [4.359, 5.489, 5.063, 3.946, 4.160, 3.077],
}
LABEL = {"haberman": "Haberman's Survival", "new_thyroid": "New-Thyroid", "banknote": "Banknote",
         "breast_cancer_diagnostic": "Breast Cancer Wisconsin (D)", "cancer": "Cancer", "liver": "Liver Disorder",
         "pima": "Pima Indians Diabetes", "isolet": "ISOLET", "optical_digits": "Optical Digits", "clean1": "Clean1"}
TABLE = {"haberman": 1, "new_thyroid": 1, "breast_cancer_diagnostic": 1, "cancer": 1, "liver": 1, "pima": 1,
         "isolet": 2, "optical_digits": 2, "clean1": 2, "banknote": 2}
SEQ = ["haberman", "new_thyroid", "banknote", "breast_cancer_diagnostic", "cancer", "liver", "pima", "isolet", "optical_digits", "clean1"]
M = T.merge(W[["ds", "strat", "p_group", "p_group_holm"]], on=["ds", "strat"])

def welch(m1, s1, m2, s2, n=30):
    """Welch t-test from summary statistics; returns (t, df, two-sided p)."""
    from scipy import stats
    v1, v2 = s1**2 / n, s2**2 / n
    t = (m1 - m2) / np.sqrt(v1 + v2)
    df = (v1 + v2)**2 / (v1**2 / (n - 1) + v2**2 / (n - 1))
    return t, df, 2 * stats.t.sf(abs(t), df)

def fp(x):
    """Format a p-value."""
    return "<0.001" if x < 0.001 else f"{x:.3f}"

lines = ["| Tập (bảng paper) | Chiến lược | Paper (TB ± σ) | Nhóm (TB ± σ) | Δ (điểm %) | Độ lệch tương đối | t | df | p | p (Holm) | Đáng xem xét |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
summ = ["| Tập | Δ trung bình | Δ tuyệt đối trung bình | Độ lệch tương đối lớn nhất | Chiến lược cao nhất: paper | Chiến lược cao nhất: nhóm |",
        "|---|---|---|---|---|---|"]
for ds in SEQ:
    x = M[M.ds == ds].set_index("strat").loc[ORDER]
    for i, s in enumerate(ORDER):
        r = x.loc[s]; psd = PSD[ds][i]
        d = r.group - r.paper; rel = 100 * d / r.paper
        tt, dfw, pw = welch(r.group, r.group_sd, r.paper, psd)
        assert abs(pw - r.p_group) < 1e-6, (ds, s, pw, r.p_group)      # must reproduce stats.py
        mark = r"\*" if r.p_group < 0.05 else ""
        holm_txt = f"**{fp(r.p_group_holm)}**" if r.p_group_holm < 0.05 else fp(r.p_group_holm)
        first = f"{LABEL[ds]} (T{TABLE[ds]})" if i == 0 else ""
        lines.append(f"| {first} | {NAME[s]} | {r.paper:.3f} ± {psd:.3f} | {r.group:.2f} ± {r.group_sd:.2f} | {d:+.2f} | {rel:+.2f}% | "
                     f"{tt:+.2f} | {dfw:.1f} | {fp(pw)} | {holm_txt} | {mark} |")
    dd = x.group - x.paper; rr = 100 * dd / x.paper
    summ.append(f"| {LABEL[ds]} | {dd.mean():+.2f} | {dd.abs().mean():.2f} | {rr.abs().max():.2f}% ({NAME[rr.abs().idxmax()]}) | "
                f"{NAME[x.paper.idxmax()]} | {NAME[x.group.idxmax()]} |")
allr = 100 * (M.group - M.paper) / M.paper
foot = (f"Toàn bộ 60 ô: Δ tuyệt đối trung bình {(M.group - M.paper).abs().mean():.2f} điểm; độ lệch tương đối tuyệt đối trung bình {allr.abs().mean():.2f}%, "
        f"trung vị {allr.abs().median():.2f}%, lớn nhất {allr.abs().max():.2f}%. "
        f"{int((M.p_group < 0.05).sum())} ô \\* (p thô < 0.05, đáng xem xét), trong đó {int((M.p_group_holm < 0.05).sum())} ô vẫn có p Holm < 0.05 (in đậm).")
(S / "r1_table.md").write_text("\n".join(lines), encoding="utf-8")
(S / "r1_summary.md").write_text("\n".join(summ) + "\n\n" + foot, encoding="utf-8")
print("\n".join(summ)); print(); print(foot)
# ranking agreement
for ds in SEQ:
    x = M[M.ds == ds]
    print(ds, "top paper:", x.loc[x.paper.idxmax(), "strat"], "| top group:", x.loc[x.group.idxmax(), "strat"])
