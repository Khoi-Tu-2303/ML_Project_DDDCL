"""Welch tests paper vs group / author-rerun, binomial SD theory, rank agreement."""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

S = Path(sys.argv[1])
T = pd.read_csv(S / "three_way.csv")
PAPER_SD = {
 "breast_cancer_diagnostic": [2.442, 2.673, 2.953, 2.185, 3.062, 2.293],
 "cancer": [3.993, 2.658, 3.100, 3.789, 2.999, 2.526],
 "haberman": [8.898, 10.353, 9.424, 8.785, 10.741, 10.054],
 "liver": [6.477, 9.052, 6.098, 8.347, 9.237, 8.337],
 "pima": [6.658, 5.933, 5.460, 5.131, 6.468, 5.967],
 "new_thyroid": [5.280, 5.409, 5.683, 4.488, 4.882, 6.609],
 "isolet": [0.464, 0.872, 0.495, 0.654, 0.738, 0.752],
 "optical_digits": [0.790, 0.703, 0.696, 0.701, 0.711, 0.822],
 "clean1": [4.359, 5.489, 5.063, 3.946, 4.160, 3.077],
 "banknote": [0.309, 0.261, 0.217, 0.227, 0.296, 0.371],
}
ORDER = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
T["paper_sd"] = [PAPER_SD[d][ORDER.index(s)] for d, s in zip(T.ds, T.strat)]

def welch(m1, s1, m2, s2, n=30):
    se = np.sqrt(s1**2 / n + s2**2 / n)
    if se == 0:
        return np.nan, np.nan
    t = (m1 - m2) / se
    df = (s1**2/n + s2**2/n)**2 / ((s1**2/n)**2/(n-1) + (s2**2/n)**2/(n-1))
    return t, 2 * stats.t.sf(abs(t), df)

out = []
for _, r in T.iterrows():
    t, p = welch(r.group, r.group_sd, r.paper, r.paper_sd)
    ta, pa = (welch(r.author, r.author_sd, r.paper, r.paper_sd) if not np.isnan(r.get("author", np.nan)) else (np.nan, np.nan))
    out.append(dict(ds=r.ds, strat=r.strat, paper=r.paper, group=r.group, d_group=r.group - r.paper, p_group=p,
                    author=r.get("author"), d_author=r.get("author", np.nan) - r.paper, p_author=pa))
O = pd.DataFrame(out)
# Holm within the 60 group-vs-paper tests
def holm(p):
    p = np.asarray(p, float); m = len(p); idx = np.argsort(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(idx):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj
O["p_group_holm"] = holm(O.p_group.fillna(1))
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
print(O.round(3).to_string(index=False))
O.to_csv(S / "welch.csv", index=False)

print("\n=== Theoretical binomial SD of a single-run accuracy (pp) ===")
SIZES = {"haberman": 306, "new_thyroid": 215, "liver": 345, "pima": 768, "cancer": 457, "breast_cancer_diagnostic": 569,
         "clean1": 476, "banknote": 1372, "optical_digits": 3823, "isolet": 6238}
for d, N in SIZES.items():
    pm = T[T.ds == d].paper.mean() / 100
    n_auth = round((N - round(N * 0.2)) * 0.1)   # author: 10% of the remaining 80%
    n_grp = round(N * 0.1)
    sd_a = 100 * np.sqrt(pm * (1 - pm) / n_auth); sd_g = 100 * np.sqrt(pm * (1 - pm) / n_grp)
    print(f"{d:26} p={pm:.3f} n_test author={n_auth:4d} -> SD {sd_a:5.2f} | group n_test={n_grp:4d} -> SD {sd_g:5.2f} | "
          f"paper SD mean {T[T.ds==d].paper_sd.mean():5.2f} | group SD mean {T[T.ds==d].group_sd.mean():5.2f} | "
          f"SE(mean,author)= {sd_a/np.sqrt(30):.2f}")

print("\n=== Rank agreement of the 6 strategies (Spearman rho) ===")
for d in T.ds.unique():
    x = T[T.ds == d]
    r_pg = stats.spearmanr(x.paper, x.group).correlation
    r_pa = stats.spearmanr(x.paper, x.author).correlation if x.author.notna().all() else np.nan
    r_ag = stats.spearmanr(x.author, x.group).correlation if x.author.notna().all() else np.nan
    print(f"{d:26} paper~group {r_pg:+.2f}  paper~author_rerun {r_pa:+.2f}  author_rerun~group {r_ag:+.2f}")

print("\n=== Paper: (4 SMOTE strategies) - (NoCL, Self-Paced), per source ===")
sm = ["ddcl_density", "ddcl_point", "sp_ddcl_density", "sp_ddcl_point"]; ns = ["no_curriculum", "self_paced"]
for d in T.ds.unique():
    x = T[T.ds == d].set_index("strat")
    f = lambda col: x.loc[sm, col].mean() - x.loc[ns, col].mean()
    print(f"{d:26} paper {f('paper'):+.2f} | author_rerun {f('author') if x.author.notna().all() else float('nan'):+.2f} | group {f('group'):+.2f}")
