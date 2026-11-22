import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

S = Path(sys.argv[1])
def boot_ci(x, B=5000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x)
    m = [r.choice(x, len(x)).mean() for _ in range(B)]
    return np.percentile(m, [2.5, 97.5])

print("=== E5: authors' code, SP_DENSITY with SMOTE on vs off (paired by seed: same split RNG start) ===")
rows = []
for f in glob.glob(str(S / "author_ablation/*/*/run_*.json")):
    rows.append(json.load(open(f)))
A = pd.DataFrame(rows)
A.to_csv(S / "author_ablation_runs.csv", index=False)
for ds in sorted(A.dataset.unique()):
    on = A[(A.dataset == ds) & (A.strategy == "SP_DENSITY") & (A.smote == "on")].set_index("run")
    off = A[(A.dataset == ds) & (A.strategy == "SP_DENSITY") & (A.smote == "off")].set_index("run")
    if len(on) == 0 or len(off) == 0:
        continue
    idx = on.index.intersection(off.index)
    d = 100 * (on.loc[idx, "acc"] - off.loc[idx, "acc"])
    w = stats.wilcoxon(on.loc[idx, "acc"], off.loc[idx, "acc"]) if (d != 0).any() else None
    syn_share = (on.n_test_syn / on.n_test).mean()
    acc_syn = on.acc_syn.dropna()
    print(f"{ds:24} n={len(idx):2d} | ON {100*on.acc.mean():6.2f}  OFF {100*off.acc.mean():6.2f}  Δ={d.mean():+5.2f} "
          f"CI95[{boot_ci(d)[0]:+.2f},{boot_ci(d)[1]:+.2f}] p_wilcoxon={w.pvalue if w else float('nan'):.3f} | "
          f"pool syn={on.n_pool_syn.mean():5.1f}/{on.n_pool.mean():.0f} | test syn share={100*syn_share:4.1f}% | "
          f"ON acc real-only {100*on.acc_real.mean():6.2f}  acc on syn rows {100*acc_syn.mean() if len(acc_syn) else float('nan'):6.2f} (runs with syn: {len(acc_syn)})")
    # class mix of the test set
    def share_min(df):
        return np.mean([min(v.values()) / sum(v.values()) for v in df.test_class_counts])
    print(f"{'':24} minority share in test: ON {100*share_min(on):.1f}%  OFF {100*share_min(off):.1f}% | "
          f"recall per class ON {pd.DataFrame(list(on.per_class_recall)).mean().round(3).to_dict()}  OFF {pd.DataFrame(list(off.per_class_recall)).mean().round(3).to_dict()}")

print("\n=== E6: authors' code, NO_CL (class-sorted, drop_remainder, no shuffle) ===")
for ds in ["New-Thyroid", "Haberman"]:
    x = A[(A.dataset == ds) & (A.strategy == "NO_CL")]
    if len(x) == 0: continue
    rec = pd.DataFrame(list(x.per_class_recall)).mean()
    tails = pd.Series([l for t in x.dropped_tail_labels for l in t]).value_counts().to_dict()
    print(f"{ds:14} n={len(x)} acc={100*x.acc.mean():.2f}±{100*x.acc.std(ddof=0):.2f}  per-class recall {rec.round(3).to_dict()}  "
          f"dropped rows/epoch={x.n_dropped_each_epoch.mean():.1f} labels of dropped tail (all runs) {tails}")

print("\n=== Group pipeline ablations (scratch) vs official runs, paired by seed 0-9 ===")
OUT = Path(r"c:\Users\dnhup\Work\Courses\HK5\ML\ML_Project_DDDCL\outputs")
def load(pattern):
    r = {}
    for f in glob.glob(pattern):
        j = json.load(open(f)); r[j["seed"]] = 100 * j["test_accuracy"]
    return pd.Series(r).sort_index()
base_iso = load(str(OUT / "single_model/isolet_no_curriculum_s*/metrics.json"))
base_opt = load(str(OUT / "single_model/optical_digits_no_curriculum_s*/metrics.json"))
base_opt_spd = load(str(OUT / "single_model/optical_digits_sp_ddcl_density_s*/metrics.json"))
G = {
  "ISOLET full 7797, default (64,32) [official]": base_iso.loc[0:9],
  "ISOLET 6238 (=author file), default (64,32)": load(str(S / "group_ablation/isolet6238_default_e200/*/metrics.json")),
  "ISOLET full 7797, author arch (512 relu)": load(str(S / "group_ablation/isolet_author_e200/*/metrics.json")),
  "ISOLET 6238, author arch (512 relu)": load(str(S / "group_ablation/isolet6238_author_e200/*/metrics.json")),
  "Optical NoCL default e200 [official]": base_opt.loc[0:9],
  "Optical SP-Density default e200 [official]": base_opt_spd.loc[0:9],
  "Optical NoCL default e370 (= SPL step budget)": load(str(S / "group_ablation/optical_digits_default_e370/*/metrics.json")),
  "Optical NoCL author arch e200": load(str(S / "group_ablation/optical_digits_author_e200/optical_digits_no_curriculum*/metrics.json")),
  "Optical SP-Density author arch e200": load(str(S / "group_ablation/optical_digits_author_e200/optical_digits_sp_ddcl_density*/metrics.json")),
}
for k, v in G.items():
    print(f"{k:52} n={len(v):2d} mean={v.mean():6.2f} sd={v.std(ddof=0):.2f}")
def paired(a, b, label):
    i = G[a].index.intersection(G[b].index)
    if len(i) < 3: return
    d = G[a].loc[i] - G[b].loc[i]
    p = stats.wilcoxon(G[a].loc[i], G[b].loc[i]).pvalue if (d != 0).any() else float("nan")
    print(f"  {label:60} Δ={d.mean():+.2f} pp  CI95[{boot_ci(d)[0]:+.2f},{boot_ci(d)[1]:+.2f}]  p={p:.4f}  (n={len(i)})")
print()
paired("ISOLET 6238 (=author file), default (64,32)", "ISOLET full 7797, default (64,32) [official]", "data version: 6238 - 7797 (default arch)")
paired("ISOLET full 7797, author arch (512 relu)", "ISOLET full 7797, default (64,32) [official]", "architecture: author - default (full data)")
paired("ISOLET 6238, author arch (512 relu)", "ISOLET 6238 (=author file), default (64,32)", "architecture: author - default (6238)")
paired("ISOLET 6238, author arch (512 relu)", "ISOLET full 7797, default (64,32) [official]", "both changed vs official")
paired("Optical NoCL default e370 (= SPL step budget)", "Optical NoCL default e200 [official]", "Optical: +85% steps for NoCL (e370 - e200)")
paired("Optical SP-Density default e200 [official]", "Optical NoCL default e370 (= SPL step budget)", "Optical: SP-D - NoCL at equal step budget")
paired("Optical SP-Density default e200 [official]", "Optical NoCL default e200 [official]", "Optical: SP-D - NoCL (official, seeds 0-9)")
paired("Optical SP-Density author arch e200", "Optical NoCL author arch e200", "Optical author arch: SP-D - NoCL")
paired("Optical NoCL author arch e200", "Optical NoCL default e200 [official]", "Optical: author arch - default (NoCL)")
