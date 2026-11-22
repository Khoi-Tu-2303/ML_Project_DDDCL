"""Summarise E9 (order_ablation.py): paired contrasts against the authors' verbatim pipeline.
Usage: python analyze_order_ablation.py <runs_dir>
"""
import sys, json, glob
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

root = Path(sys.argv[1])
rng = np.random.default_rng(0)
ARMS = ["verbatim", "shuf_drop", "sorted_keep", "shuf_keep"]


def boot_ci(d, n=5000):
    m = rng.choice(d, size=(n, len(d)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def pw(d):
    d = np.asarray(d)
    if np.allclose(d, 0):
        return 1.0
    try:
        return wilcoxon(d).pvalue
    except ValueError:
        return float("nan")


all_acc = {a: [] for a in ARMS}; all_loss = {a: [] for a in ARMS}
print("per dataset: mean accuracy %, final train loss, batch purity, n_dropped, n runs\n")
summary = []
for ddir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
    recs = [json.load(open(f)) for f in sorted(glob.glob(str(ddir / "run_*.json")))]
    if not recs:
        continue
    acc = {a: np.array([r["arms"][a]["acc"] for r in recs]) * 100 for a in ARMS}
    loss = {a: np.array([r["arms"][a]["final_train_loss"] for r in recs]) for a in ARMS}
    pur = {a: np.mean([r["arms"][a]["purity"] for r in recs]) for a in ARMS}
    nd = {a: recs[0]["arms"][a]["n_dropped"] for a in ARMS}
    print(f"== {ddir.name} (n={len(recs)}, n_test={recs[0]['arms']['verbatim']['n_test']})")
    for a in ARMS:
        dacc = acc[a] - acc["verbatim"]; dl = loss[a] - loss["verbatim"]
        line = f"  {a:12} acc {acc[a].mean():6.2f}  loss {loss[a].mean():.3f}  purity {pur[a]:.3f}  dropped {nd[a]:>2}"
        if a != "verbatim":
            lo, hi = boot_ci(dacc)
            line += f" | dAcc {dacc.mean():+.2f} [{lo:+.2f},{hi:+.2f}] p={pw(dacc):.3f}  dLoss {dl.mean():+.3f} p={pw(dl):.3f}"
        print(line)
        all_acc[a].append(acc[a].mean()); all_loss[a].append(loss[a].mean())
    # per-class recall of the verbatim arm vs shuffled
    cls = list(recs[0]["arms"]["verbatim"]["recall"].keys())
    for a in ("verbatim", "shuf_drop"):
        rc = {c: np.nanmean([r["arms"][a]["recall"][c] if r["arms"][a]["recall"][c] is not None else np.nan for r in recs]) for c in cls}
        print(f"    recall {a:10}: " + "  ".join(f"{c}:{v:.2f}" for c, v in rc.items()))
    summary.append(ddir.name)

print("\nacross datasets (mean over datasets of per-dataset mean difference vs verbatim)")
for a in ARMS[1:]:
    da = np.array(all_acc[a]) - np.array(all_acc["verbatim"]); dl = np.array(all_loss[a]) - np.array(all_loss["verbatim"])
    print(f"  {a:12} dAcc {da.mean():+.2f} (datasets with dAcc>0: {(da > 0).sum()}/{len(da)}, Wilcoxon p={pw(da):.3f}) | dLoss {dl.mean():+.3f} (loss lower: {(dl < 0).sum()}/{len(dl)}, p={pw(dl):.3f})")
