"""Haberman: group pipeline with the authors' architecture (only the architecture changes).

Compares, over 6 strategies x 30 seeds (200 epochs, same splits, same shuffled train order):
  * outputs/runs_final/                                           mạng (64, 32), official runs
  * outputs/gap_analysis/group_ablation_runs/haberman_author_e200 mạng tác giả 352-512-16-16-16, dropout 0.1
Regenerate the runs with (from ML_Project_DDDCL/, one process per strategy):
  python tools/gap_analysis/group_ablation.py <scratch> haberman <strategy> author 200 0 29
Prints per-strategy accuracy ± σ (population, ddof=0) with Welch p vs the paper, and the pooled metrics table
used on the "Haberman: Vì Sao Nhóm Cao Hơn Paper" slide.  Usage: python tools/gap_analysis/haberman_arch_table.py
"""
import json, math, statistics as st
from pathlib import Path
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs" / "runs_final"
AUTH = ROOT / "outputs" / "gap_analysis" / "group_ablation_runs" / "haberman_author_e200"
S = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
PAPER = {"no_curriculum": (65.833, 8.898), "ddcl_density": (69.167, 10.353), "ddcl_point": (67.222, 9.424),
         "self_paced": (64.861, 8.785), "sp_ddcl_density": (69.028, 10.741), "sp_ddcl_point": (68.056, 10.054)}


def load(d):
    return {s: [json.loads((d / f"haberman_{s}_s{k}" / "metrics.json").read_text()) for k in range(30)] for s in S}


A, T = load(BASE), load(AUTH)
print("strategy | paper | author arch acc ± sd, Welch p vs paper | (64, 32) acc ± sd")
for s in S:
    pm, ps = PAPER[s]
    a = [m["test_accuracy"] * 100 for m in T[s]]
    b = [m["test_accuracy"] * 100 for m in A[s]]
    _, p = stats.ttest_ind_from_stats(st.mean(a), st.pstdev(a), 30, pm, ps, 30, equal_var=False)
    print(f"{s:16s} {pm:.3f} ± {ps:.3f} | {st.mean(a):.2f} ± {st.pstdev(a):.2f}  p={p:.3f} | {st.mean(b):.2f} ± {st.pstdev(b):.2f}")


def pooled(X, f):
    return st.mean([f(m) for s in S for m in X[s]])


for name, X in (("(64, 32)", A), ("author arch", T)):
    acc = [m["test_accuracy"] * 100 for s in S for m in X[s]]
    print(f"{name:12s} loss_train {pooled(X, lambda m: m['last_epoch_train_loss']):.3f}  loss_test {pooled(X, lambda m: m['test_loss']):.3f}  "
          f"acc_val {pooled(X, lambda m: m['last_epoch_val_accuracy'] * 100):.2f}  acc_test {st.mean(acc):.2f} ± {st.pstdev(acc):.2f}  "
          f"recall_major {pooled(X, lambda m: m['test_per_class_recall']['0'] * 100):.1f}  recall_minor {pooled(X, lambda m: m['test_per_class_recall']['1'] * 100):.1f}")
d = [st.mean([T[s][k]["test_accuracy"] - A[s][k]["test_accuracy"] for s in S]) * 100 for k in range(30)]
se = st.stdev(d) / math.sqrt(30)
print(f"paired per-seed accuracy change: {st.mean(d):.2f}  95% CI [{st.mean(d) - 2.045 * se:.2f}, {st.mean(d) + 2.045 * se:.2f}]")
