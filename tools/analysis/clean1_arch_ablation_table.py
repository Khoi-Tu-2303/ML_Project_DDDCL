"""Clean1 architecture ablation: summary table + figure (one factor changed at a time).

Reads: outputs/single_model (64-32), outputs/runs_author_arch (authors' network),
       outputs/gap_analysis/clean1_arch_ablation/<variant>/ (tools/experiment/run_clean1_arch_ablation.py).
Writes: outputs/gap_analysis/clean1_arch_ablation/summary.txt, outputs/figures/loss_author_arch/clean1_arch_ablation.png
Usage (from ML_Project_DDDCL/): .venv/Scripts/python.exe tools/analysis/clean1_arch_ablation_table.py
"""
import json, math, random, statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
S = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
ABL = ROOT / "outputs" / "gap_analysis" / "clean1_arch_ablation"
N_IN, N_TRAIN = 166, 332
SPIKE_ABS, SPIKE_REL, SPIKE_FROM = 0.05, 5.0, 30

# name -> (label, hidden layers, dropout, runs dir, suffix)
VARS = {
    "g6432": ("64-32, ReLU (nhóm)", [64, 32], None, ROOT / "outputs" / "single_model", ""),
    "tanh6432": ("64-32, tanh", [64, 32], None, ABL / "tanh6432", "_abl_tanh6432"),
    "small": ("96-40-60-16-16, tanh, dropout 0.1", [96, 40, 60, 16, 16], None, ABL / "small", "_abl_small"),
    "relu_nodrop": ("384-...-16, ReLU, không dropout", [384, 160, 240, 16, 16], None, ABL / "relu_nodrop", "_abl_relu_nodrop"),
    "relu": ("384-...-16, ReLU, dropout 0.1", [384, 160, 240, 16, 16], None, ABL / "relu", "_abl_relu"),
    "nodrop": ("384-...-16, tanh, không dropout", [384, 160, 240, 16, 16], None, ABL / "nodrop", "_abl_nodrop"),
    "author": ("384-...-16, tanh, dropout 0.1 (tác giả)", [384, 160, 240, 16, 16], None, ROOT / "outputs" / "runs_author_arch", "_author_arch"),
}


def n_params(hidden):
    tot, prev = 0, N_IN
    for u in hidden + [1]:
        tot += prev * u + u
        prev = u
    return tot


def load(root, suffix):
    out = {}
    for s in S:
        for k in range(30):
            d = root / f"clean1_{s}_s{k}{suffix}"
            if not (d / "metrics.json").exists():
                continue
            m = json.loads((d / "metrics.json").read_text())
            t = [json.loads(l) for l in (d / "trace.jsonl").read_text().splitlines()]
            out[(s, k)] = (m, [r["train_loss"] for r in t], [r["val_loss"] for r in t])
    return out


def spikes(c):
    return sum(1 for e in range(SPIKE_FROM, len(c)) if c[e] > SPIKE_ABS and c[e] > SPIKE_REL * max(min(c[e - 5:e]), 1e-6))


D = {k: load(v[3], v[4]) for k, v in VARS.items()}
lines = []
P = lines.append
P(f"Clean1, 6 strategies x 30 seeds, 200 epochs; spike = train loss > {SPIKE_ABS} and > {SPIKE_REL}x min of previous 5 epochs, after epoch {SPIKE_FROM}")
P(f"{'variant':44s} {'n':>4s} {'params':>8s} {'par/train':>9s} {'runs w/ spike':>14s} {'spikes/run':>10s} {'med max loss>25':>15s} "
  f"{'loss test':>9s} {'acc test':>14s}")
stats = {}
for k, (label, hid, _, _, _) in VARS.items():
    R = D[k]
    if not R:
        P(f"{label:44s} missing")
        continue
    n = len(R)
    sp = [spikes(v[1]) for v in R.values()]
    mx = [max(v[1][25:]) for v in R.values()]
    acc = [v[0]["test_accuracy"] * 100 for v in R.values()]
    lt = [v[0]["test_loss"] for v in R.values()]
    npar = n_params(hid)
    stats[k] = dict(n=n, frac=sum(x > 0 for x in sp) / n, spr=st.mean(sp), med=st.median(mx), npar=npar)
    P(f"{label:44s} {n:4d} {npar:8d} {npar / N_TRAIN:9.1f} {sum(x > 0 for x in sp):>6d}/{n:<4d}({100 * sum(x > 0 for x in sp) / n:3.0f}%) "
      f"{st.mean(sp):10.2f} {st.median(mx):15.3f} {st.mean(lt):9.3f} {st.mean(acc):6.2f} ± {st.pstdev(acc):4.2f}")

P("\nPaired by (strategy, seed) vs the authors' network: share-of-runs-with-spike difference and accuracy change (bootstrap 95% CI)")
A = D["author"]
rng = random.Random(0)
for k in ["g6432", "tanh6432", "small", "relu_nodrop", "relu", "nodrop"]:
    R = D[k]
    keys = [x for x in A if x in R]
    if not keys:
        continue
    ds = [(spikes(R[x][1]) > 0) - (spikes(A[x][1]) > 0) for x in keys]
    da = [R[x][0]["test_accuracy"] * 100 - A[x][0]["test_accuracy"] * 100 for x in keys]

    def ci(v):
        b = sorted(st.mean(rng.choices(v, k=len(v))) for _ in range(3000))
        return st.mean(v), b[74], b[2924]
    m1, l1, h1 = ci(ds)
    m2, l2, h2 = ci(da)
    P(f"{VARS[k][0]:44s} spike-run share diff {100 * m1:+6.1f} pts [{100 * l1:+6.1f},{100 * h1:+6.1f}]   accuracy {m2:+5.2f} [{l2:+5.2f},{h2:+5.2f}]  n={len(keys)}")

text = "\n".join(lines)
print(text)
(ABL / "summary.txt").write_text(text, encoding="utf-8")

# ---- figure: share of runs with a loss spike vs number of parameters ----
order = ["g6432", "tanh6432", "small", "relu_nodrop", "relu", "nodrop", "author"]
order = [k for k in order if k in stats]
SHORT = {"g6432": "64-32 ReLU (nhóm)", "tanh6432": "64-32 tanh", "small": "Thu nhỏ, dropout 0.1",
         "relu_nodrop": "ReLU, bỏ dropout", "relu": "ReLU, dropout 0.1", "nodrop": "Tanh, bỏ dropout",
         "author": "Tác giả (tanh, dropout 0.1)"}
fig, ax = plt.subplots(figsize=(4.8, 4.0), dpi=200, facecolor="white")
vals = [100 * stats[k]["frac"] for k in order]
cols = ["#7f7f7f" if k == "g6432" else "#d62728" if k == "author" else "#1f77b4" for k in order]
ax.barh(range(len(order)), vals, color=cols)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{SHORT[k]}\n{stats[k]['npar']:,} tham số".replace(",", " ") for k in order], fontsize=9)
ax.invert_yaxis()
for i, v in enumerate(vals):
    ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=10)
ax.set_xlim(0, 108)
ax.tick_params(axis="x", labelsize=9)
ax.set_xlabel("Run có đỉnh loss sau epoch 30 (%)", fontsize=10)
fig.tight_layout()
out = ROOT / "outputs" / "figures" / "loss_author_arch" / "clean1_arch_ablation.png"
fig.savefig(out, facecolor="white")
print(out)
