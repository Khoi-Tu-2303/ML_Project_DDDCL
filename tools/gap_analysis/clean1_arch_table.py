"""Clean1: group pipeline with the authors' architecture (only the architecture changes).

Compares, over 6 strategies x 30 seeds (200 epochs, same splits, same shuffled train order):
  * outputs/single_model/            mạng (64, 32), official runs
  * outputs/runs_author_arch/        mạng tác giả 384-160-240-16-16 (ReLU-tanh-tanh-ReLU-ReLU), dropout 0.1
Prints: dataset size, parameter counts, per-strategy accuracy, pooled metrics, and loss-fluctuation statistics
(share of runs with a loss spike after epoch 25) used on the "NN2: Clean1" slide.
Usage (from ML_Project_DDDCL/): .venv/Scripts/python.exe tools/gap_analysis/clean1_arch_table.py
"""
import json, math, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
S = ["no_curriculum", "ddcl_density", "ddcl_point", "self_paced", "sp_ddcl_density", "sp_ddcl_point"]
BASE, AUTH = ROOT / "outputs" / "single_model", ROOT / "outputs" / "runs_author_arch"
SPIKE_ABS, SPIKE_REL, SPIKE_FROM = 0.05, 5.0, 30   # spike: loss > 0.05 and > 5x the min of the 5 previous epochs, after epoch 30


def rd(d):
    return json.loads((d / "metrics.json").read_text())


def trace(d):
    return [json.loads(l) for l in (d / "trace.jsonl").read_text().splitlines()]


def load(root, suffix):
    return {s: [(rd(root / f"clean1_{s}_s{k}{suffix}"), trace(root / f"clean1_{s}_s{k}{suffix}")) for k in range(30)] for s in S}


A, T = load(BASE, ""), load(AUTH, "_author_arch")

split = json.loads((ROOT / "outputs/splits/paper_interpretation_clean_v1/clean1/seed_0.json").read_text())
print({k: (len(v) if isinstance(v, list) else v) for k, v in split.items() if k not in ("seed",)})


def n_params(layers, n_in, n_out):
    tot, prev = 0, n_in
    for u in layers + [n_out]:
        tot += prev * u + u
        prev = u
    return tot


import torch  # noqa: E402
import dddcl.runner as R  # noqa: E402
import inspect  # noqa: E402
net64 = R.create_mlp_model(166, 2, hidden_dims=[64, 32], dropout_rate=0.0, seed=0)
print("(64,32) params:", sum(p.numel() for p in net64.parameters()), " output_dim:", net64.output_dim)
n_out = net64.output_dim
print("author arch params:", n_params([384, 160, 240, 16, 16], 166, n_out))


def spikes(curve):
    return sum(1 for e in range(SPIKE_FROM, len(curve))
               if curve[e] > SPIKE_ABS and curve[e] > SPIKE_REL * max(min(curve[e - 5:e]), 1e-6))


print("\nstrategy | (64, 32) acc ± sd | author arch acc ± sd")
for s in S:
    a = [m["test_accuracy"] * 100 for m, _ in A[s]]
    b = [m["test_accuracy"] * 100 for m, _ in T[s]]
    print(f"{s:16s} {st.mean(a):.2f} ± {st.pstdev(a):.2f} | {st.mean(b):.2f} ± {st.pstdev(b):.2f}")


def pooled(X, f):
    return st.mean([f(m, t) for s in S for m, t in X[s]])


for name, X in (("(64, 32)", A), ("author arch", T)):
    acc = [m["test_accuracy"] * 100 for s in S for m, _ in X[s]]
    runs = [t for s in S for _, t in X[s]]
    loss = [[r["train_loss"] for r in t] for t in runs]
    nrun = len(runs)
    print(f"\n{name}")
    print(f"  loss_train(last) {pooled(X, lambda m, t: m['last_epoch_train_loss']):.5f}  loss_test {pooled(X, lambda m, t: m['test_loss']):.3f}  "
          f"loss_val(last) {pooled(X, lambda m, t: t[-1]['val_loss']):.3f}  acc_val {pooled(X, lambda m, t: m['last_epoch_val_accuracy'] * 100):.2f}  "
          f"acc_test {st.mean(acc):.2f} ± {st.pstdev(acc):.2f}")
    print(f"  recall class0 {pooled(X, lambda m, t: m['test_per_class_recall']['0'] * 100):.1f}  class1 {pooled(X, lambda m, t: m['test_per_class_recall']['1'] * 100):.1f}")
    print(f"  runs with a loss spike after epoch {SPIKE_FROM}: {sum(spikes(c) > 0 for c in loss)}/{nrun};  spike epochs per run: {st.mean(spikes(c) for c in loss):.2f}")
    print(f"  max train loss per run after epoch 25: median {st.median(max(c[25:]) for c in loss):.3f}  mean {st.mean(max(c[25:]) for c in loss):.3f}  max {max(max(c[25:]) for c in loss):.3f}")
    print(f"  val_loss rise (last 50 epochs mean / min over run): {st.mean(st.mean([r['val_loss'] for r in t[-50:]]) / min(r['val_loss'] for r in t) for t in runs):.2f}x")

d = [st.mean([T[s][k][0]["test_accuracy"] - A[s][k][0]["test_accuracy"] for s in S]) * 100 for k in range(30)]
se = st.stdev(d) / math.sqrt(30)
print(f"\npaired per-seed accuracy change (author - (64,32)): {st.mean(d):.2f}  95% CI [{st.mean(d) - 2.045 * se:.2f}, {st.mean(d) + 2.045 * se:.2f}]")
