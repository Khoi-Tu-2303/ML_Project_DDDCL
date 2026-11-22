"""SPL factor ablation: which difference between the group's SPL and the authors' intended SPL moves Optical Digits?

Two factors, everything else is the group's official pipeline (split, scaler, curriculum order, MLP (64, 32), Adam 1e-3,
batch 32, 200 epochs, no SMOTE, same seeds/splits as outputs/single_model):

  F1 warm-up : the first 10 epochs train every batch once in curriculum order, no filtering, lambda untouched
               (authors: custom_callback.py line 57, `epoch > 9`). The SPL phase starts at epoch 11 with lambda = 0.4.
  F2 scheme  : how the easy set is used (authors: custom_callback.py lines 55-116)
               group  : every epoch re-scores all batches in eval mode, trains easy batches, then replays easy U hard
                        in the SAME epoch (easy batches are trained twice).
               author : score batches by their own training loss in a "full" epoch, then train ONLY the easy batches
                        (sorted by loss) for as many epochs as needed until the epoch loss < lambda, then the full data
                        returns in the NEXT epoch. lambda *= 1.1 (capped at 0.6) only when an easy subset is created.

Variants (--variant):
  warmup_only  : F1 on, F2 = group     (pace_policy = warmup_then_group_v1)
  author_only  : F1 off, F2 = author   (pace_policy = author_nowarmup_v1)
  both         : F1 on, F2 = author    (pace_policy = author_intended_v1; identical to spl_author_intended.py)

Usage: python spl_factor_ablation.py <out_dir> <dataset_id> <strategy> <variant> <seed_from> <seed_to> [arch: default|author]
Runs are written to <out_dir>/<variant>/<dataset>_<arch>/<dataset>_<strategy>_s<seed>/.  Never writes into outputs/single_model.
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ / "src"))
import torch.nn as nn
import dddcl.runner as R
from dddcl.models.mlp import MLPClassifier
from dddcl.training.loop import evaluate_dataset, train_single_epoch_spl, train_single_epoch_standard
from dddcl.training.pace import update_lambda

SPL = ("self_paced", "sp_ddcl_density", "sp_ddcl_point")
VARIANTS = {  # name -> (pace_policy tag, warm-up epochs, scheme)
    "warmup_only": ("warmup_then_group_v1", 10, "group"),
    "author_only": ("author_nowarmup_v1", 0, "author"),
    "both": ("author_intended_v1", 10, "author"),
}
POLICY_TO_VARIANT = {v[0]: k for k, v in VARIANTS.items()}
_orig_train = R.train_dddcl_model


def _val(rec, model, X_val, y_val, num_classes):
    if X_val is not None:
        vl, vm = evaluate_dataset(model, X_val, y_val, num_classes=num_classes)
        rec.update(val_loss=vl, val_accuracy=float(vm["accuracy"]), val_macro_f1=float(vm["macro_f1"]))


def train_variant(model, optimizer, batches, strategy, epochs, X_val=None, y_val=None, num_classes=None,
                  lambda_init=0.4, lambda_max=0.6, lambda_growth=1.1, pace_policy="", tracker=None, **kw):
    if pace_policy not in POLICY_TO_VARIANT or strategy not in SPL:
        return _orig_train(model=model, optimizer=optimizer, batches=batches, strategy=strategy, epochs=epochs,
                           X_val=X_val, y_val=y_val, num_classes=num_classes, lambda_init=lambda_init,
                           lambda_max=lambda_max, lambda_growth=lambda_growth, pace_policy=pace_policy, tracker=tracker, **kw)
    _, warmup, scheme = VARIANTS[POLICY_TO_VARIANT[pace_policy]]
    bmap = {b.batch_id: b for b in batches}
    all_ids = [b.batch_id for b in batches]  # curriculum order
    lam, subset = float(lambda_init), None
    history, tot_steps, tot_exp = [], 0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        rec = {"pass2_loss": 0.0, "replayed": False, "fallback_used": False, "easy_count": 0, "hard_count": 0,
               "next_subset_size": None}
        if epoch <= warmup:                                   # F1: plain epoch over all batches
            acct = train_single_epoch_standard(model, optimizer, batches)
            rec.update(mode="warmup", train_loss=acct.pass1_loss, **{"lambda": lam},
                       optimizer_steps=acct.optimizer_steps, sample_exposures=acct.sample_exposures)
        elif scheme == "group":                               # F2 = group: re-score, easy pass, replay easy U hard
            acct, _ = train_single_epoch_spl(model, optimizer, batches, lam, pace_policy="replay_easy_then_union_v1")
            rec.update(mode="group_spl", train_loss=acct.pass1_loss, pass2_loss=acct.pass2_loss, **{"lambda": lam},
                       optimizer_steps=acct.optimizer_steps, sample_exposures=acct.sample_exposures,
                       easy_count=len(acct.easy_batch_ids), hard_count=len(acct.hard_batch_ids),
                       replayed=acct.replayed, fallback_used=acct.fallback_used)
            lam = update_lambda(lam, lambda_max=lambda_max, growth=lambda_growth)
        else:                                                 # F2 = author
            active = subset if subset is not None else all_ids
            mode = "subset" if subset is not None else "full"
            model.train()
            losses = {}
            for bid in active:
                b = bmap[bid]
                optimizer.zero_grad()
                loss = model.compute_loss(model(b.X), b.y, reduction="mean")
                loss.backward(); optimizer.step()
                losses[bid] = float(loss.item())
            epoch_loss = float(np.mean(list(losses.values())))
            lam_used, easy = lam, []
            if subset is not None:
                if epoch_loss < lam:
                    subset = None                             # full data returns NEXT epoch
            else:
                easy = [bid for bid in active if losses[bid] < lam]
                if easy:
                    subset = sorted(easy, key=lambda i: (losses[i], i))
                    lam = min(lambda_max, lam * lambda_growth)
            rec.update(mode=mode, train_loss=epoch_loss, **{"lambda": lam_used}, optimizer_steps=len(active),
                       sample_exposures=sum(len(bmap[i].y) for i in active), easy_count=len(easy),
                       hard_count=(len(active) - len(easy)) if mode == "full" else 0,
                       next_subset_size=len(subset) if subset is not None else None)
        tot_steps += rec["optimizer_steps"]; tot_exp += rec["sample_exposures"]
        rec.update(epoch=epoch, total_optimizer_steps=tot_steps, total_sample_exposures=tot_exp)
        _val(rec, model, X_val, y_val, num_classes)
        rec["duration_seconds"] = time.time() - t0
        history.append(rec)
        if tracker is not None:
            tracker.log_epoch(rec)
    return model, history


R.train_dddcl_model = train_variant

AUTHOR = {"optical_digits": ([(512, "tanh"), (192, "relu"), (160, "tanh"), (480, "relu"), (80, "tanh")], 0.3)}
ACT = {"relu": nn.ReLU, "tanh": nn.Tanh}


class LayerwiseMLP(MLPClassifier):
    def __init__(self, input_dim, num_classes, layers, p, seed=None):
        super().__init__(input_dim=input_dim, num_classes=num_classes, hidden_dims=[u for u, _ in layers], dropout_rate=0.0, seed=None)
        st, prev = [], input_dim
        for u, a in layers:
            st += [nn.Linear(prev, u), ACT[a]()]; prev = u
        if p > 0: st.append(nn.Dropout(p))
        st.append(nn.Linear(prev, self.output_dim))
        self.network = nn.Sequential(*st); self.dropout_rate = p; self.reset_parameters(seed=seed)


if __name__ == "__main__":
    out, ds, strat, variant = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
    s0, s1 = int(sys.argv[5]), int(sys.argv[6])
    arch = sys.argv[7] if len(sys.argv) > 7 else "default"
    assert variant in VARIANTS and strat in SPL, (variant, strat)
    if arch == "author":
        layers, p = AUTHOR[ds]
        R.create_mlp_model = lambda input_dim, num_classes, hidden_dims=None, dropout_rate=0.0, activation="relu", seed=None: LayerwiseMLP(input_dim, num_classes, layers, p, seed=seed)
    cfg = {"protocol_id": "paper_interpretation_clean_v1", "epochs": 200, "batch_size": 32, "optimizer": {"lr": 0.001},
           "pace_policy": VARIANTS[variant][0], "tracking": {"mode": "disabled"}}
    runs = out / variant / f"{ds}_{arch}"
    for seed in range(s0, s1 + 1):
        res = R.execute_single_run(cfg, ds, strat, seed, runs_dir=runs, splits_dir=PROJ / "outputs/splits", release_dir=PROJ / "hf_release")
        rd = runs / f"{ds}_{strat}_s{seed}"
        m = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}
        ck = rd / "checkpoint.pt"
        if ck.exists(): ck.unlink()
        print(variant, ds, strat, arch, seed, res.get("status", "done"), m.get("test_accuracy"), m.get("total_optimizer_steps"), flush=True)
