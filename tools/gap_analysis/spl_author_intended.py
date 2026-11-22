"""SPL as the authors *intended* it (Custom_Callback in DDCL/custom_callback.py), with the bugs removed.

Reconstructed intent (custom_callback.py):
  - Epochs 1-10: plain training on all batches (threshold enabled only when epoch index > 9, line 57).
  - "Full" epoch with threshold enabled: each batch's loss is recorded as it is trained
    (on_train_batch_end); batch is Easy if loss < lambda (line 46).
  - End of a full epoch with >=1 Easy batch: next epoch's training data = ONLY the Easy batches,
    ordered by loss ascending (lines 76-114); lambda *= 1.1 while lambda < 0.6 (lines 80-81).
  - Subset epochs: train only on the Easy subset (no re-scoring, line 46 `spl_using_subset == False`),
    repeated until the epoch loss < lambda; then the full data comes back (lines 67-74).
  => never more than one optimizer step per batch per epoch (<= plain training).

Bugs removed (they make the published code equivalent to plain shuffled training):
  B1 callback edits a Python list / DataFrame that model.fit never reads again -> here the subset is really used.
  B2 logs['loss'] in on_train_batch_end is the running epoch mean -> here: the batch's own loss.
  B3 sorted(zip(step_losses, spl_batch_order)) pairs losses of batches 0..k-1 with easy ids -> here: easy ids sorted by their own loss.
  B4 lambda compared before multiplying (overshoots to 0.644) -> here min(lambda_max, lambda*growth).
  B5 fit(shuffle=True) means Keras batch index != DataFrame slice -> here batches are the fixed curriculum slices.

Everything else is the group's official pipeline (split, scaler, curriculum order, model, Adam, 200 epochs, no SMOTE).

Usage: python spl_author_intended.py <out_dir> <dataset_id> <strategy> <arch: default|author> <seed_from> <seed_to>
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
PROJ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJ / "src"))
import torch.nn as nn
import dddcl.runner as R
from dddcl.models.mlp import MLPClassifier
from dddcl.training.loop import evaluate_dataset

POLICY = "author_intended_v1"
SPL = ("self_paced", "sp_ddcl_density", "sp_ddcl_point")
WARMUP_EPOCHS = 10
_orig_train = R.train_dddcl_model


def train_author_intended(model, optimizer, batches, strategy, epochs, X_val=None, y_val=None, num_classes=None,
                          lambda_init=0.4, lambda_max=0.6, lambda_growth=1.1, pace_policy="", tracker=None, **_):
    if pace_policy != POLICY or strategy not in SPL:
        return _orig_train(model=model, optimizer=optimizer, batches=batches, strategy=strategy, epochs=epochs,
                           X_val=X_val, y_val=y_val, num_classes=num_classes, lambda_init=lambda_init,
                           lambda_max=lambda_max, lambda_growth=lambda_growth, pace_policy=pace_policy, tracker=tracker, **_)
    bmap = {b.batch_id: b for b in batches}
    all_ids = [b.batch_id for b in batches]          # curriculum order
    lam, subset = float(lambda_init), None
    history, tot_steps, tot_exp = [], 0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        active = subset if subset is not None else all_ids
        mode = "subset" if subset is not None else "full"
        model.train()
        losses = {}
        for bid in active:
            b = bmap[bid]
            optimizer.zero_grad()
            loss = model.compute_loss(model(b.X), b.y, reduction="mean")
            loss.backward(); optimizer.step()
            losses[bid] = float(loss.item()); tot_steps += 1; tot_exp += len(b.y)
        epoch_loss = float(np.mean(list(losses.values())))
        lam_used, easy = lam, []
        # end-of-epoch logic in the callback's order
        if subset is not None:
            if epoch_loss < lam:
                subset = None                              # hard data re-introduced next epoch
        elif epoch > WARMUP_EPOCHS:
            easy = [bid for bid in active if losses[bid] < lam]
            if easy:
                subset = sorted(easy, key=lambda i: (losses[i], i))
                lam = min(lambda_max, lam * lambda_growth)
        rec = {"epoch": epoch, "mode": mode, "train_loss": epoch_loss, "pass2_loss": 0.0, "lambda": lam_used,
               "optimizer_steps": len(active), "total_optimizer_steps": tot_steps,
               "sample_exposures": sum(len(bmap[i].y) for i in active), "total_sample_exposures": tot_exp,
               "easy_count": len(easy), "hard_count": (len(active) - len(easy)) if mode == "full" and epoch > WARMUP_EPOCHS else 0,
               "next_subset_size": len(subset) if subset is not None else None,
               "replayed": False, "fallback_used": False}
        if X_val is not None:
            vl, vm = evaluate_dataset(model, X_val, y_val, num_classes=num_classes)
            rec.update(val_loss=vl, val_accuracy=float(vm["accuracy"]), val_macro_f1=float(vm["macro_f1"]))
        rec["duration_seconds"] = time.time() - t0
        history.append(rec)
        if tracker is not None:
            tracker.log_epoch(rec)
    return model, history


R.train_dddcl_model = train_author_intended

# optional: authors' per-dataset architecture (same as group_ablation.py)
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
    out, ds, strat, arch, s0, s1 = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
    if arch == "author":
        layers, p = AUTHOR[ds]
        R.create_mlp_model = lambda input_dim, num_classes, hidden_dims=None, dropout_rate=0.0, activation="relu", seed=None: LayerwiseMLP(input_dim, num_classes, layers, p, seed=seed)
    cfg = {"protocol_id": "paper_interpretation_clean_v1", "epochs": 200, "batch_size": 32, "optimizer": {"lr": 0.001},
           "pace_policy": POLICY, "tracking": {"mode": "disabled"}}
    runs = out / f"{ds}_{arch}"
    for seed in range(s0, s1 + 1):
        res = R.execute_single_run(cfg, ds, strat, seed, runs_dir=runs, splits_dir=PROJ / "outputs/splits", release_dir=PROJ / "hf_release")
        rd = runs / f"{ds}_{strat}_s{seed}"
        m = json.loads((rd / "metrics.json").read_text()) if (rd / "metrics.json").exists() else {}
        ck = rd / "checkpoint.pt"
        if ck.exists(): ck.unlink()
        print(ds, strat, arch, seed, res.get("status", "done"), m.get("test_accuracy"), m.get("total_optimizer_steps"), flush=True)
